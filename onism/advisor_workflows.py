"""Workflows: what kinds of session a history holds, what each costs, which model mix suits it, and the session habits that
drive cost. Counts only: tool names, models, token counts and times; no text.

Each session is given one workflow type from its shape:

    orchestration                 hands work to subagents (5% of its requests or more), or subagents make 30% or more of them
    agent: build and run          mostly tool calls, and a quarter or more of its requests edit files or run commands
    agent: research and reading   mostly tool calls that read, search or use other tools
    conversation and writing      mostly replies without a tool, five requests or more
    quick question                fewer than five requests

For each type the report gives its share of the cost, the model mix, how much of its cost comes from very long context and
from resuming after a pause, and a recommendation that weighs quality against price. The price side is the list price of
the same tokens on another model you already use (HEURISTIC: same cache use assumed). The quality side is a stated risk
from the type of work, not a measurement: `onism check-quality` measures it on your own requests. Nothing is routed by this.

Session habits
    A pause longer than the cache lifetime (5 minutes by default, 1 hour for long-lived writes) makes the next request write
    the whole conversation to the cache again. Context that keeps growing makes every later request read all of it. Both are
    usually habits (a session left open and resumed for a new task), not needs, and the report prices them.
"""
import statistics
from collections import Counter, defaultdict
from dataclasses import replace

from . import portfolio
from .advisor_agentcost import kind

SUBAGENT = "subagent:"
PAUSE = 300            # seconds: the default cache lifetime; a longer pause makes the next request write its context again
LONG = 200_000         # tokens of context: a very long context
MIN_SESSIONS = 1
MAIN = 0.10            # a model carries a real part of a workflow at this share of its cost
IN_USE = 0.02          # a model counts as one you already use at this share of all requests
TYPES = ("orchestration", "agent: build and run", "agent: research and reading", "conversation and writing", "quick question")
# Quality risk of moving a workflow type to a cheaper model, from the type of work alone (HEURISTIC, never measured here).
RISK = {
    "orchestration": "high for the main thread, which plans and checks; lower for subagents that do bounded steps",
    "agent: build and run": "high: long tool loops and edits fail in ways that cost retries",
    "agent: research and reading": "medium: reading and searching is bounded, but the summary at the end needs the strong model",
    "conversation and writing": "medium: depends on how demanding the writing is",
    "quick question": "low: short, single answers are where a cheaper model is most often enough",
}


def _cost(call, catalog):
    return portfolio.price(call, catalog.get(call.model), True)


def _type(rows):
    n = len(rows)
    kinds = Counter(kind(c) for c in rows)
    sub = sum(c.workflow.startswith(SUBAGENT) for c in rows)
    tools = n - kinds["reply"]
    if kinds["delegate"] >= 0.05 * n or sub >= 0.3 * n:
        return "orchestration"
    if n < 5:
        return "quick question"
    if tools >= 0.5 * n:
        return "agent: build and run" if kinds["edit"] + kinds["run"] >= 0.25 * n else "agent: research and reading"
    return "conversation and writing"


def analyze(calls, session_ids, catalog):
    """Workflow types, their costs and model mix, session habits, and recommendations; None without enough sessions."""
    by_session = defaultdict(list)
    for c, s in zip(calls, session_ids):
        by_session[s].append(c)
    if len(by_session) < MIN_SESSIONS or len(calls) < 20:
        return None
    total = sum(p for p in (_cost(c, catalog) for c in calls) if p is not None)
    groups = defaultdict(lambda: dict(sessions=0, requests=0, cost=0., models=Counter(), long_cost=0., resume_cost=0., resumes=0,
                                      subagent_requests=0, contexts=[], rows=[]))
    subagent_seen = any(c.workflow.startswith(SUBAGENT) for c in calls)
    for sid, rows in by_session.items():
        rows.sort(key=lambda c: (c.timestamp is None, c.timestamp or 0))
        g = groups[_type(rows)]
        g["sessions"] += 1
        previous = None
        for c in rows:
            p = _cost(c, catalog) or 0.
            g["requests"] += 1
            g["cost"] += p
            g["models"][c.model] += p
            g["contexts"].append(c.input_tokens)
            g["rows"].append(c)
            g["subagent_requests"] += c.workflow.startswith(SUBAGENT)
            if c.input_tokens > LONG:
                g["long_cost"] += p
            if previous is not None and c.timestamp is not None and previous.timestamp is not None \
                    and c.timestamp - previous.timestamp > PAUSE and c.cache_write_tokens:
                spec = catalog.get(c.model) or {}
                if spec.get("write") is not None:
                    g["resumes"] += 1
                    g["resume_cost"] += c.cache_write_tokens * spec["write"] / 1e6
            previous = c

    def share(x):
        return round(x / total, 4) if total else None

    prices = {m: (catalog.get(m) or {}).get("output") for m in {c.model for c in calls}}
    in_use = Counter(c.model for c in calls)
    out = []
    for name in TYPES:
        g = groups.get(name)
        if not g:
            continue
        mix = [dict(model=m, share_of_cost=round(v / g["cost"], 4) if g["cost"] else None) for m, v in g["models"].most_common()]
        # The strongest model that carries a real part of this workflow, against the cheaper model you already use most.
        top = max((m for m, v in g["models"].items() if prices.get(m) is not None and g["cost"] and v >= MAIN * g["cost"]),
                  key=lambda m: prices[m], default=None)
        cheaper = [m for m in in_use if prices.get(m) is not None and top and prices[m] < prices[top] and in_use[m] >= IN_USE * len(calls)]
        alt = max(cheaper, key=lambda m: in_use[m]) if cheaper else None
        move = None
        if alt:
            mine = [c for c in g["rows"] if c.model == top and not (name == "orchestration" and not c.workflow.startswith(SUBAGENT)
                                                                     and subagent_seen)]
            now = sum(_cost(c, catalog) or 0. for c in mine)
            then = sum(_cost(replace(c, model=alt), catalog) or 0. for c in mine)
            move = dict(model=top, alternative=alt, requests=len(mine), cost_now=round(now, 2), cost_on_alternative=round(then, 2),
                        difference=round(now - then, 2), share_of_total_cost=share(now - then),
                        scope="subagent requests only" if name == "orchestration" and subagent_seen else "all of its requests on " + top)
        advice = []
        if move and move["difference"] > 0:
            advice.append(f"Price: moving {move['scope']} to {alt} would cost ${move['difference']:,.2f} less at list prices "
                          f"({_pct(move['share_of_total_cost'])} of the total). Quality risk: {RISK[name]}.")
        elif top:
            advice.append(f"Price: this work already runs on the cheapest model you use. Quality risk of a change: {RISK[name]}.")
        if g["long_cost"] and g["cost"] and g["long_cost"] / g["cost"] >= 0.25:
            advice.append(f"Habit: {_pct(g['long_cost'] / g['cost'])} of this workflow's cost comes from requests with over {LONG // 1000}K "
                          "tokens of context. Starting a new session when the task changes, or compacting, makes later requests carry less.")
        if g["resume_cost"] and g["cost"] and g["resume_cost"] / g["cost"] >= 0.05:
            advice.append(f"Habit: {g['resumes']:,} requests came after a pause of more than {PAUSE // 60} minutes and wrote their "
                          f"whole context to the cache again: {_pct(g['resume_cost'] / g['cost'])} of this workflow's cost. A session "
                          "left open and resumed later pays this each time.")
        if name == "orchestration" and not subagent_seen:
            advice.append("Subagent requests are not marked in this history, so the main thread and its subagents cannot be priced apart.")
        out.append(dict(workflow=name, sessions=g["sessions"], requests=g["requests"], cost=round(g["cost"], 2),
                        share_of_cost=share(g["cost"]), model_mix=mix, median_context=int(statistics.median(g["contexts"])),
                        long_context_share_of_cost=round(g["long_cost"] / g["cost"], 4) if g["cost"] else None,
                        resumed_after_pause=g["resumes"], resume_share_of_cost=round(g["resume_cost"] / g["cost"], 4) if g["cost"] else None,
                        subagent_requests=g["subagent_requests"], move=move, quality_risk=RISK[name], advice=advice))
    return dict(
        basis="Workflow types from each session's shape (tool names, models, counts and times; no text). Amounts are API-EQUIVALENT "
              "list prices, never actual spend. Every recommendation is HEURISTIC: the quality risk is stated from the type of "
              "work, not measured; onism check-quality measures it on your own requests.",
        sessions=len(by_session), requests=len(calls), api_equivalent=round(total, 2), subagents_marked=subagent_seen,
        workflows=out)


def _pct(x):
    return "—" if x is None else f"{x:.0%}"
