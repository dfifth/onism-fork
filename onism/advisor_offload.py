"""Hand-offs in agent jobs: keep the paid model as the boss that plans, and give its long tool outputs to a helper.

Measures the long tool outputs in the logs, finds the cheapest paid helper and the owned helper that public scores vouch
for (compaction, summaries and tool use, judged against your boss model where it was tested and the median model
elsewhere), subtracts the published hand-off overheads (advisor_bars), and says what the mix would save at its cautious
and hopeful ends. Also holds the small naming helpers the other decision modules share. Called by advisor_decide._judge;
reads no files and runs no model.
"""
import statistics
from collections import Counter, defaultdict

from . import advisor_hardware, advisor_machines
from .advisor_agent import _tool
from .advisor_bars import (BOSS_EXTRA, GAP, KEEP_MIN, MAX_STEP, MIN_HANDOFF, MIN_OUTPUT, MIN_OWN, MIN_PEERS, SUBAGENT_BASE,
                           SUBAGENT_FAMILIES, SUMMARY_HIGH, SUMMARY_LOW, TASK_GAP, TRAIN_MIN)


def _tier(gib):
    for limit, name in ((16, "a 16 GB GPU or a 32 GB laptop"), (24, "a 24 GB GPU"), (48, "48 GB of GPU memory"),
                        (96, "96 GB of GPU memory or a 128 GB unified-memory computer"), (192, "192 GB of GPU memory"),
                        (640, "a server with eight 80 GB GPUs")):
        if gib <= limit:
            return name
    return "more than eight 80 GB GPUs"


def _p90(values):
    values = sorted(values)
    return values[min(len(values) - 1, int(0.9 * len(values)))] if values else 0


def _helper_options(bench, flat, planner):
    """Hosted models you already use that are cheaper than the planner: a helper you can try today, without hardware."""
    used = Counter(c.model for c in flat)
    price = lambda m: (bench.catalog.get(m) or {}).get("output")
    top = price(planner)
    return sorted((m for m in used if price(m) is not None and top is not None and price(m) < top and used[m] >= 0.02 * len(flat)),
                  key=price)


def _family_score(bench, scores, fam):
    marks = [scores[b] for b in bench.table["families"][fam]["benchmarks"] if b in scores]
    return statistics.fmean(marks) if marks else None


def _missing_reference(bench, incumbent, fams, bench_ids, strict_ref):
    """What public data lacks to judge a task against what you use now: in words, the benchmarks by name, and the closest open
    model against the stricter bar when there is one."""
    names = ", ".join(dict.fromkeys(bench.table["benchmarks"][b]["name"] for b in bench_ids[:4] if b in bench.table["benchmarks"]))
    names = names or "the " + "/".join(fams) + " benchmarks"
    missing = (f"no public score for {incumbent} on {names}, and fewer than {MIN_PEERS} closed models priced like it and released "
               "within a year of it have one")
    closest = None
    if strict_ref:
        for m in bench.owned:
            gap = bench.gap(m, fams, strict_ref)[0]
            if gap is not None and (closest is None or gap > closest["gap"]):
                closest = dict(model=m, gap=round(gap, 4))
    return dict(missing=missing, names=names, closest=closest)


def _helper_reference(bench, incumbent, fam):
    """The bar a helper is held to on one family, per benchmark: your boss model's own score where it was tested, else the
    median of every model the benchmark tested (at least MIN_PEERS of them), so a helper must do at least as well as a
    typical model. (scores, label)"""
    marks = bench.table["families"][fam]["benchmarks"]
    mine = bench.scores.get(incumbent, {})
    ref, own = {}, 0
    for b in marks:
        if b in mine:
            ref[b], own = mine[b], own + 1
            continue
        values = [sc[b] for sc in bench.scores.values() if b in sc]
        if len(values) >= MIN_PEERS:
            ref[b] = statistics.median(values)
    if own and own == len(ref):
        return ref, f"your boss model ({_short_id(incumbent)})"
    if own:
        return ref, f"your boss model ({_short_id(incumbent)}) where it was tested, else the median model"
    return ref, "the median model on these tests"


def _helper_evidence(bench, m, refs):
    """A model's public scores against the helper bars: (scores, failures, missing families)."""
    sc = bench.scores.get(m, {})
    got, fail, missing = {}, [], []
    bars = {}
    for fam, (ref, _) in refs.items():
        shared = [b for b in bench.table["families"][fam]["benchmarks"] if b in sc]
        if not shared:
            missing.append(fam)
            continue
        mine = statistics.fmean(sc[b] for b in shared)
        known = [b for b in shared if b in ref]
        bar = statistics.fmean(ref[b] for b in known) if known else None   # the same benchmarks only, never another mix
        got[fam], bars[fam] = mine, bar
        if bar is not None and mine < bar - GAP:
            fail.append(fam)
    return got, fail, missing, bars


FAMILY_WORDS = {"compaction": "condensing an agent's history", "summarization": "faithful summaries", "tool_calling": "tool use"}


def _hosted_helper(bench, incumbent, flat, context):
    """A paid model to run the hand-offs, from public scores: the job is condensing a tool output for the boss, so a
    compaction score is required, and summaries and tool use must not fall below the bar where they are known. A model
    you already use is preferred, else the cheapest that passes. Returns the choice and what was found for the models you use."""
    fams = [f for f in ("compaction", "summarization", "tool_calling") if f in bench.table.get("families", {})]
    if "compaction" not in fams:
        return None
    refs = {f: _helper_reference(bench, incumbent, f) for f in fams}
    top = bench.price(incumbent)
    used = Counter(c.model for c in flat)
    pool = [m for m in bench.closed if m != incumbent and bench.price(m) is not None and top and bench.price(m) < top
            and (bench.hosted[m].get("context") or 0) >= context]
    for m in used:   # the models you use count even when the table has no score for them
        if m != incumbent and m not in pool and bench.price(m) is not None and top and bench.price(m) < top and m in bench.hosted:
            pool.append(m)
    rows = []
    for m in pool:
        got, fail, missing, bars = _helper_evidence(bench, m, refs)
        rows.append(dict(model=m, price=bench.price(m), used=used.get(m, 0) >= 0.02 * len(flat), scores=got, fail=fail,
                         bars={f: round(v, 3) for f, v in bars.items() if v is not None},
                         missing=missing, passes="compaction" in got and not fail))
    passing = sorted((x for x in rows if x["passes"]), key=lambda x: (not x["used"], x["price"]))
    mine = [x for x in rows if x["used"]]
    return dict(choice=passing[0] if passing else None, yours=mine, refs={f: dict(score=round(_family_score(bench, r, f), 3)
                if r else None, label=lab) for f, (r, lab) in refs.items()})


def _owned_helper(bench, incumbent, context, hw):
    """Which open model to run as the helper, and why, from public scores only. A helper reads a long tool output and
    reports back, and runs the next command: it needs a window of `context` tokens, faithful summaries and tool use.

    Rule, the same as for a paid helper: what public tests vouch for is the helper's real job, condensing an agent's history
    (a compaction score within GAP of the bar), or, when closed models priced like yours have public tool-use scores, tool
    use within GAP of them with faithful summaries. A known score below its bar always disqualifies; a missing one does not.
    Without either kind of vouching, tool use within GAP of the best open model that passes the rest, and the helper is
    "measure first". Among those that qualify, a vouched helper that fits this computer comes first, then the one that needs
    the least memory, so the smallest machine. Every other open model with scores is listed with why it lost."""
    fams = bench.table.get("families", {})
    if not all(f in fams for f in SUBAGENT_FAMILIES):
        return None
    ref, ref_label = bench.reference(incumbent, [b for f in SUBAGENT_FAMILIES for b in fams[f]["benchmarks"]])
    s_ref = _family_score(bench, ref, "summarization") if ref else None
    t_ref = _family_score(bench, ref, "tool_calling") if ref else None
    c_ref = (_helper_reference(bench, incumbent, "compaction") if "compaction" in fams else ({}, ""))

    def compaction(sc):
        """A model's compaction score and its bar, on the benchmarks both have (never another mix)."""
        shared = [b for b in fams["compaction"]["benchmarks"] if b in sc and b in c_ref[0]] if "compaction" in fams else []
        if not shared:
            return None, None
        return statistics.fmean(sc[b] for b in shared), statistics.fmean(c_ref[0][b] for b in shared)

    pool, lost = [], []
    for m in bench.owned:
        sc = bench.scores[m]
        tool, summ = _family_score(bench, sc, "tool_calling"), _family_score(bench, sc, "summarization")
        comp, c_bar = compaction(sc)
        if comp is not None and comp < c_bar - GAP:
            lost.append((m, tool, f"it condenses an agent's history less well ({comp:.2f} against {c_bar:.2f})"))
            continue
        condenses = comp is not None
        if tool is None and summ is None and not condenses:
            continue
        window = bench.hosted[m].get("context") or 0
        mem, kv = bench.memory(m, context)
        if window < context:
            lost.append((m, tool, f"its window of {window:,} tokens is smaller than your hand-offs ({context:,})"))
        elif tool is None and not condenses:
            lost.append((m, tool, "it has no public tool-use score"))
        elif summ is None and not condenses:
            lost.append((m, tool, "it has no public summary score"))
        elif summ is not None and s_ref is not None and summ < s_ref - GAP:
            lost.append((m, tool, f"its summaries are less faithful ({summ:.2f} against {s_ref:.2f})"))
        elif not mem:
            lost.append((m, tool, "its size is not known"))
        else:
            fits = bool(hw and advisor_hardware.place(hw, mem + 1)["status"] == "LIKELY_USABLE")
            pool.append(dict(model=m, tool=tool, summary=summ, memory=mem, kv=kv, compaction=comp, compaction_bar=c_bar,
                             condenses=condenses, fits=fits))
    if not pool and not any(_family_score(bench, bench.scores[m], "tool_calling") is not None for m in bench.owned):
        return dict(model=None, no_tool_data=True, lines=[], passes=False,
                    why="no open model has public tool_calling scores, so a helper cannot be chosen on paper.")
    if not pool:
        return dict(model=None, why=f"no open model with public scores holds your {context:,}-token "
                    "hand-offs with faithful summaries.", lines=[], passes=False)
    fair = t_ref is not None
    scored = [x for x in pool if x["tool"] is not None]
    top = max(scored, key=lambda x: x["tool"]) if scored else None
    bar = t_ref if fair else (top["tool"] if top else None)
    bar_label = ref_label if fair else (f"the best open model here ({_short_id(top['model'])})" if top else "")
    for x in pool:
        x["tool_ok"] = x["tool"] is not None and bar is not None and x["tool"] >= bar - GAP
        x["vouched"] = (fair and x["tool_ok"]) or x["condenses"]
    ok = [x for x in pool if x["tool_ok"] or (x["tool"] is None and x["condenses"])]
    best = min(ok, key=lambda x: (not (x["vouched"] and x["fits"]), x["memory"], -(x["tool"] or 0))) if ok else None
    if not best:
        return dict(model=None, why=f"no open model comes within {GAP * 100:.0f} points of {bar_label} on public tool-use tests.",
                    lines=[], passes=False)
    fits, condenses = best["fits"], best["condenses"]
    c_bar = best["compaction_bar"]
    if best["tool"] is not None:
        first = (f"Public tests: tool use {best['tool']:.2f} (the bar is {bar:.2f} minus {GAP * 100:.0f} points, from {bar_label})"
                 + (f"; summaries {best['summary']:.2f}" + (f" against {s_ref:.2f} for {ref_label}" if s_ref is not None else "")
                    if best["summary"] is not None else "; no public summary score") + ".")
    else:
        first = (f"Public tests: condensing an agent's history {best['compaction']:.2f} (the bar is {c_bar:.2f} minus "
                 f"{GAP * 100:.0f} points, from {c_ref[1]}); no public tool-use score"
                 + (f"; summaries {best['summary']:.2f}" if best["summary"] is not None else "") + ".")
    lines = [first]
    lines.append(f"About {best['memory']:,.0f} GB with your hand-offs, which is {_tier(best['memory'])}"
                 + ("; it fits the computer Onism ran on." if fits else "."))
    others = []
    for x in sorted(pool, key=lambda x: (-(x["tool"] or 0), x["memory"])):
        if x is best:
            continue
        if x in ok:
            why = f"it also qualifies but needs about {x['memory']:,.0f} GB ({_tier(x['memory'])})"
            if best["vouched"] and not x["vouched"]:
                why = "no public compaction score vouches for it" + ("" if x["memory"] >= best["memory"] else
                                                                     f", although it needs less memory ({x['memory']:,.0f} GB)")
            others.append((x["model"], x["tool"], why))
        else:
            others.append((x["model"], x["tool"], f"its tool use is {(bar - x['tool']) * 100:.0f} points under the bar ({x['tool']:.2f})"))
    others += sorted(lost, key=lambda x: -(x[1] or 0))
    lines += [f"Not {_short_id(m)}: {why}." for m, _, why in others[:5]]
    if not fair and condenses:
        lines.append(f"No closed model has public tool-use scores, but its compaction score ({best['compaction']:.2f} against "
                     f"{c_bar:.2f} for {c_ref[1]}) vouches for the helper's real job.")
    elif not fair:
        lines.append("No closed model has public tool-use scores, so the bar comes from open models only, and it has no public "
                     "compaction score: public tests cannot vouch for it yet.")
    smaller = [x for x in pool if x["memory"] < best["memory"] and x["tool"] is not None]
    near = sorted((x for x in smaller if x not in ok), key=lambda x: -x["tool"])
    trainable = (dict(model=near[0]["model"], tool=round(near[0]["tool"], 3), short_by=round(bar - GAP - near[0]["tool"], 4),
                      summary=round(near[0]["summary"], 3) if near[0]["summary"] is not None else None,
                      memory_gib=round(near[0]["memory"], 1), tier=_tier(near[0]["memory"]), kv_known=near[0]["kv"])
                 if near else None)
    r3 = lambda v: round(v, 3) if v is not None else None
    return dict(model=best["model"], tool=r3(best["tool"]), summary=r3(best["summary"]), bar=r3(bar),
                bar_label=bar_label, summary_ref=r3(s_ref), fair_reference=fair,
                memory_gib=round(best["memory"], 1), tier=_tier(best["memory"]), fits_here=fits, passes=fair and best["tool_ok"] or condenses,
                trainable=trainable, condenses=condenses, compaction_benchmarks=", ".join(
                    bench.table["benchmarks"][b]["name"] for b in fams["compaction"]["benchmarks"]) if "compaction" in fams else None,
                tool_benchmarks=", ".join(bench.table["benchmarks"][b]["name"] for b in fams["tool_calling"]["benchmarks"]),
                compaction=r3(best["compaction"]), compaction_bar=r3(c_bar), compaction_label=c_ref[1],
                smaller=[dict(model=x["model"], tool=round(x["tool"], 3), memory_gib=round(x["memory"], 1)) for x in
                         sorted(smaller, key=lambda x: -x["tool"])[:1]],
                rejected=[dict(model=m, tool=r3(t), why=w) for m, t, w in others[:5]],
                why=("It is the smallest open model that public compaction tests vouch for"
                     + (", and it fits this computer." if fits else ".") if best["tool"] is None else
                     "It is the smallest open model that keeps up with "
                     + ("models priced like yours" if fair else "the best open model") + " on tool use and writes faithful summaries."),
                lines=lines)


def _saving_span(a, b):
    """A share of cost a change would save, as words: "saves 4% to 9%", or, when the cautious end is a loss, "saves up to 9%,
    or costs up to 2% more"."""
    if a < 0 <= b:
        return f"saves up to {b:.0%}, or costs up to {-a:.0%} more"
    if b < 0:
        return f"costs {-b:.0%} to {-a:.0%} more" if round(a, 2) != round(b, 2) else f"costs {-a:.0%} more"
    return f"saves {a:.0%}" if round(a, 2) == round(b, 2) else f"saves {a:.0%} to {b:.0%}"


def _helper_deciding(model, pick, incumbent, hybrid_saved=None, bench=None):
    """What would settle an owned helper that public tests cannot vouch for yet: the missing score and the flip."""
    comp = pick.get("compaction_benchmarks") or "a context-compaction benchmark"
    tools = pick.get("tool_benchmarks") or "a tool-use benchmark"
    saved = f" (it would save {hybrid_saved[0]:.0%} to {hybrid_saved[1]:.0%} of this work's cost)" if hybrid_saved else ""
    short_saved = f" (saves {hybrid_saved[0]:.0%} to {hybrid_saved[1]:.0%})" if hybrid_saved else ""
    return dict(about="helper", flips_to="hybrid", model=model,
                short_missing=f"a public score for how well {_short_id(model)} condenses an agent's history ({comp})",
                short_flip=f"if it reaches the bar, give it the long steps{short_saved}",
                missing=(f"no public compaction score for {_short_id(model)} ({comp}), and no public tool-use score ({tools}) for "
                         f"closed models priced like {_short_id(incumbent)}"),
                public=(f"if {_short_id(model)} scores within {GAP * 100:.0f} points of the compaction bar on {comp}, this becomes "
                        f"hybrid with {_short_id(model)} as helper{saved}"),
                test=dict(model=model, **_pull(bench, model),
                          command=f"onism check-helper SESSION_LOGS --helper {_tag(bench, model)} --out helper",
                          then="onism analyze LOGS --helper-check helper/helper.json",
                          flips=(f"if its reports keep at least {KEEP_MIN:.0%} of the key facts, this becomes hybrid with "
                                 f"{_short_id(model)}; if not, frontier")))


def _short_id(model):
    return str(model).split("/")[-1]


def _tag(bench, model):
    """The runtime tag to test `model` with, or a placeholder naming it when the catalog has no build to pull."""
    return (bench.run_tag(model)[0] if bench is not None else None) or f"LOCAL_TAG_OF_{_short_id(model)}"


def _pull(bench, model):
    tag, source = bench.run_tag(model) if bench is not None else (None, None)
    return dict(pull=f"ollama pull {tag}", **({"build": source} if source else {})) if tag else {}


def _write_price(spec):
    """USD per million tokens written to the cache: the listed write price, else the input price (providers without a
    separate write price bill a cache write as input)."""
    return spec.get("write") if spec.get("write") is not None else spec.get("input") or 0.


def offload(sessions, bench, hw, money, owning, incumbent, measured=None, days=None, fixed=False):
    """A specific plan for agent work: which steps an owned or cheaper helper should run for the frontier planner, why,
    what each would save, and with which helper. Returns the analysis, or None when there is nothing to hand off.

    What a step adds is the rise of context from the request that made the tool call to the next one: the tool's output
    entering the conversation. Every later request of the same task re-reads it from the cache (never more than it read, and
    less after a compaction), so a helper's summary of SUMMARY_HIGH to SUMMARY_LOW of it saves the rest on each of them,
    plus its one cache write. A hand-off costs the planner a call and the summary it reads back, so only outputs of
    MIN_OUTPUT tokens or more are handed off; shorter ones stay with the planner. Savings are kept per tool."""
    high, low = ((measured["report_share"]["p90"], measured["report_share"]["median"]) if measured
                 else (SUMMARY_HIGH, SUMMARY_LOW))   # a helper's report as a share of the output: measured, else assumed
    from . import portfolio
    flat = [c for s in sessions for c in s]
    per_tool = defaultdict(lambda: dict(steps=0, handed=0, sizes=[], saved=[0., 0.], helper_tokens=[0, 0], write_full=0.,
                                        overhead=[0., 0.]))
    total_cost, sizes = 0., []
    parts = Counter()   # where the money of this work goes, at list prices: the boss's answers, re-reads, cache writes, new input
    for rows in sessions:
        live = []   # [tool, cut at SUMMARY_HIGH, cut at SUMMARY_LOW] for outputs still in the conversation
        previous = None
        for j, c in enumerate(rows):
            spec = bench.catalog.get(c.model) or {}
            total_cost += portfolio.price(c, spec, True) or 0.
            if spec.get("output") is not None:
                cached, write = c.cached_tokens or 0, c.cache_write_tokens or 0
                parts["answers"] += c.output_tokens * spec["output"] / 1e6
                parts["reread"] += cached * (spec.get("cached") or 0) / 1e6
                parts["writes"] += write * _write_price(spec) / 1e6
                parts["new"] += max(0, c.input_tokens - cached - write) * (spec.get("input") or 0) / 1e6
            if previous is not None:
                if c.timestamp is not None and previous.timestamp is not None and c.timestamp - previous.timestamp > TASK_GAP:
                    live = []
                elif c.input_tokens < previous.input_tokens:
                    keep = c.input_tokens / previous.input_tokens
                    live = [[t, a * keep, b * keep, f * keep] for t, a, b, f in live]
            if spec.get("cached") is not None and live:
                pool = sum(e[3] for e in live)
                parts["long_outputs"] += min(pool, c.cached_tokens or 0) * spec["cached"] / 1e6
                for k in (1, 2):
                    pool = sum(e[k] for e in live)
                    read = min(pool, c.cached_tokens or 0)
                    if pool:
                        for e in live:
                            per_tool[e[0]]["saved"][k - 1] += read * e[k] / pool * spec["cached"] / 1e6
                        parts[f"saved_read{k}"] += read * spec["cached"] / 1e6
            name = _tool(c.output)
            if name and j + 1 < len(rows):
                added = rows[j + 1].input_tokens - c.input_tokens
                if 0 < added < MAX_STEP:
                    t = per_tool[name]
                    t["steps"] += 1
                    t["sizes"].append(added)
                    if added >= MIN_OUTPUT:
                        t["handed"] += 1
                        sizes.append(added + SUBAGENT_BASE)
                        cuts = [added * (1 - high), added * (1 - low)]
                        live.append([name, *cuts, added])
                        # It enters the cache when the next request writes it: never more than that request wrote.
                        nxt = bench.catalog.get(rows[j + 1].model) or {}
                        written = min(added, rows[j + 1].cache_write_tokens or 0)
                        if _write_price(nxt):
                            t["write_full"] += written * _write_price(nxt) / 1e6
                            for k, keep in enumerate((high, low)):
                                t["saved"][k] += written * (1 - keep) * _write_price(nxt) / 1e6
                                parts[f"saved_write{k + 1}"] += written * (1 - keep) * _write_price(nxt) / 1e6
                        for k in (0, 1):
                            t["helper_tokens"][k] += added + SUBAGENT_BASE
                        # The boss's extra writing for this hand-off: the high end with the cautious saving, none with the hopeful one.
                        if spec.get("output") is not None:
                            t["overhead"][0] += BOSS_EXTRA * (added + SUBAGENT_BASE) * spec["output"] / 1e6
            previous = c
    # A tool is handed off only if it saves something even at the cautious end, after the helper's start-up and the boss's
    # extra writing; the rest stays with the boss, as quick lookups did in the experiments (35% to 81% more when handed off).
    kept_back = {}
    for name, t in list(per_tool.items()):
        if t["handed"]:
            t["saved"] = [t["saved"][k] - t["overhead"][k] for k in (0, 1)]
            if t["saved"][0] <= 0:
                kept_back[name] = t["handed"]
                t["handed"], t["saved"], t["helper_tokens"] = 0, [0., 0.], [0, 0]
    sizes = [x + SUBAGENT_BASE for t in per_tool.values() if t["handed"] for x in t["sizes"] if x >= MIN_OUTPUT]
    handed = sum(t["handed"] for t in per_tool.values())
    spent = sum(parts[k] for k in ("answers", "reread", "writes", "new"))
    if not handed or not spent:   # list prices per part, so long requests without a listed long-context price still count
        return None
    total_cost = spent   # every share below is of the same list-price split, so the parts and the savings add up
    saved = [sum(t["saved"][k] for t in per_tool.values()) for k in (0, 1)]
    share = [min(1., x / total_cost) for x in saved]
    scale = (money / total_cost) if money is not None else None   # list price -> what this work costs you per 30 days
    tools = []
    for name, t in sorted(per_tool.items(), key=lambda kv: -kv[1]["saved"][1]):
        if not t["steps"]:
            continue
        big = [x for x in t["sizes"] if x >= MIN_OUTPUT]
        tools.append(dict(tool=name, steps=t["steps"], handed=t["handed"], median_output=int(statistics.median(t["sizes"])),
                          median_handed=int(statistics.median(big)) if big else None,
                          saved_share=[round(t["saved"][k] / total_cost, 4) for k in (0, 1)]))
    step_context = _p90(sizes)
    out = dict(steps=handed, step_context_p90=step_context, saved_share=[round(x, 4) for x in share],
               measured=dict(helper=measured["helper"], samples=measured["samples"], report_share=measured["report_share"],
                             facts_kept=measured.get("facts_kept"), by_kind=measured.get("by_kind") or {},
                             **({"speed": measured["speed"]} if measured.get("speed") else {})) if measured else None,
               saved_per_30_days=[round(x * scale, 2) if scale is not None else None for x in saved], tools=tools[:8], helpers=[],
               reasons=[])
    out["cost_parts"] = {k: round(parts[k] / spent, 4) for k in ("answers", "reread", "long_outputs", "writes", "new")}
    out["cost_parts"]["long_output_writes"] = round(sum(t["write_full"] for t in per_tool.values()) / spent, 4)
    out["cost_parts"]["saved_reads"] = [round(parts["saved_read1"] / total_cost, 4), round(parts["saved_read2"] / total_cost, 4)]
    out["cost_parts"]["saved_writes"] = [round(parts["saved_write1"] / total_cost, 4), round(parts["saved_write2"] / total_cost, 4)]
    r = out["reasons"]
    cp = out["cost_parts"]
    r.append(f"Where this work's cost goes: the boss's own answers and decisions {cp['answers']:.0%}, re-reading the conversation "
             f"{cp['reread']:.0%} (of which long tool outputs {cp['long_outputs']:.0%}), saving it to the cache {cp['writes']:.0%}, "
             f"new input {cp['new']:.0%}. A helper can only take the long tool outputs; the rest is the boss's own work.")
    worth = [x for x in tools if x["handed"] and x["saved_share"][1] >= 0.01]
    small = [x for x in tools if x["median_output"] < MIN_OUTPUT and x not in worth]
    rare = [x for x in tools if x not in worth and x not in small and x["tool"] not in kept_back]
    span = _saving_span
    r.append(f"Hand-offs, from your logs: {handed:,} tool outputs of {MIN_OUTPUT:,} tokens or more entered the conversation and were "
             f"re-read by later requests of their task. A helper's summary of {high:.0%} to {low:.0%} of them"
             + (f" (measured: {measured['samples']} of your outputs through {measured['helper']})" if measured else " (assumed)")
             + ": that "
             f"{span(*share)} of this work's cost, after the helper's start-up ({SUBAGENT_BASE:,} tokens each) and the boss's "
             f"extra writing (up to {BOSS_EXTRA:.1%} of what the helper reads), as measured in published experiments.")
    for x in worth[:5]:
        r.append(f"  {x['tool']}: hand off the {x['handed']:,} of {x['steps']:,} calls whose output is {MIN_OUTPUT:,} tokens or more "
                 f"(median of those {x['median_handed']:,}); {span(*x['saved_share'])}.")
    if small:
        r.append("Keep with the planner, too small to hand off: " + ", ".join(f"{x['tool']} (median output {x['median_output']:,} tokens)"
                                                                            for x in small[:4]) + ".")
    if kept_back:
        r.append("Kept with the boss, as quick lookups were in the experiments: " + ", ".join(
            f"{name} ({n:,} long outputs)" for name, n in sorted(kept_back.items(), key=lambda kv: -kv[1])[:5])
                 + ". Their outputs are not re-read often enough to pay for a hand-off.")
    if rare:
        r.append("Large outputs, but too rare to matter (under 1% each): " + ", ".join(f"{x['tool']} ({x['handed']:,} calls)" for x in rare[:5]) + ".")
    reports = per_tool.get("SubagentHandback") or per_tool.get("Task") or per_tool.get("Agent")
    if reports and reports["sizes"] and statistics.median(reports["sizes"]) >= 10 * MIN_OUTPUT:
        r.append(f"Your existing subagents hand back a median {int(statistics.median(reports['sizes'])):,} tokens each. Asking them for "
                 "short reports saves part of this without any new model.")
    # Helpers: a paid model that public tests vouch for (one you use first), an owned model, or one trained on your own steps.
    public = _hosted_helper(bench, incumbent, flat, step_context)
    out["hosted_evidence"] = public
    chosen = [public["choice"]["model"]] if public and public["choice"] else []
    candidates = chosen if public else _helper_options(bench, flat, incumbent)
    for m in candidates:
        spec = bench.catalog.get(m) or {}
        if spec.get("input") is None or spec.get("output") is None:
            continue
        cost = [sum(t["helper_tokens"][k] for t in per_tool.values()) * spec["input"] / 1e6
                + sum(sum(x for x in t["sizes"] if x >= MIN_OUTPUT) for t in per_tool.values() if t["handed"])
                * keep * spec["output"] / 1e6 for k, keep in enumerate((high, low))]
        net = [(saved[k] - cost[k]) / total_cost for k in (0, 1)]
        used_here = sum(c.model == m for c in flat) >= 0.02 * len(flat)
        out["helpers"].append(dict(kind="hosted, already used" if used_here else "hosted, new", model=m, net_share=[round(x, 4) for x in net],
                                   evidence=public["choice"] if public else None,
                                   cost_share=round(cost[1] / total_cost, 4), cost_shares=[round(cost[1] / total_cost, 4), round(cost[0] / total_cost, 4)],
                                   share_of_requests=round(sum(c.model == m for c in flat) / len(flat), 4)))
        r.append(f"Paid helper: {m}. Running these steps on it costs about {cost[1] / total_cost:.0%} of this work's cost, "
                 f"so the net saving is {net[0]:.0%} to {net[1]:.0%}; no hardware, available today.")
    r.append(f"A hand-off needs about {step_context:,} tokens of context (90th percentile), not the whole conversation, so a much "
             "smaller model can take it.")
    pick = _owned_helper(bench, incumbent, step_context, hw)
    out["owned_choice"] = pick
    verdict = "frontier"
    if pick and pick.get("model"):
        m = pick["model"]
        pick["tag"] = _tag(bench, m)   # what `onism setup-helper` and `onism condense` call it
        r.append(f"Owned helper: {m}. {pick['why']}")
        r.extend("  " + x for x in pick["lines"])
        value = out["saved_per_30_days"][1]
        pick["value_per_30_days"] = value
        machine = None
        if not fixed and not pick["fits_here"] and owning is None and value is not None and value >= MIN_OWN:
            machine = advisor_machines.price(pick["memory_gib"], advisor_machines.work_hours(
                [c.timestamp for s in sessions for c in s], days))
            pick["machine"] = machine
        best = (machine or {}).get("cheapest")
        pick["worth_buying"] = bool(not fixed and owning is not None and value is not None and owning < value) or bool(
            best and best["monthly"] < value)
        if fixed:
            r.append("Hand-offs can free up plan capacity. A retained subscription pays for no new hardware.")
        elif not pick["fits_here"] and not pick["worth_buying"] and value is not None:
            if best:
                r.append(f"A machine for it does not pay: the hand-offs are worth about ${value:,.2f} per 30 days of what this work "
                         f"costs you, and the cheapest machine that holds it costs about {advisor_machines.usd(best['monthly'])} a month at public "
                         "prices. Use it only on a machine you already have.")
            else:
                r.append(f"Buying a machine for it does not pay: the hand-offs are worth about ${value:,.2f} per 30 days of what this "
                         f"work costs you, under the ${MIN_OWN:.0f} a month a machine needs to earn back. Use it only on a machine "
                         "you already have.")
        elif best:
            r.append(f"A machine for it pays: the hand-offs are worth about ${value:,.2f} per 30 days, and the cheapest machine that "
                     f"holds it costs about {advisor_machines.usd(best['monthly'])} a month at public prices:")
        if machine:
            r.extend("  " + x for x in advisor_machines.words(machine))
        out["helpers"].append(dict(kind="owned" if pick["passes"] else "owned, to measure", model=m, memory_gib=pick["memory_gib"],
                                   fits_here=pick["fits_here"], net_share=out["saved_share"]))
        out.update(model=m, fits_here=pick["fits_here"], memory_gib=pick["memory_gib"], tier=pick["tier"])
        if pick["fits_here"] or pick["worth_buying"]:
            verdict = ("hybrid" if pick["fits_here"] else "hybrid (rent a machine)" if best and best["kind"] == "rent" else
                       "hybrid (buy a machine)") if pick["passes"] else "measure first"
            if not pick["passes"]:
                out["deciding"] = [_helper_deciding(m, pick, incumbent, hybrid_saved=out["saved_share"], bench=bench)]
    elif pick and pick.get("no_tool_data"):
        small_model = bench.small_here(hw, step_context, largest=True)
        r.append("Owned helper: " + pick["why"] + (f" {small_model} is the largest that fits the computer Onism ran on: measure it on "
                                                    "your own sessions with onism check-quality." if small_model else ""))
        if small_model:
            out.update(model=small_model, fits_here=True)
            out["helpers"].append(dict(kind="owned, to measure", model=small_model, net_share=out["saved_share"]))
            verdict = "measure first"
            out["deciding"] = [_helper_deciding(small_model, dict(compaction_benchmarks=None, tool_benchmarks=None), incumbent,
                                                hybrid_saved=out["saved_share"], bench=bench)]
    elif pick:
        r.append("Owned helper: " + pick["why"])
    if measured and measured.get("local") and measured.get("facts_kept") is not None and verdict in ("measure first", "frontier"):
        # Your own measurement of a helper you run settles what public tests could not.
        kept, tag = measured["facts_kept"], measured.get("helper")
        speed = measured.get("speed")
        pace = (f" It wrote {speed['output_tokens_per_second']:,.1f} output tokens a second on this computer, end to end." if speed else "")
        if kept >= KEEP_MIN:
            verdict = "hybrid"
            r.append(f"Measured on your own outputs: {tag}, run yourself, kept {kept:.0%} of the key facts (Onism wants "
                     f"{KEEP_MIN:.0%}), so it takes the long steps." + pace)
            out["helpers"].insert(0, dict(kind="owned, measured", model=tag, fits_here=True, net_share=out["saved_share"]))
            out.update(model=tag, fits_here=True)
        else:
            verdict = "frontier"
            r.append(f"Measured on your own outputs: {tag}, run yourself, kept {kept:.0%} of the key facts, under the "
                     f"{KEEP_MIN:.0%} Onism wants, so the long steps stay with the boss." + pace)
        out["deciding"] = []
    vouched = any(h["kind"].startswith("hosted") and h["net_share"][0] > 0 and h.get("evidence") for h in out["helpers"])
    if any(h["kind"].startswith("hosted") and h["net_share"][0] > 0 for h in out["helpers"]) and (verdict == "frontier" or vouched):
        verdict = "hybrid"   # a paid helper public tests vouch for works now; an owned one stays the next step
    best_case = max([h["net_share"][1] for h in out["helpers"]] or [out["saved_share"][1]])
    if verdict != "frontier" and best_case < MIN_HANDOFF:
        # Any saving above zero used to make a hybrid; a change of setup needs a saving worth making.
        verdict = "frontier"
        out["too_small"] = round(best_case, 4)
        out["deciding"] = []
        r.append(f"Not worth the change: at best the hand-offs save {max(best_case, 0):.0%} of this work's cost, under the "
                 f"{MIN_HANDOFF:.0%} Onism wants before you change how your agent works. The plan above stays valid if that grows.")
    out["verdict"] = verdict
    top = worth[0]["tool"] if worth else None
    out["train_examples"] = dict(tool=top, count=per_tool[top]["handed"], needed=TRAIN_MIN) if top else None
    if top and per_tool[top]["handed"] >= TRAIN_MIN:
        r.append(f"Trained helper: your logs hold {per_tool[top]['handed']:,} {top} outputs a helper would have summarized; a small model "
                 f"trained on them is the specialist direction, measured with onism check-quality before use.")
    r.append("Quality risk: a summary can leave out a detail the planner needed, which costs a retry. Try it on a few of your own "
             "sessions first.")
    return out
