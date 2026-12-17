"""Where the cost of agent work goes, from counts only: models, kinds of turn, context size and cache.

The agent profile (advisor_agent) describes the shape of agent traffic and routes nothing. This breakdown prices it, at list
prices (API-EQUIVALENT, never actual spend), so the report can say where the money of a long agent history goes and which
parts a cheaper model you already use, or a local model, could at most take. Every amount is HEURISTIC: it is what the
same tokens would cost at another model's list price, assuming the same cache use. Whether the other model would do the
turn as well is not known from counts; `onism check-quality` measures that on your own requests.

Kinds of turn come from the tool name of a tool call only (never its arguments): reading or searching, editing, running a
command, handing work to a subagent, another tool, or a reply without a tool call.
"""
import re
from collections import Counter, defaultdict
from dataclasses import replace

from . import portfolio
from .advisor_agent import _tool

KINDS = (
    ("delegate", re.compile(r"(?i)^(task|agent|spawn|subagent|delegate)")),
    ("edit", re.compile(r"(?i)(edit|write|patch|replace|create|insert|notebook)")),
    ("run", re.compile(r"(?i)(bash|shell|exec|run|command|terminal|test)")),
    ("read", re.compile(r"(?i)(read|grep|glob|search|^ls$|list|fetch|view|find|cat|open|get)")),
)
LABELS = {"read": "read or search", "edit": "edit a file", "run": "run a command", "delegate": "hand work to a subagent",
          "tool": "other tool", "reply": "reply without a tool"}
LIGHT_OUTPUT = 200      # tokens: a turn that writes this little is a light turn, whatever its kind
MIN_USE = 0.05          # a model counts as one you already use when it serves at least this share of requests
BANDS = ((32_000, "under 32K"), (128_000, "32K to 128K"), (200_000, "128K to 200K"), (float("inf"), "over 200K"))


def kind(call):
    name = _tool(call.output)
    if name is None:
        return "reply"
    for label, pattern in KINDS:
        if pattern.search(name):
            return label
    return "tool"


def _band(tokens):
    return next(label for limit, label in BANDS if tokens < limit)


def _cost(call, spec):
    return portfolio.price(call, spec, True) if spec else None


def _write_cost(call, spec, full):
    if not call.cache_write_tokens or full is None:
        return 0.
    without = _cost(replace(call, input_tokens=call.input_tokens - call.cache_write_tokens, cache_write_tokens=0,
                            cache_write_1h_tokens=0), spec)
    return None if without is None else max(0., full - without)


def breakdown(calls, catalog, local_context=None):
    """The cost breakdown of `calls` (model ids already resolved to catalog keys), or None when there are too few requests."""
    if len(calls) < 20:
        return None
    priced = [(c, _cost(c, catalog.get(c.model))) for c in calls]
    total = sum(p for _, p in priced if p is not None)
    unpriced = sum(p is None for _, p in priced)
    uses = Counter(c.model for c in calls)
    by_model = defaultdict(lambda: Counter())
    by_kind = defaultdict(lambda: defaultdict(Counter))
    bands = defaultdict(Counter)
    write_cost = read_saving = 0.
    for c, p in priced:
        k = kind(c)
        for bucket in (by_model[c.model], by_kind[k][c.model], bands[_band(c.input_tokens)]):
            bucket["requests"] += 1
            bucket["output_tokens"] += c.output_tokens
            bucket["cost"] += p or 0.
        spec = catalog.get(c.model) or {}
        if p is not None:
            write_cost += _write_cost(c, spec, p) or 0.
            if c.cached_tokens and spec.get("input") is not None and spec.get("cached") is not None:
                read_saving += c.cached_tokens * (spec["input"] - spec["cached"]) / 1e6

    def share(x):
        return round(x / total, 4) if total else None

    # The strongest model you use on light turns, against the cheaper model you already use most.
    price_of = {m: (catalog.get(m) or {}).get("output") for m in uses}
    used = [m for m, n in uses.items() if n / len(calls) >= MIN_USE and price_of.get(m) is not None]
    light = None
    if len(used) >= 2:
        top = max(used, key=lambda m: price_of[m])
        cheaper = [m for m in used if price_of[m] < price_of[top]]
        if cheaper:
            alt = max(cheaper, key=lambda m: uses[m])
            now = then = 0.
            n = 0
            kinds = Counter()
            for c, p in priced:
                if c.model != top or p is None:
                    continue
                k = kind(c)
                if k == "delegate" or not (k == "read" or c.output_tokens <= LIGHT_OUTPUT):
                    continue
                q = _cost(replace(c, model=alt), catalog.get(alt))
                if q is None:
                    continue
                n += 1
                kinds[k] += 1
                now += p
                then += q
            light = dict(model=top, alternative=alt, requests=n, share_of_requests=round(n / len(calls), 4),
                         cost_now=round(now, 2), cost_on_alternative=round(then, 2), difference=round(now - then, 2),
                         share_of_total_cost=share(now - then), kinds={LABELS[k]: v for k, v in kinds.most_common()},
                         rule=f"turns on {top} that read or search, or write at most {LIGHT_OUTPUT} output tokens, "
                              "except turns that hand work to a subagent")
    fits = None
    if local_context:
        inside = [(c, p) for c, p in priced if c.input_tokens <= local_context]
        fits = dict(context=local_context, requests=len(inside), share_of_requests=round(len(inside) / len(calls), 4),
                    share_of_cost=share(sum(p or 0. for _, p in inside)))
    return dict(
        basis="API-EQUIVALENT list prices of the observed tokens; never actual spend. HEURISTIC throughout: a cheaper model's "
              "price says nothing about whether it would do the same turn as well.",
        requests=len(calls), unpriced_requests=unpriced, api_equivalent=round(total, 2),
        models=[dict(model=m, requests=v["requests"], share_of_requests=round(v["requests"] / len(calls), 4),
                     output_tokens=v["output_tokens"], cost=round(v["cost"], 2), share_of_cost=share(v["cost"]))
                for m, v in sorted(by_model.items(), key=lambda kv: -kv[1]["cost"])],
        kinds=[dict(kind=LABELS[k], requests=sum(v["requests"] for v in ms.values()),
                    cost=round(sum(v["cost"] for v in ms.values()), 2), share_of_cost=share(sum(v["cost"] for v in ms.values())),
                    by_model={m: v["requests"] for m, v in sorted(ms.items(), key=lambda kv: -kv[1]["requests"])})
               for k, ms in sorted(by_kind.items(), key=lambda kv: -sum(v["cost"] for v in kv[1].values()))],
        context=[dict(band=label, requests=bands[label]["requests"], cost=round(bands[label]["cost"], 2),
                      share_of_cost=share(bands[label]["cost"])) for _, label in BANDS if bands[label]["requests"]],
        cache=dict(writes_cost=round(write_cost, 2), writes_share_of_cost=share(write_cost),
                   saved_by_reads=round(read_saving, 2)),
        light_turns_on_strongest_model=light,
        local_fit=fits,
        cannot_say=["Whether a cheaper or local model would finish the same turns as well: run onism check-quality on them.",
                    "Whether a long context was needed: compacting or starting a new session changes what later turns cost, "
                    "and their quality."])
