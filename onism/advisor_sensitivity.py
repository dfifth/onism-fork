"""Which hand-set bars an answer rests on: move each bar down and up once, decide again, and keep the moves that flip it.

Every bar in advisor_bars is a round value, stated and not derived. This module does not make them better; it shows,
for one person's logs, which of them the answer actually depends on, so a reader knows which rule of thumb to doubt.
Each bar is moved to one lower and one higher round value (MOVES), one at a time, with every other bar left as it is.
A move that changes the main verdict of a workflow (own, split, hybrid, measure first or frontier) is recorded.

The decision is run again in this process, with the same inputs; nothing is read or sent anywhere. A run whose unmoved
answer differs from the answer being explained is not trusted, and nothing is reported. Bars are restored afterwards,
whatever happens.
"""
import time
from contextlib import contextmanager

from . import advisor_bars, advisor_confidence, advisor_decide, advisor_offload, advisor_training

# bar: (lower, higher, how to say it). Points are shares of a benchmark score; shares are of a workflow's requests.
MOVES = {
    "STRICT": (0.03, 0.08, "the quality bar for work where one failure is expensive ({v:.0%} below what you use now)"),
    "GAP": (0.05, 0.15, "the quality bar for most work ({v:.0%} below what you use now)"),
    "ROUTINE": (0.10, 0.20, "the quality bar for routine work ({v:.0%} below what you use now)"),
    "LONG_LOOP": (5, 20, "the length of a tool loop that makes one failure expensive ({v} calls in a row)"),
    "CORRECTIONS": (0.05, 0.20, "the share of correcting prompts that makes writing quality-sensitive ({v:.0%})"),
    "OWN_ALL": (0.80, 0.95, "the share of requests a model must cover to take the whole workflow ({v:.0%})"),
    "SPLIT_MIN": (0.40, 0.60, "the share of requests a model must cover to split the workflow ({v:.0%})"),
    "MIN_OWN": (75., 300., "the monthly cost below which a machine for the work is not worth it (${v:,.0f})"),
    "MIN_HANDOFF": (0.02, 0.10, "the smallest saving that makes a hand-off worth changing how you work ({v:.0%})"),
    "KEEP_MIN": (0.70, 0.90, "the share of key facts a measured helper must keep ({v:.0%})"),
    "PEERS": (1.5, 3.0, "how close in price closed models must be to count as peers of yours ({v:g} times)"),
}
MODULES = (advisor_bars, advisor_decide, advisor_offload, advisor_training, advisor_confidence)
MAX_SECONDS = 10.   # a very large history stops early; what was not checked is reported as not checked


def _verdicts(decision):
    return {w["workflow"]: w["verdict"].split(" ")[0] for w in (decision or {}).get("workflows") or ()}


@contextmanager
def moved(name, value):
    """Every module that reads the bar sees `value`; the bar's own value comes back afterwards."""
    saved = [(m, getattr(m, name)) for m in MODULES if hasattr(m, name)]
    try:
        for m, _ in saved:
            setattr(m, name, value)
        yield
    finally:
        for m, v in saved:
            setattr(m, name, v)


def check(run, base, clock=time.monotonic):
    """run(): the decision again, with the same inputs. base: the decision being explained.

    Returns dict(flips=[...], checked=[bar names], unchecked=[bar names]) or None when the unmoved rerun disagrees."""
    want = _verdicts(base)
    if not want or _verdicts(run()) != want:
        return None
    start, flips, checked = clock(), [], []
    names = list(MOVES)
    for i, name in enumerate(names):
        if clock() - start > MAX_SECONDS:
            return dict(flips=flips, checked=checked, unchecked=names[i:])
        low, high, words = MOVES[name]
        now = getattr(advisor_bars, name)
        for value in (low, high):
            if value == now:
                continue
            with moved(name, value):
                got = _verdicts(run())
            for workflow, verdict in want.items():
                if got.get(workflow, verdict) != verdict:
                    flips.append(dict(bar=name, workflow=workflow, value=value, now=now, verdict=verdict,
                                      becomes=got[workflow], words=words))
        checked.append(name)
    return dict(flips=flips, checked=checked, unchecked=[])


def lines(result, workflow):
    """Plain sentences for one workflow: which bar, moved how far, flips it."""
    if not result:
        return []
    mine = [f for f in result["flips"] if f["workflow"] == workflow]
    if not mine:
        if result["unchecked"]:
            return []
        return [f"No single rule of thumb behind this answer changes it when moved one step up or down "
                f"({len(result['checked'])} checked)."]
    by_bar = {}
    for f in mine:
        by_bar.setdefault(f["bar"], []).append(f)
    parts = []
    for name, fs in by_bar.items():
        f = fs[0]
        now = f["words"].format(v=f["now"])
        moves = " or ".join(f"at {_value(name, x['value'])} it would be {x['becomes']}" for x in fs)
        parts.append(f"{now}: {moves}")
    return ["It rests on rules of thumb that, moved one step, change it: " + "; ".join(parts) + "."]


def _value(name, v):
    fmt = MOVES[name][2]
    inner = fmt[fmt.index("{"):fmt.index("}") + 1]
    return ("$" if "${" in fmt else "") + inner.format(v=v) + (" calls" if name == "LONG_LOOP" else "")
