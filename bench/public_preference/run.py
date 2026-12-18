"""Do Onism's benchmark bars agree with people's votes on real prompts? Offline, from the bundled files only.

Usage, from the repository root:  python -I bench/public_preference/run.py [--json OUT]

For every pair of a closed model you might use now and an open model you might own, both in the bundled benchmark table
and in the bundled Arena votes (onism/data/preference-votes-*.json), it takes the gap Onism computes on each benchmark
family and the share of votes the closed model is expected to win on the matching category of real prompts. It prints,
per family: how many pairs, how well the gap orders the vote shares (Spearman), and at each bar how many pairs pass on
benchmarks and how many of those the votes contradict (the closed model still wins more than half the votes plus the
bar with both 95% intervals read in the open model's favour, the rule onism/advisor_votes.py applies), and how many pairs
fail on benchmarks although people prefer the open model at least as often (a saving the bar turns down).

Pairs share models, so they are not independent, and the votes are public aggregates, not your requests. Families that
judge agent work (agentic, code) are compared with coding prompts for information only: the advisor never applies votes
to agent jobs. Prints counts only.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_bars as bars, advisor_bench, advisor_catalog, advisor_votes  # noqa: E402
from onism.advisor_decide import _Bench  # noqa: E402

# (family as the advisor uses it, Arena category, label) ; families listed together are averaged as the advisor does
CHECKS = [
    (("knowledge",), "hard_prompts", "quick questions, explanations, research"),
    (("math",), "math", "math"),
    (("instruction_following",), "instruction_following", "writing and editing"),
    (("summarization",), "overall", "summaries (faithfulness only)"),
    (("instruction_following", "summarization"), "overall", "everyday chat, earlier rule (with summaries)"),
    (("instruction_following",), "overall", "everyday chat, current rule"),
    (("code",), "coding", "coding (agent work: information only)"),
    (("agentic",), "coding", "agent jobs (information only)"),
]
BARS = (("strict", bars.STRICT), ("other", bars.GAP), ("routine", bars.ROUTINE))


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x, y):
    if len(x) < 3:
        return None
    a, b = ranks(x), ranks(y)
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else None


def pairs(bench, fams, cat):
    rows = bench.votes.get(cat) or {}
    bids = [b for f in fams for b in bench.table["families"][f]["benchmarks"]]
    out = []
    for inc in sorted(bench.closed):
        if inc not in rows:
            continue
        ref = {b: bench.scores[inc][b] for b in bids if b in bench.scores[inc]}
        if not ref:
            continue
        for m in sorted(bench.owned):
            if m not in rows:
                continue
            gap, _ = bench.gap(m, fams, ref)
            if gap is None:
                continue
            c, i = rows[m], rows[inc]
            out.append(dict(incumbent=inc, candidate=m, gap=gap, share=advisor_votes.share(i["rating"], c["rating"]),
                            best=advisor_votes.share(i["lower"], c["upper"])))
    return out


def summarize(found):
    res = dict(pairs=len(found), models=len({p["candidate"] for p in found} | {p["incumbent"] for p in found}))
    rho = spearman([p["gap"] for p in found], [1 - p["share"] for p in found])
    res["spearman_gap_vs_open_share"] = round(rho, 3) if rho is not None else None
    for name, bar in BARS:
        passed = [p for p in found if p["gap"] >= -bar]
        bad = [p for p in passed if p["best"] > 0.5 + bar]
        missed = [p for p in found if p["gap"] < -bar and p["share"] <= 0.5]
        res[name] = dict(bar=bar, passes=len(passed), contradicted=len(bad), turned_down_but_preferred=len(missed),
                         median_incumbent_share=round(statistics.median(p["share"] for p in passed), 3) if passed else None)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=Path, help="also write the counts here")
    a = ap.parse_args(argv)
    bench = _Bench(advisor_catalog.load(), advisor_bench.load(), {})
    print(f"Votes: {bench.votes_source['name']}, published {bench.votes_source['published']} ({bench.votes_source['license']}).")
    print("Benchmark gap ordering vote shares (Spearman), and per bar: passes on benchmarks / of them contradicted by votes "
          "/ failed although people prefer the open model.\n")
    print(f"{'work':42s} {'category':22s} {'pairs':>5s} {'rho':>6s}   " + "   ".join(f"{n + ' ' + format(b * 100, '.0f'):14s}" for n, b in BARS))
    out = []
    for fams, cat, label in CHECKS:
        res = dict(families=list(fams), category=cat, label=label, **summarize(pairs(bench, fams, cat)))
        out.append(res)
        rho = "  —" if res["spearman_gap_vs_open_share"] is None else f"{res['spearman_gap_vs_open_share']:+.2f}"
        cells = "   ".join(f"{res[n]['passes']:4d}/{res[n]['contradicted']:<3d}/{res[n]['turned_down_but_preferred']:<3d}" for n, _ in BARS)
        print(f"{label:42s} {cat:22s} {res['pairs']:5d} {rho:>6s}   {cells}")
    if a.json:
        a.json.write_text(json.dumps(dict(votes=bench.votes_source, checks=out), indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
