"""Check the speed rule of onism/advisor_speed.py against measured llama.cpp speeds it was not given.

Usage, from the repository root:  python bench/speed_check/run.py
Each case in cases.json is a device whose reference run (Llama 2 7B Q4_0) is known and another model measured on the same
device: the Apple board's Q8_0 and F16 runs of the reference model, and the few comments that post another model beside
the reference. For each it prints the estimate (slow and fast ends) and the measurement, then counts how often the
measurement falls below the slow end, inside the range, or above the fast end, and by how much. Nothing is downloaded.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_speed  # noqa: E402


def check(cases):
    rows = []
    for c in cases:
        ref = dict(pp512=c["ref_pp512"], tg128=c["ref_tg128"])
        est = advisor_speed.model_speed(ref, c["size_gib"], c["parameters_billion"], moe=c.get("moe", False))
        for test, key in (("tg128", "decode"), ("pp512", "prefill")):
            if not c.get(test):
                continue
            slow, fast = est[key]
            m = c[test]
            where = "below" if m < slow else "inside" if fast is None or m <= fast else "above"
            rows.append(dict(case=f"{c['device']}, {c['model']}", test=test, measured=m, slow=slow, fast=fast, where=where,
                             over_fast=round(m / fast, 3) if fast else None, over_slow=round(m / slow, 3)))
    return rows


def main():
    data = json.loads((Path(__file__).with_name("cases.json")).read_text(encoding="utf-8"))
    rows = check(data["cases"])
    for r in rows:
        fast = f"{r['fast']:>8.1f}" if r["fast"] else "       -"
        print(f"{r['test']}  {r['measured']:>8.1f}  slow {r['slow']:>8.1f}  fast {fast}  {r['where']:6}  {r['case']}")
    summary = {}
    for test in ("tg128", "pp512"):
        xs = [r for r in rows if r["test"] == test]
        above = [r["over_fast"] for r in xs if r["where"] == "above"]
        summary[test] = dict(cases=len(xs), below=sum(r["where"] == "below" for r in xs),
                             inside=sum(r["where"] == "inside" for r in xs), above=len(above),
                             worst_above_fast=max(above, default=None),
                             median_over_slow=round(statistics.median(r["over_slow"] for r in xs), 3) if xs else None,
                             worst_below_slow=min((r["over_slow"] for r in xs if r["where"] == "below"), default=None))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
