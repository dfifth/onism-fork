"""Precision of Onism's task labels on the AI-labelled WildChat sample: python -m bench.labels.score TEXTS.json [half]

TEXTS.json comes from bench.labels.fetch. The sample was stratified by the label Onism gave before the 2026-12-17 cue
fixes (up to 30 rows per label and half), so every row counts with the weight of its stratum: pool size over rows drawn.
A label counts as right when it is the labeller's primary label or one it listed as also fair. Unclear rows are dropped.
`half` is tune (the cue fixes were found there), held (never looked at while fixing), or omitted for both. With
`--mine MINE.jsonl` (from bench.labels.label) your labels replace the AI's for the rows you labelled, only those rows
count, and the agreement between you and the AI labeller is printed too."""
import collections
import json
import sys
from pathlib import Path

from onism import advisor_tasks
from onism.logs import Call

LABELS = Path(__file__).with_name("ai-labels-2026-12-17.json")


def task(text):
    call = Call(call_id="1", model="m", system="", prompt=text, messages=(("user", text),), output="",
                input_tokens=0, output_tokens=0, timestamp=0., workflow="chat", accepted=None)
    return advisor_tasks._signals(call, None)["task"]


def agreement(rows, mine):
    both = [(r, mine[r["id"]]) for r in rows if r["id"] in mine and not r["unclear"] and not mine[r["id"]]["unclear"]]
    if not both:
        return "no row labelled by both"
    same = sum(r["label"] == m["label"] for r, m in both)
    fair = sum(r["label"] in [m["label"], *m["also"]] or m["label"] in [r["label"], *r["also"]] for r, m in both)
    ai, you = collections.Counter(r["label"] for r, _ in both), collections.Counter(m["label"] for _, m in both)
    chance = sum(ai[k] * you[k] for k in ai) / len(both) ** 2
    kappa = (same / len(both) - chance) / (1 - chance) if chance < 1 else 1.0
    return (f"you and the AI labeller: same label on {same} of {len(both)} rows ({same / len(both):.0%}), "
            f"compatible on {fair}, kappa {kappa:.2f}")


def main(texts_path, half=None, mine_path=None):
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    if mine_path:
        mine = {}
        for line in Path(mine_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line); mine[m["id"]] = m
        print(agreement(data["rows"], mine))
        data["rows"] = [dict(r, label=mine[r["id"]]["label"], also=mine[r["id"]]["also"], unclear=mine[r["id"]]["unclear"])
                        for r in data["rows"] if r["id"] in mine]
    strata = data["strata"]
    predicted, right, raw, raw_right, truth, found = (collections.Counter() for _ in range(6))
    for row in data["rows"]:
        if row["unclear"] or (half and row["half"] != half) or row["id"] not in texts:
            continue
        stratum = strata[row["half"] + "|" + row["stratum"]]
        weight = stratum["pool"] / stratum["sampled"]
        label = task(texts[row["id"]])
        ok = label == row["label"] or label in row["also"]
        predicted[label] += weight; right[label] += weight * ok; raw[label] += 1; raw_right[label] += ok
        truth[row["label"]] += weight; found[row["label"]] += weight * ok
    total = sum(predicted.values())
    print(f"{'label':<20}{'share of pool':>14}{'precision':>11}{'right/rows':>12}")
    for label in sorted(predicted, key=lambda k: -predicted[k]):
        print(f"{label:<20}{predicted[label] / total:>14.1%}{right[label] / predicted[label]:>11.1%}"
              f"{raw_right[label]:>7}/{raw[label]}")
    wrong = 1 - sum(right.values()) / total - predicted["unknown"] / total
    print(f"right {sum(right.values()) / total:.1%}, wrong {wrong:.1%}, unknown {predicted['unknown'] / total:.1%} of the pool")
    print("recall: " + ", ".join(f"{k} {found[k] / v:.0%}" for k, v in truth.most_common(10)))


if __name__ == "__main__":
    args = sys.argv[1:]
    mine = None
    if "--mine" in args:
        at = args.index("--mine"); mine = args[at + 1]; del args[at:at + 2]
    main(*args[:2], mine_path=mine)
