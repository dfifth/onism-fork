"""Do answers labelled "close call" flip more easily than answers labelled "clear"? A check of the How sure label.

Usage, from the repository root:  python -I bench/public_users/stability.py DATA_DIR [--dataset tracelab|freeinference]
                                   [--users N] [--draws K] [--seed S]

For each user of the public traces that bench/public_users/run.py reads, Onism runs once as published, then K more times
with its inputs nudged at random, all at once:

- public scores: every score of every model moves by up to SCORE_STEP points, up or down;
- prices: every listed price (yours and the helpers') is multiplied by one factor between 1 / PRICE_STEP and PRICE_STEP;
- use: a random USE_DROP of your sessions is left out, as if the logs had been a little shorter.

It prints, per How sure level of the published answer, how many users had it, the share of nudged runs whose main answer
(own, split, hybrid, measure first, frontier) differs from the published one, and what it flipped to. Only counts are printed.
"""
import argparse
import collections
import copy
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
from onism import advisor_decide  # noqa: E402

SCORE_STEP = 0.03   # three points: about the spread between two runs of one public benchmark
PRICE_STEP = 1.25   # a quarter up or a fifth down: the size of a list price change
USE_DROP = 0.2      # a fifth of the sessions


def nudged_decide(rng, real):
    def decide(calls, session_ids, rows, snapshot, table, p, days, workflow_costs, catalog=None, hw=None):
        table = copy.deepcopy(table)
        for r in table.get("scores", ()):
            if isinstance(r.get("v"), (int, float)):
                r["v"] = min(1.0, max(0.0, r["v"] + rng.uniform(-SCORE_STEP, SCORE_STEP)))
        f = PRICE_STEP ** rng.uniform(-1, 1)
        catalog = {m: {k: (v * f if k in ("input", "output", "cached", "write", "write_1h") and isinstance(v, (int, float)) else v)
                       for k, v in spec.items()} if isinstance(spec, dict) else spec for m, spec in (catalog or {}).items()}
        snapshot = copy.deepcopy(snapshot)
        for h in snapshot.get("hosted", ()):
            for k, v in list((h.get("price") or {}).items()):
                if isinstance(v, (int, float)):
                    h["price"][k] = v * f
        workflow_costs = {k: dict(v, cost=v.get("cost", 0) * f) for k, v in workflow_costs.items()}
        return real(calls, session_ids, rows, snapshot, table, p, days, workflow_costs, catalog, hw)
    return decide


def main_answer(report):
    works = (report or {}).get("own_or_frontier", {}).get("workflows") or []
    if not works:
        return None, None
    return works[0]["verdict"].split(" (")[0], (works[0].get("confidence") or {}).get("level")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--dataset", choices=("tracelab", "freeinference"), default="tracelab")
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    data = a.data / a.dataset
    data.mkdir(parents=True, exist_ok=True)
    users = run.tracelab(data) if a.dataset == "tracelab" else run.freeinference(data)
    rng = random.Random(a.seed)
    real = advisor_decide.decide
    by_level = collections.defaultdict(lambda: dict(users=0, runs=0, flips=0, to=collections.Counter()))
    errors = 0
    ordered = sorted(users.items(), key=lambda kv: -sum(len(v) for v in kv[1].values()))
    for i, (_, sessions) in enumerate(ordered):
        if a.users and i >= a.users:
            break
        try:
            base, level = main_answer(run.analyze_user(sessions))
        except Exception:   # counted, as in run.py
            errors += 1
            continue
        if base is None:
            continue
        cell = by_level[str(level)]
        cell["users"] += 1
        for _ in range(a.draws):
            kept = dict(sessions)
            names = sorted(kept)
            for name in rng.sample(names, int(len(names) * USE_DROP)) if len(names) > 1 else ():
                kept.pop(name)
            advisor_decide.decide = nudged_decide(rng, real)
            try:
                answer, _ = main_answer(run.analyze_user(kept))
            except Exception:
                errors += 1
                continue
            finally:
                advisor_decide.decide = real
            cell["runs"] += 1
            cell["flips"] += answer != base
            if answer != base:
                cell["to"][f"{base} -> {answer}"] += 1
    out = dict(dataset=a.dataset, draws=a.draws, seed=a.seed, errors=errors, score_step=SCORE_STEP, price_step=PRICE_STEP,
               use_drop=USE_DROP, by_level={k: dict(v, to=dict(v["to"].most_common()), flip_share=round(v["flips"] / v["runs"], 3) if v["runs"] else None)
                                            for k, v in sorted(by_level.items())})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
