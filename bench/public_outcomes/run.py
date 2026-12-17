"""Does work Onism calls routine tolerate a cheaper model? Checked on real coding-agent outcomes from AgentLogs.

Usage, from the repository root:  python -I bench/public_outcomes/run.py DATA_DIR [--sample N]

AgentLogs (risenlab, CC BY 4.0) records real coding-agent sessions on public GitHub repositories: the prompt a developer gave,
the model that ran, and the pull request it worked on, which was merged or not. Onism's task rules label each opening prompt
(grouped per developer, so a repeated template counts as one), and the merge rate of cheaper and stronger models is compared
inside the work Onism calls routine and inside the rest. Onism's rule predicts a smaller gap on routine work (a 15-point bar
against 10, or 5 for hard work). Observational: developers chose the model, so the gap is a description, not a measured effect.
Prompts are read as data and never printed; only counts and rates are.
"""
import argparse
import collections
import contextlib
import io
import json
import math
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_catalog, advisor_hardware as hw, advisor_tasks  # noqa: E402
from onism.logs import Call  # noqa: E402

SMALL, LARGE = 5.0, 20.0   # USD per million output tokens: the helper class (haiku, mini, luna, flash), and the flagship class
REPO, REV = "risenlab/agentlogs", "26d873c4774c19038b3bfe53acf5931bf5d5798f"
FILES = [f"agent_sessions/part_0000{i}_of_00003.parquet" for i in range(3)] + [f"pull_requests/part_0000{i}_of_00005.parquet" for i in range(5)]


def get(path, out):
    target = out / path.replace("/", "__")
    if not target.exists():
        req = urllib.request.Request(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}", headers={"User-Agent": "onism-public-outcomes"})
        with urllib.request.urlopen(req, timeout=600) as r, open(target, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    return target


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--sample", type=int, default=60000, help="opening sessions to label (seeded sample; 0 for all)")
    a = ap.parse_args()
    data = a.data / "agentlogs"
    data.mkdir(parents=True, exist_ok=True)
    paths = [get(f, data) for f in FILES]
    merged = {}
    for p in paths[3:]:
        t = pq.read_table(p, columns=["id", "merged"])
        merged.update(zip(t.column("id").to_pylist(), t.column("merged").to_pylist()))
    rows = []
    for p in paths[:3]:
        t = pq.read_table(p, columns=["id", "session_index", "prompt", "model", "pull_request_artifact", "user"])
        for r in t.to_pylist():
            pr = (r["pull_request_artifact"] or {}).get("id")
            if r["session_index"] == 0 and r["model"] and r["prompt"] and pr in merged:
                rows.append((r["user"]["id"], r["id"], r["prompt"][:4000], r["model"].split(":")[-1], bool(merged[pr])))
    random.Random(20261216).shuffle(rows)
    if a.sample:
        rows = rows[:a.sample]
    rows.sort(key=lambda x: (x[0], x[1]))
    # Prices: the catalog's output price per million tokens for each model that ran.
    catalog = {**hw.extended(advisor_catalog.load()), **hw.MODELS}
    index = hw.index_of(catalog)
    def price(m):
        key = hw.canonical(m)
        key = key if key in catalog else hw.resolve(key, index)
        return (catalog.get(key) or {}).get("output")
    prices = {m: price(m) for m in {r[3] for r in rows}}
    priced = [r for r in rows if prices[r[3]]]
    tier_of = lambda m: "small" if prices[m] <= SMALL else "large" if prices[m] >= LARGE else "middle"
    calls = [Call(call_id=str(i), model=r[3], system="", prompt=r[2], messages=(("user", r[2]),), output="", input_tokens=len(r[2]) // 4,
                  output_tokens=0, timestamp=None, workflow="agentlogs", accepted=None) for i, r in enumerate(priced)]
    with contextlib.redirect_stdout(io.StringIO()):
        labels, _ = advisor_tasks.analyze(calls, [f"u{r[0]}" for r in priced])
    cells = collections.defaultdict(lambda: [0, 0])
    tasks = collections.Counter()
    for r, lab in zip(priced, labels):
        tier = tier_of(r[3])
        kind = "routine" if lab["routine"] else "elevated" if lab.get("difficulty") == "elevated" else "other"
        for group in (kind, "all", "task: " + lab["task"]):
            cells[(group, tier)][0] += r[4]
            cells[(group, tier)][1] += 1
        tasks[(lab["task"], kind)] += 1
    top = [t for t, _ in collections.Counter(lab["task"] for lab in labels).most_common(6)]
    out = dict(source=f"{REPO}@{REV[:10]}", opening_sessions_with_a_pull_request=len(rows), priced=len(priced),
               tiers=dict(small=f"output price up to ${SMALL:g}", middle="between", large=f"${LARGE:g} or more"), models={m: p for m, p in sorted(prices.items(), key=lambda kv: -(kv[1] or 0))},
               merge_rate={}, gap={})
    for group in ("routine", "other", "elevated", "all", *("task: " + t for t in top)):
        rates = {}
        for tier in ("small", "middle", "large"):
            k, n = cells[(group, tier)]
            rates[tier] = dict(merged=k, sessions=n, rate=round(k / n, 4) if n else None, interval=wilson(k, n))
        out["merge_rate"][group] = rates
        if rates["small"]["rate"] is not None and rates["large"]["rate"] is not None:
            out["gap"][group] = round(rates["large"]["rate"] - rates["small"]["rate"], 4)
    out["labels"] = {f"{t} ({k})": n for (t, k), n in tasks.most_common(20)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
