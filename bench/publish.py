"""Reproduce the public site data from the bundled benchmark and invented CLI demo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from onism import __version__, advisor_bench, advisor_demo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/reference/comparisons.json"
MINI = "openai/gpt-4o-mini-2024-07-18"
LARGE = "meta-llama/llama-3.3-70b-instruct"
SMALL = "meta-llama/llama-3.1-8b-instruct"
GEMMA = "google/gemma-3-27b-it"
NAMES = {MINI: "GPT-4o mini", LARGE: "Llama 3.3 70B", SMALL: "Llama 3.1 8B",
         GEMMA: "Gemma 3 27B", "microsoft/phi-4": "Phi-4", "openai/gpt-4o-2024-11-20": "GPT-4o"}
PAIRS = [(MINI, SMALL), (MINI, LARGE), (MINI, GEMMA), (SMALL, LARGE), (LARGE, GEMMA),
         (LARGE, "microsoft/phi-4"), ("openai/gpt-4o-2024-11-20", LARGE)]


def compare(table, a, b):
    rows = []
    skipped = 0
    for key, meta in sorted(table["benchmarks"].items()):
        if meta["source"] != "epoch" or not meta["higher_is_better"]:
            continue
        left, right = [advisor_bench._distinct(table["_by_model"].get((m, key), [])) for m in (a, b)]
        if not (left or right):
            continue
        if len(left) != 1 or len(right) != 1 or left[0][1] != right[0][1]:
            skipped += 1
            continue
        if meta.get("protocol_column") and not left[0][1]:
            skipped += 1
            continue
        rows.append(dict(name=meta["name"], protocol=left[0][1], a=left[0][2], b=right[0][2],
                         description=meta["description"]))
    if not rows:
        raise ValueError(f"No matched scores for {a} and {b}")
    return dict(a=a, b=b, rows=rows, skipped=skipped)


def build():
    source = max((ROOT / "onism/data").glob("benchmarks-*.json"))
    table = advisor_bench.load(source)
    raw = json.loads(source.read_text(encoding="utf-8"))
    demo = []
    for upkeep in (3, 10):
        report = advisor_demo.example_report(upkeep)
        w = report["own_or_frontier"]["workflows"][0]
        bill = w["billing"]
        demo.append(dict(upkeep=upkeep, verdict=w["verdict"], total=report["current"]["total"],
                         covered=round(bill["covered_api"], 6), requests=w["requests"],
                         eligible=bill["requests"], model=w["tasks"]["extraction"]))
    epoch = raw["sources"]["epoch"]
    return dict(version=__version__, snapshot=source.name, sha256=sha256(source.read_bytes()).hexdigest(),
                date=raw["retrieved"], citation=epoch["citation"], source=epoch["url"], license=epoch["license_url"],
                scores=len(raw["scores"]), models=len({r["m"] for r in raw["scores"]}), names=NAMES,
                pairs=[compare(table, *pair) for pair in PAIRS], demo=demo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the published snapshot has drifted")
    args = parser.parse_args()
    result = build()
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.check:
        if OUT.read_text(encoding="utf-8") != payload:
            raise SystemExit("Data changed. Run python -m bench.publish and review the diff.")
    else:
        OUT.write_text(payload, encoding="utf-8")
    print(f"{result['scores']} scores, {result['models']} models, {len(result['pairs'])} pairs, {len(result['demo'])} scenarios")


if __name__ == "__main__":
    main()
