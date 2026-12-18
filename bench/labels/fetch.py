"""Rebuild the text of the AI-labelled WildChat sample: python -m bench.labels.fetch OUT.json

Downloads the same 110 pages of WildChat-1M the sample was drawn from (about 5,500 rows) through the public dataset
viewer and keeps the first user turn of every labelled row. The text is not stored in this repository; only ids are."""
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

LABELS = Path(__file__).with_name("ai-labels-2026-12-17.json")
URL = ("https://datasets-server.huggingface.co/rows?dataset=allenai/WildChat-1M&config=default&split=train"
       "&offset={}&length=50")
TOTAL, PAGE, PAGES, SEED = 837987, 50, 110, 20261217


def pages():
    return sorted(random.Random(SEED).sample(range(0, TOTAL - PAGE), PAGES))


def main(out):
    wanted = {row["id"] for row in json.loads(LABELS.read_text(encoding="utf-8"))["rows"]}
    texts = {}
    for offset in pages():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(URL.format(offset), timeout=60) as response:
                    data = json.load(response)
                break
            except OSError:
                time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit(f"could not fetch the page at offset {offset}")
        for item in data["rows"]:
            row = item["row"]
            if row["conversation_hash"] in wanted and row["conversation_hash"] not in texts:
                first = next(t for t in row["conversation"] if t["role"] == "user")
                texts[row["conversation_hash"]] = first["content"]
    missing = wanted - set(texts)
    Path(out).write_text(json.dumps(texts), encoding="utf-8")
    print(f"{len(texts)} of {len(wanted)} prompts written to {out}" + (f"; {len(missing)} missing" if missing else ""))


if __name__ == "__main__":
    main(sys.argv[1])
