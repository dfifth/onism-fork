"""Rebuild the synthetic metered example. Token counts describe unbundled bodies."""
import json
from pathlib import Path


def records():
    for i in range(120):
        repeated = i < 100
        prompt = f"Extract totals from invoice {i}" if repeated else f"Debug failing build {i}"
        yield dict(id=str(i), model="gpt-4o", timestamp=f"2026-03-{1+i//4:02d}T12:00:00Z",
                   prompt=prompt, output="42" if repeated else "Check the build log",
                   usage=dict(prompt_tokens=4000 if repeated else 10000,
                              completion_tokens=100 if repeated else 1000))


if __name__ == "__main__":
    path = Path(__file__).parent / "history" / "requests.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records()), encoding="utf-8")
