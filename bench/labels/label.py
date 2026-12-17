"""Label the WildChat sample yourself, blind: python -m bench.labels.label TEXTS.json MINE.jsonl [--half held] [--limit N]

Shows one prompt at a time and never shows what Onism or the AI labellers chose. Type the label's number or name; add
others that are also fair after a plus (`19+18`); `u` marks the row unclear (add a label anyway if you can: `u 19`);
`s` skips, `q` quits. Answers are appended to MINE.jsonl at once, so you can stop and start again where you left off.
Read RUBRIC.md first. Then: python -m bench.labels.score TEXTS.json held --mine MINE.jsonl"""
import argparse
import json
import random
import shutil
import textwrap
from pathlib import Path

HERE = Path(__file__).parent
LABELS = ("coding", "debugging", "code review", "refactoring", "architecture", "code completion", "documentation",
          "automation", "agent", "tool use", "math", "analysis", "research", "classification", "extraction",
          "translation", "summarization", "editing", "writing", "explanation", "question", "conversation",
          "document processing")


def parse(answer):
    """(label, also, unclear) from what was typed, or None when it names no label the rubric lists."""
    answer = answer.strip().lower()
    unclear = answer == "u" or answer.startswith("u ")
    if unclear:
        answer = answer[1:].strip()
        if not answer:
            return None, [], True
    names = []
    for part in answer.split("+"):
        part = part.strip()
        name = LABELS[int(part) - 1] if part.isdigit() and 1 <= int(part) <= len(LABELS) else part
        if name not in LABELS:
            return None
        names.append(name)
    return names[0], [n for n in names[1:] if n != names[0]], unclear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts"); ap.add_argument("mine")
    ap.add_argument("--half", choices=("tune", "held")); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = json.loads((HERE / "ai-labels-2026-12-17.json").read_text(encoding="utf-8"))["rows"]
    texts = json.loads(Path(a.texts).read_text(encoding="utf-8"))
    rows = [r for r in rows if r["id"] in texts and (a.half is None or r["half"] == a.half)]
    random.Random(1).shuffle(rows)
    rows = rows[:a.limit] if a.limit else rows
    mine = Path(a.mine)
    done = {json.loads(line)["id"] for line in mine.read_text(encoding="utf-8").splitlines() if line.strip()} if mine.exists() else set()
    width = min(shutil.get_terminal_size().columns, 110)
    menu = "  ".join(f"{i}:{name}" for i, name in enumerate(LABELS, 1))
    todo = [r for r in rows if r["id"] not in done]
    for n, row in enumerate(todo, 1):
        print("\n" + "=" * width + f"\n{len(done) + n} of {len(rows)}\n")
        for para in texts[row["id"]].splitlines() or [""]:
            print(textwrap.fill(para, width) if para.strip() else "")
        print("\n" + textwrap.fill(menu, width))
        while True:
            answer = input("label> ")
            if answer.strip().lower() in ("q", "s"):
                break
            parsed = parse(answer)
            if parsed is not None:
                break
            print("Not a label. Type a number from the list, a name, `u`, `s` or `q`.")
        if answer.strip().lower() == "q":
            return
        if answer.strip().lower() == "s":
            continue
        label, also, unclear = parsed
        with mine.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(id=row["id"], label=label, also=also, unclear=unclear)) + "\n")
    print("\nAll rows labelled.")


if __name__ == "__main__":
    main()
