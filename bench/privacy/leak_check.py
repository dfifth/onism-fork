"""Check that an Onism report contains no conversation content from the history it was made from.

    python -m bench.privacy.leak_check HISTORY_PATH [HISTORY_PATH ...] -- REPORT_DIR

It walks the JSON and JSON-lines files under the history paths, collects long text values, samples them with a fixed
seed, and looks for 24-character windows of each sample in every report file. It prints COUNTS ONLY (never any text)
and exits 1 if any window is found. Standard library only; reads nothing outside the paths it is given.
"""
import json
import random
import sys
from pathlib import Path

WINDOW = 24
MAX_TEXTS = 200_000
SAMPLE = 4000


def texts(path):
    """Yield string values of at least 60 characters from JSON and JSON-lines files, bounded."""
    seen = 0
    for file in sorted(Path(path).rglob("*") if Path(path).is_dir() else [Path(path)]):
        if file.suffix.lower() not in (".json", ".jsonl", ".ndjson") or file.is_symlink() or not file.is_file():
            continue
        try:
            raw = file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        docs = []
        if file.suffix.lower() == ".json":
            try:
                docs = [json.loads(raw)]
            except ValueError:
                continue
        else:
            for line in raw.splitlines():
                try:
                    docs.append(json.loads(line))
                except ValueError:
                    pass
        stack = docs
        while stack and seen < MAX_TEXTS:
            item = stack.pop()
            if isinstance(item, str):
                if len(item) >= 60:
                    seen += 1
                    yield item
            elif isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)


def product_text():
    """Whitespace-normalised text of the tool's own source, docs and examples (read-only, bounded)."""
    root = Path(__file__).resolve().parents[2]
    parts = []
    for top in ("onism", "docs", "examples", "README.md"):
        base = root / top
        for f in sorted(base.rglob("*") if base.is_dir() else [base]):
            if f.is_file() and not f.is_symlink() and f.suffix in (".py", ".md", ".json", ".html", ".txt") \
                    and f.stat().st_size < 5_000_000:
                parts.append(" ".join(f.read_text(encoding="utf-8", errors="ignore").split()))
    return "\n".join(parts)


def check(history_paths, report_dir, seed=20261215):
    pool = [t for p in history_paths for t in texts(p)]
    rng = random.Random(seed)
    sample = rng.sample(pool, min(SAMPLE, len(pool)))
    windows = []
    for t in sample:
        t = " ".join(t.split())
        if len(t) >= WINDOW:
            start = rng.randrange(0, len(t) - WINDOW + 1)
            windows.append(t[start:start + WINDOW])
    # Public model names and similar strings can appear both in a history and in the bundled public catalog.
    public = "\n".join(" ".join(f.read_text(encoding="utf-8", errors="ignore").split())
                       for f in sorted((Path(__file__).resolve().parents[2] / "onism" / "data").glob("*.json")))
    windows = [w for w in windows if w not in public]
    # Text that ships with the tool (source, docs, examples) is product text, not history. A history that contains
    # an earlier Onism report (for example an agent session that printed one) matches it legitimately.
    product = product_text()
    product_windows = [w for w in windows if w in product]
    windows = [w for w in windows if w not in product]
    reports = [f for f in Path(report_dir).rglob("*") if f.is_file()]
    body = "\n".join(" ".join(f.read_text(encoding="utf-8", errors="ignore").split()) for f in reports)
    hits = sum(w in body for w in windows)
    in_product = len({w for w in product_windows if w in body})
    return dict(texts_found=len(pool), windows_checked=len(windows), report_files=len(reports),
                windows_found_in_reports=hits, windows_matching_product_text=in_product)


if __name__ == "__main__":
    args = sys.argv[1:]
    cut = args.index("--")
    result = check(args[:cut], args[cut + 1])
    print(json.dumps(result))
    raise SystemExit(1 if result["windows_found_in_reports"] else 0)
