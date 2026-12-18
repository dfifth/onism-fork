"""Keep the benchmark counts the docs quote equal to the bundled table, so a data refresh cannot leave them stale.

    python bench/advisor_bench/doc_counts.py          # rewrite the counts in the docs from the bundled table
    python bench/advisor_bench/doc_counts.py --check  # fail if they differ (tests/test_doc_counts.py runs this)

Rewrites two sentences only: the table's size and per-family usable pairs in docs/reference/ADVISOR-LIMITATIONS.md, and
the bundled file name, score and model counts and retrieval date in docs/guides/ADVISOR.md. No network.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import datafiles  # noqa: E402

# family id: the words the limitations page uses, in the order it lists them
FAMILIES = [("code", "code"), ("math", "math"), ("knowledge", "knowledge"), ("summarization", "summarization"),
            ("agentic", "agentic"), ("document", "document processing"), ("compaction", "compaction"),
            ("instruction_following", "instruction following"), ("extraction", "extraction"),
            ("long_context", "long context"), ("tool_calling", "tool calling"), ("translation", "translation"),
            ("classification", "classification")]
LIMITS = ROOT / "docs" / "reference" / "ADVISOR-LIMITATIONS.md"
GUIDE = ROOT / "docs" / "guides" / "ADVISOR.md"


def facts(path=None):
    path = Path(path or datafiles.latest("benchmarks"))
    table = json.loads(path.read_text(encoding="utf-8"))
    cov = table["coverage"]
    return dict(file=path.name, retrieved=table["retrieved"], scores=len(table["scores"]),
                models=len({r["m"] for r in table["scores"]}), paired=cov["_all"]["models_with_usable_pair"],
                pairs=[(words, cov[fid]["usable_pairs"]) for fid, words in FAMILIES if fid in cov])


def rewrite(f, limits, guide):
    """(limits, guide) with the counts in `f`. Raises ValueError when a sentence is no longer where it was."""
    by_family = ", ".join(f"{w} {n}" + (" pairs" if i == 0 else "") for i, (w, n) in enumerate(f["pairs"]))
    rules = [
        ("limits", r"\(\d[\d,]* scores for \d+ catalog models,", f"({f['scores']:,} scores for {f['models']} catalog models,"),
        ("limits", r"\d+ of the catalog's models are in at least one usable pair\. Usable comparisons by family: [^.]*\.",
         f"{f['paired']} of the catalog's models are in at least one usable pair. Usable comparisons by family: {by_family}."),
        ("guide", r"`onism/data/benchmarks-[\d-]+\.json`: [\d,]+ public per-model scores for \d+ catalog models, retrieved [\d-]+",
         f"`onism/data/{f['file']}`: {f['scores']:,} public per-model scores for {f['models']} catalog models, "
         f"retrieved {f['retrieved']}"),
    ]
    texts = {"limits": limits, "guide": guide}
    for key, pattern, new in rules:
        found = re.findall(pattern, texts[key])
        if len(found) != 1:
            raise ValueError(f"expected one match of {pattern!r} in {key}, found {len(found)}")
        texts[key] = re.sub(pattern, lambda _: new, texts[key])
    return texts["limits"], texts["guide"]


def main(argv=None):
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    old = (LIMITS.read_text(encoding="utf-8"), GUIDE.read_text(encoding="utf-8"))
    new = rewrite(facts(), *old)
    if check:
        if new != old:
            raise SystemExit("The docs quote other benchmark counts than the bundled table. "
                             "Run python bench/advisor_bench/doc_counts.py and review the diff.")
        return 0
    for path, text, before in ((LIMITS, new[0], old[0]), (GUIDE, new[1], old[1])):
        if text != before:
            path.write_text(text, encoding="utf-8")
            print("updated", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
