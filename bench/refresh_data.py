"""Refresh the bundled data that public sources can rebuild, and say what still needs a person.

    python -m bench.refresh_data --work data/refresh [--date YYYY-MM-DD] [--summary refresh.md] [--offline]

Steps, each the script the project already documents, run in its own process so it reads the files the step before it
wrote:

1. the model catalog: bench/catalog/build_catalog.py, then bench/catalog/restore_hosted.py on the new file;
2. the public benchmark table: bench/advisor_bench/refresh.py, which matches scores to that new catalog, and the public
   Arena votes: bench/advisor_bench/votes.py, matched to the same catalog;
3. the older snapshot of each refreshed stem is removed (git keeps it), so the package holds one of each;
4. docs/reference/comparisons.json is rebuilt with bench/publish.py, and the counts the docs quote with
   bench/advisor_bench/doc_counts.py.

Downloads and caches stay under --work (keep it out of git; data/ is ignored). The other bundled files (plan limits,
machine prices, speed reference, long-context terms, delegation evidence) are copied by hand from pages and papers:
this script never edits them, and the summary lists any older than CURATED_DAYS so a person can check them.
Public hosts only; nothing from a user's history is read or sent. Used by .github/workflows/refresh-data.yml.
"""
import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from onism import advisor_catalog, datafiles  # noqa: E402

DATA = ROOT / "onism" / "data"
REBUILT = ("catalog", "catalog-gguf", "benchmarks", "preference-votes")
CURATED_DAYS = 60   # a hand-copied price or limit table older than this is worth a look


def run(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    done = subprocess.run([sys.executable, "-I", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(done.stdout)
    if done.returncode:
        sys.stderr.write(done.stderr)
        raise SystemExit(f"step failed: {args[0]}")
    return done.stdout


def prune(stem, keep, folder=DATA):
    """Remove every snapshot of `stem` but `keep`. Returns the removed names."""
    gone = []
    for _, path in datafiles.dated(stem, folder):
        if path.name != keep:
            path.unlink()
            gone.append(path.name)
    return gone


def counts(stem, path):
    """One table cell: the file and what it holds, in words."""
    if path is None:
        return "—"
    if stem == "catalog-gguf":
        return f"`{path.name}`"
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if stem == "benchmarks":
        return f"`{path.name}`: {len(doc['scores']):,} scores, {len({r['m'] for r in doc['scores']})} models"
    if stem == "preference-votes":
        return f"`{path.name}`: {len((doc.get('ratings') or {}).get('overall', {}))} models rated on all prompts"
    return f"`{path.name}`: {len(doc.get('hosted', [])):,} hosted, {len(doc.get('open_weights', [])):,} open-weight models"


def catalog_change(old, new):
    """What changed between two finished catalog snapshots, in words, with the names a reviewer should look at."""
    if not old or not new or old == new:
        return []
    delta = advisor_catalog.diff(advisor_catalog.load(old), advisor_catalog.load(new))
    name = lambda x: x if isinstance(x, str) else x.get("id", str(x))  # noqa: E731
    out = [f"Catalog against `{old.name}`: {len(delta['added'])} added, {len(delta['removed'])} removed, "
           f"{len(delta['price_changed'])} price changes."]
    for key, label in (("added", "Added"), ("removed", "Removed")):
        if delta[key]:
            ids = sorted(name(x) for x in delta[key])
            out.append(f"{label}: " + ", ".join(f"`{i}`" for i in ids[:15]) + (f" and {len(ids) - 15} more" if len(ids) > 15 else "") + ".")
    return out


def curated_ages(today, folder=DATA):
    out = []
    for stem, dates in sorted(datafiles.stems(folder).items()):
        if stem in REBUILT:
            continue
        age = (today - date.fromisoformat(dates[-1])).days
        out.append((stem, dates[-1], age))
    return out


def summary(today, before, after, removed, change=(), folder=DATA):
    lines = [f"# Data refresh {today.isoformat()}", "",
             "Rebuilt from public sources by `python bench/refresh_data.py`. Review the counts, then the test result below. "
             "A test that names a model or a count can fail because the data changed: that is for a person to judge.", "",
             "| Snapshot | Before | After |", "|---|---|---|"]
    for stem in REBUILT:
        lines.append(f"| {stem} | {before.get(stem, '—')} | {after.get(stem, '—')} |")
    for line in change:
        lines += ["", line]
    if removed:
        lines += ["", "Replaced files: " + ", ".join(f"`{x}`" for x in removed) + "."]
    old = [(s, d, a) for s, d, a in curated_ages(today, folder) if a > CURATED_DAYS]
    lines += ["", "## Copied by hand, not refreshed here", ""]
    if old:
        lines += [f"These are older than {CURATED_DAYS} days. Check their sources and copy newer figures by hand:", ""]
        lines += [f"- `{s}-{d}.json`: {a} days old" for s, d, a in old]
    else:
        lines.append(f"All hand-copied tables are under {CURATED_DAYS} days old.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "refresh", help="downloads and caches (untracked)")
    ap.add_argument("--date", default=datetime.now(timezone.utc).date().isoformat())
    ap.add_argument("--summary", type=Path, help="write a Markdown summary here (for a pull request body)")
    ap.add_argument("--offline", action="store_true", help="use only what --work already holds")
    a = ap.parse_args(argv)
    today = date.fromisoformat(a.date)
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    offline = ["--offline"] if a.offline else []
    before = {s: datafiles.latest(s, DATA) for s in REBUILT}
    before_counts = {s: counts(s, p) for s, p in before.items()}

    run("bench/catalog/build_catalog.py", "--cache", work / "catalog", "--retrieved", a.date, "--out-dir", DATA,
        "--previous", before["catalog"], *offline)
    catalog = DATA / f"catalog-{a.date}.json"
    run("bench/catalog/restore_hosted.py", "--cache", work / "catalog", "--retrieved", a.date, "--target", catalog, *offline)
    change = catalog_change(before["catalog"], catalog)   # after the restore, so both snapshots are finished ones
    removed = prune("catalog", catalog.name) + prune("catalog-gguf", f"catalog-gguf-{a.date}.json")
    bench = DATA / f"benchmarks-{a.date}.json"
    run("bench/advisor_bench/refresh.py", "--raw", work / "benchmarks", "--date", a.date, "--out", bench, *offline)
    removed += prune("benchmarks", bench.name)
    votes = DATA / f"preference-votes-{a.date}.json"
    run("bench/advisor_bench/votes.py", "--raw", work / "benchmarks", "--date", a.date, "--out", votes, *offline)
    removed += prune("preference-votes", votes.name)
    run("bench/publish.py")
    run("bench/advisor_bench/doc_counts.py")

    after = {s: datafiles.latest(s, DATA) for s in REBUILT}
    after_counts = {s: counts(s, p) for s, p in after.items()}
    text = summary(today, before_counts, after_counts, removed, change)
    print(text)
    if a.summary:
        a.summary.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
