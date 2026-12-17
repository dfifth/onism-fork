"""Fetch public leaderboard data (network) and rebuild the bundled benchmark table. Run separately from the offline CLI.

    python bench/advisor_bench/refresh.py --raw data/advisor_bench            # fetch, build, print counts
    python bench/advisor_bench/refresh.py --raw data/advisor_bench --offline  # rebuild from files already saved

The downloads stay under data/ (untracked). Only the compact derived table is written to onism/data/. The date is
today's UTC date unless --date is given; the output name is benchmarks-<date>.json.
"""
import argparse
import json
import re
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402

HOSTS = ("https://epoch.ai/", "https://raw.githubusercontent.com/", "https://gorilla.cs.berkeley.edu/", "https://taubench.com/",
         "https://storage.googleapis.com/crfm-helm-public/")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
LIMIT = 64 << 20


def fetch(url, dest):
    if not url.startswith(HOSTS):
        raise SystemExit("refusing a host that is not a documented public source")
    request = urllib.request.Request(url, headers={"User-Agent": "onism-benchmark-refresh"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise SystemExit("download exceeds the size limit")
    dest.write_bytes(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/advisor_bench"))
    ap.add_argument("--offline", action="store_true", help="do not download; use files already in --raw")
    ap.add_argument("--date", default=datetime.now(timezone.utc).date().isoformat())
    ap.add_argument("--out", type=Path, help="output table (default: onism/data/benchmarks-<date>.json)")
    a = ap.parse_args(argv)
    a.raw.mkdir(parents=True, exist_ok=True)
    archive, readme = a.raw / "benchmark_data.zip", a.raw / "vectara-README.md"
    if not a.offline:
        fetch(build.EPOCH_URL, archive)
        fetch(build.SOURCES["vectara"]["download"], readme)
        fetch(build.SOURCES["bfcl"]["download"], a.raw / "bfcl-data_overall.csv")
        fetch(build.SOURCES["ruler"]["download"], a.raw / "ruler-README.md")
        (a.raw / "tau").mkdir(exist_ok=True)
        manifest = a.raw / "tau" / "manifest.json"
        fetch(build.SOURCES["tau"]["download"], manifest)
        for sid in json.loads(manifest.read_text(encoding="utf-8"))["submissions"]:
            if not SAFE_NAME.fullmatch(sid):
                raise SystemExit(f"refusing submission name {sid!r}")
            fetch(f"https://taubench.com/submissions/{sid}/submission.json", a.raw / "tau" / f"{sid}.json")
        (a.raw / "helm").mkdir(exist_ok=True)
        for copy, suite, release, group in build.HELM_FILES:
            base = f"{build.SOURCES['helm']['download']}{suite}/benchmark_output/releases/{release}/"
            fetch(base + f"groups/{group}", a.raw / "helm" / f"{copy}.json")
            fetch(base + "schema.json", a.raw / "helm" / f"{copy}-schema.json")
    folder = a.raw / "epoch"
    if not folder.exists():
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.filename.endswith(".csv") and "/" not in info.filename and ".." not in info.filename:
                    z.extract(info, folder)
    table = build.build(a.raw, a.date)
    out = a.out or build.OUT.with_name(f"benchmarks-{a.date}.json")
    out.write_text(build.dump(table), encoding="utf-8")
    m = table["matching"]
    print(f"wrote {out} ({out.stat().st_size} bytes): {m['stored_rows']} rows, {m['models_with_scores']} catalog models")
    for bid, c in m["per_benchmark"].items():
        print(f"  {bid:22s} rows {c['rows']:4d}  matched {c['matched_rows']:4d}  models {c['matched_models']:3d}  "
              f"date-rejected {c['rejected_by_release_date']}  unmatched names {c['unmatched_names']}")
    for fid, c in table["coverage"].items():
        print(f"  family {fid:22s} {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
