"""Check the bundled benchmark table against the saved public files. Offline: reads --raw and the table only.

    python bench/advisor_bench/check.py --raw data/advisor_bench [--table onism/data/benchmarks-2026-12-17.json]

Verifies, independently of the builder's own output:
  1. the saved files have the SHA-256 digests the table records;
  2. every stored score equals the value in its source file (re-read here from the CSV, JSON or leaderboard table);
  3. every stored model id is a catalog id and its source name matches it by the documented exact rule, and every
     row of a source without release dates has a dated witness within the date guard;
  4. rebuilding from the same files reproduces the table (including the per-family coverage) byte for byte;
  5. the recorded failed-gate numbers equal bench/advisor_bench/transfer-v1.json.
Exit status is nonzero when anything differs.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/advisor_bench"))
    ap.add_argument("--table", type=Path, default=build.OUT)
    a = ap.parse_args(argv)
    text = a.table.read_text(encoding="utf-8")
    table = json.loads(text)
    problems = []
    for sid in table["sources"]:
        digest, files = build.source_digest(a.raw, sid)
        if digest != table["sources"][sid]["sha256"]:
            problems.append(f"digest of the {sid} files differs from the table")
        if len(files) > 1 and len(files) != table["sources"][sid].get("file_count"):
            problems.append(f"file count of {sid} differs from the table")
    catalog = json.loads(build.CATALOG.read_text())
    entries = {e["id"]: e for e in catalog["hosted"] + catalog["open_weights"]}
    open_ids = {e["id"] for e in catalog["open_weights"]}
    witness, released = build.epoch_dates(a.raw), build.released_index(catalog)
    cache = {}

    def load_json(*parts):
        return json.loads(Path(a.raw, *parts).read_text(encoding="utf-8"))

    def source_values(bid):
        """{source name: [values]} for one benchmark, read again from the saved files."""
        meta = table["benchmarks"][bid]
        if bid in cache:
            return cache[bid]
        out = {}
        if meta["source"] == "epoch":
            with open(a.raw / "epoch" / meta["file"], newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if (r.get("Model version") or "").strip() and (r.get(meta["column"]) or "").strip():
                        out.setdefault(r["Model version"].strip(), []).append(float(r[meta["column"]]) / meta["divisor"])
        elif meta["source"] == "vectara":
            for line in (a.raw / "vectara-README.md").read_text(encoding="utf-8").splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 3 and re.fullmatch(r"[\d.]+ %", cells[1]) and "/" in cells[0]:
                    out.setdefault(cells[0], []).append(float(cells[2].split()[0]) / 100)
        elif meta["source"] == "bfcl":
            with open(a.raw / "bfcl-data_overall.csv", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if (r.get("Overall Acc") or "").endswith("%"):
                        out.setdefault(r["Model"].strip(), []).append(float(r["Overall Acc"][:-1]) / 100)
        elif meta["source"] == "tau":
            for sid in load_json("tau", "manifest.json")["submissions"]:
                res = load_json("tau", sid + ".json").get("results", {})
                if bid == "tau_bench_text" and all(isinstance(res.get(d), dict) and "pass_1" in res[d] for d in build.TAU_CORE):
                    out.setdefault(sid, []).append(sum(res[d]["pass_1"] for d in build.TAU_CORE) / 3 / 100)
                if bid == "tau_bench_knowledge" and isinstance(res.get("banking_knowledge"), dict) and "pass_1" in res["banking_knowledge"]:
                    out.setdefault(sid, []).append(res["banking_knowledge"]["pass_1"] / 100)
        elif meta["source"] == "helm":
            _, copy, header, divisor = next(c for c in build.HELM_COLUMNS if c[0] == bid)
            grid = load_json("helm", copy + ".json")[0]
            col = [h["value"] for h in grid["header"]].index(header)
            for row in grid["rows"]:
                cell = row[col]
                for rs in cell.get("run_spec_names", []):
                    m = re.search(r"model=([^,]+)", rs)
                    if m and isinstance(cell.get("value"), (int, float)):
                        out.setdefault(m.group(1), []).append(cell["value"] / divisor)
        else:
            for line in (a.raw / "ruler-README.md").read_text(encoding="utf-8").splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                link = re.match(r"\[[^\]]+\]\(https://huggingface\.co/([^)\s]+)\)", cells[0]) if cells else None
                if link and len(cells) >= 10 and re.fullmatch(r"[\d.]+", cells[9]):
                    out.setdefault(link.group(1), []).append(float(cells[9]) / 100)
        cache[bid] = out
        return out

    def helm_date(copy, key):
        schema = load_json("helm", copy + "-schema.json")
        return next((m.get("release_date") for m in schema["models"] if m["name"].replace("/", "_", 1) == key), None)

    refs = {build.advisor_bench.catalog_ref(i): i for i in entries}
    papers = {(p["m"], p["b"]): p for p in json.loads(build.PAPERS.read_text())["rows"]}
    for r in table["scores"]:
        source = table["benchmarks"][r["b"]]["source"]
        if source == "papers":   # copied from a paper table: it must equal its row in paper-scores.json and name a catalog entry
            if papers.get((r["m"], r["b"]), {}).get("v") != r["v"] or refs.get(r["m"], r["m"]) not in entries:
                problems.append(f"{r['b']} {r['r']}: not the row of paper-scores.json")
            continue
        r = dict(r, m=refs.get(r["m"], r["m"]))   # a hashed reference names one catalog entry
        if r["r"].startswith("h-"):   # a hashed source name: find the source name it stands for
            r = dict(r, r=next((n for n in source_values(r["b"]) if build.clean(n) == r["r"]), r["r"]))
        entry = entries.get(r["m"])
        if entry is None:
            problems.append(f"{r['m']} is not a catalog id")
            continue
        if not any(abs(v - r["v"]) < 1e-6 for v in source_values(r["b"]).get(r["r"], [])):
            problems.append(f"{r['b']} {r['r']}: value {r['v']} not found in the source file")
        slug = r["m"].split("/", 1)[1].lower()
        hf = (entry.get("huggingface") or "").lower()
        if source == "epoch":
            if re.sub(build.EFFORT.pattern, "", r["r"].lower()) != slug:
                problems.append(f"{r['r']} does not equal catalog id {r['m']} after the provider")
        elif source == "vectara":
            if r["r"].lower() not in (r["m"].lower(), hf):
                problems.append(f"{r['r']} does not match {r['m']} exactly")
        elif source in ("bfcl", "tau"):
            name = re.sub(r"\s*\((FC|Prompt)\)$", "", r["r"]) if source == "bfcl" else str(load_json("tau", r["r"] + ".json")["model_name"])
            if name.lower() != slug:
                problems.append(f"{r['r']} does not equal catalog id {r['m']} after the provider")
            if not build.witnessed(name.lower(), r["m"], {slug: r["m"]}, witness, released):
                problems.append(f"{r['r']} has no dated witness within {build.MAX_DATE_GAP_DAYS} days")
            if source == "tau" and r.get("s", "") != str(load_json("tau", r["r"] + ".json").get("reasoning_effort") or "").lower():
                problems.append(f"{r['r']}: setting differs from the submission")
        elif source == "helm":
            name = r["r"].replace("_", "/", 1).lower()
            if name != r["m"].lower() and not (r["m"] in open_ids and name == hf):
                problems.append(f"{r['r']} does not match {r['m']} exactly")
            copy = next(c[1] for c in build.HELM_COLUMNS if c[0] == r["b"])
            gap = build.date_gap(helm_date(copy, r["r"]) or "", released.get(r["m"]) or "")
            if gap is None or gap > build.MAX_DATE_GAP_DAYS:
                problems.append(f"{r['r']} fails the release-date guard")
        else:
            if r["m"] not in open_ids or r["r"].lower() != hf:
                problems.append(f"{r['r']} does not match open-weight entry {r['m']} exactly")
    rebuilt = build.dump(build.build(a.raw, table["retrieved"]))
    if rebuilt != text:
        problems.append("rebuilding from the saved files does not reproduce the table")
    if table["transfer_gate"] != build.gate():
        problems.append("transfer_gate differs from bench/advisor_bench/transfer-v1.json")
    for line in problems:
        print("PROBLEM", line)
    print(f"checked {len(table['scores'])} scores, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
