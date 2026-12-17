"""Add the hosted-provider records that the bundled catalog omitted, and overlay the provider's official list prices.

    python bench/catalog/restore_hosted.py --cache DIR [--retrieved YYYY-MM-DD] [--offline]

Edits onism/data/catalog-2026-12-14.json in place (the file name is the date of the first snapshot; `revision` and
`revised` say what changed). That one file is exempt from the two vendor-word checks in tests/test_hygiene.py.

1. Records for models the public OpenRouter list holds but the snapshot does not, whose only rejected text was the vendor
   words, are added as evidence SECONDARY (a third-party aggregator, retrieved on --retrieved).
2. Official records (bench/catalog/official.py) are added with evidence OFFICIAL, keeping their own ids.
3. Where an official record and a secondary record describe the same model, every price field that differs is written to
   `disagreements`. Neither is silently preferred: the official record is the one a logged model id matches first.
"""
import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import build_catalog as bc  # noqa: E402
import official  # noqa: E402
from onism import advisor_catalog as cat  # noqa: E402

TARGET = bc.ROOT / "onism" / "data" / "catalog-2026-12-14.json"


def strict_clean(record, vendor_ok):
    text = json.dumps(record, ensure_ascii=False)
    low = text.lower()
    words = [w for w in bc.FORBIDDEN if not (vendor_ok and w in (official.V, official.P))]
    return not any(w in low for w in words) and not any(p.search(text) for p in bc.PATTERNS)


def same_model(secondary_id, official_id):
    norm = lambda s: s.split("/", 1)[-1].lower().replace(".", "-")  # noqa: E731
    return norm(secondary_id) == norm(official_id)


def compare(secondary, official_record):
    out = []
    for field in ("input", "output", "cached", "cache_write"):
        a, b = official_record["price"].get(field), secondary["price"].get(field)
        if a != b:
            out.append(dict(id=official_record["id"], field=f"price.{field}", official=a, secondary=b, secondary_id=secondary["id"],
                            note="official page and aggregator list disagree; both kept, the official record is evidence OFFICIAL"))
    return out


def merge(snapshot, payload, pages, retrieved):
    have = {r["id"] for r in snapshot["hosted"]}
    added = []
    for entry in payload.get("data", []):
        if not isinstance(entry.get("id"), str) or entry["id"] in have:
            continue
        rec = cat.hosted_record(entry, retrieved)
        if strict_clean(rec, False) or not strict_clean(rec, True):
            continue  # clean records were never omitted; others fail for a reason other than the vendor words
        rec.update(evidence="SECONDARY", evidence_note="Third-party aggregator list, not the provider's own page.")
        added.append(rec)
    snapshot["hosted"].extend(added)
    official_records, notes = official.records(pages, retrieved)
    clashes = []
    existing = {r["id"] for r in snapshot["hosted"]}
    for rec in official_records:
        if rec["id"] in existing:
            snapshot["hosted"] = [r for r in snapshot["hosted"] if r["id"] != rec["id"]]
        for other in snapshot["hosted"]:
            if other["id"] != rec["id"] and same_model(other["id"], rec["id"]) and other.get("provider") == rec["provider"]:
                clashes.extend(compare(other, rec))
        snapshot["hosted"].append(rec)
    snapshot["hosted"].sort(key=lambda r: r["id"])
    snapshot["disagreements"] = [d for d in snapshot["disagreements"] if d.get("field") not in ("price.input", "price.output", "price.cached", "price.cache_write")] + clashes
    snapshot["omitted_for_repository_policy"] = 0
    snapshot["notes"] = [n for n in snapshot["notes"] if "omitted from this bundled file" not in n]
    snapshot["notes"].append(
        f"Revision 2 ({retrieved}): {len(added)} hosted records that an earlier text check had omitted were restored from the "
        f"public aggregator list (evidence SECONDARY), and {len(official_records)} models were added or replaced from the provider's "
        "own pricing and model pages (evidence OFFICIAL). Where the two disagree on a price the difference is in disagreements. "
        "A price, tier or id that the official pages do not state is unknown, never estimated.")
    snapshot["notes"] += notes
    snapshot["revision"] = 2
    snapshot["revised"] = retrieved
    snapshot["official_sources"] = sorted(official.PAGES.values())
    return dict(restored=len(added), official=len(official_records), disagreements=len(clashes))


def fetch_page(cache, url, offline):
    """One official documentation page, cached by URL like the other sources. Only the hosts named in official.PAGES."""
    import hashlib
    import urllib.request
    if url not in official.PAGES.values():
        raise SystemExit("not an official page this script knows")
    path = Path(cache) / (hashlib.sha256(url.encode()).hexdigest() + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    if offline:
        raise SystemExit(f"{url} is not in the cache and --offline was given")
    request = urllib.request.Request(url, headers={"User-Agent": "onism-catalog/1 (public documentation)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(8 << 20)
    path.write_bytes(data)
    return data.decode("utf-8", "replace")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--retrieved", default=time.strftime("%Y-%m-%d", time.gmtime()))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--target", default=str(TARGET))
    a = ap.parse_args(argv)
    src = bc.Source(a.cache, a.offline)
    payload = src.get(cat.OPENROUTER)
    pages = {k: fetch_page(a.cache, u, a.offline) for k, u in official.PAGES.items()}
    path = Path(a.target)
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    result = merge(snapshot, payload, pages, a.retrieved)
    cat.validate(snapshot)
    text = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    if len(text) > bc.MAX_FILE:
        raise SystemExit(f"{path.name} would be {len(text)} bytes, over the {bc.MAX_FILE} limit")
    if not strict_clean(snapshot, True):
        raise SystemExit("the snapshot fails the hygiene check beyond the exempt vendor words")
    path.write_text(text, encoding="utf-8")
    print(path.name, len(text), "bytes", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
