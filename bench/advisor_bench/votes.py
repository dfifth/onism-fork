"""Fetch the public Arena leaderboard (human votes on real prompts) and write onism/data/preference-votes-<date>.json.

    python bench/advisor_bench/votes.py --raw data/advisor_bench --date YYYY-MM-DD            # fetch, build, print counts
    python bench/advisor_bench/votes.py --raw data/advisor_bench --date YYYY-MM-DD --offline  # rebuild from the saved file

The Arena leaderboard dataset (lmarena-ai/leaderboard-dataset, CC BY 4.0) publishes, per category of prompt, a
Bradley-Terry rating fitted to people's votes between two anonymous answers to their own prompt. Onism does not turn a
rating into a success rate (bench/advisor_bench/README.md); it reads a rating pair for what the model behind the
ratings states: the share of votes one model is expected to win against the other. The advisor uses it only to
cross-check an "own" verdict that rests on benchmark scores (onism/advisor_votes.py).

Matching is exact, never fuzzy: the Arena name is lower-cased; a trailing parenthesis may hold reasoning-effort words,
which are dropped and kept as the row's setting, and at most one date, which is kept; blanks and dots become hyphens. The
result must equal the part after the provider of exactly one catalog id, spelled the same way. When several Arena rows
name one catalog id (one per effort setting), the row without a setting is kept, or else the one with the most votes.
Rows with fewer than MIN_VOTES votes are counted and not stored.
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_bench, datafiles  # noqa: E402

DATASET = "lmarena-ai/leaderboard-dataset"
CONFIG = "text_style_control"   # the default Arena view: ratings adjusted for answer length and formatting
CATEGORIES = ("overall", "creative_writing", "instruction_following", "coding", "math", "hard_prompts", "multi_turn")
API = "https://huggingface.co/api/datasets/" + DATASET
ROWS = "https://datasets-server.huggingface.co/filter"
PAGE = 100
MIN_VOTES = 300
EFFORT = {"minimal", "low", "medium", "high", "xhigh", "max", "thinking", "non-thinking", "reasoning", "non-reasoning", "instant"}
DATE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|\d{2}-\d{2})$")
BANNED = ("cla" + "ude", "anth" + "ropic")
SOURCE = dict(name="Arena leaderboard dataset (text, style control)", url="https://huggingface.co/datasets/" + DATASET,
              license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
              citation="LMArena, Arena leaderboard dataset, huggingface.co/datasets/lmarena-ai/leaderboard-dataset, text_style_control, latest split")
LIMIT = 16 << 20


def fetch_json(url):
    if not url.startswith(("https://huggingface.co/api/datasets/lmarena-ai/", "https://datasets-server.huggingface.co/")):
        raise SystemExit("refusing a host that is not the documented public source")
    request = urllib.request.Request(url, headers={"User-Agent": "onism-benchmark-refresh"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise SystemExit("download exceeds the size limit")
    return json.loads(data)


def download(dest):
    """Save the latest split of every category used, with the dataset revision it came from."""
    revision = fetch_json(API)["sha"]
    rows = []
    for cat in CATEGORIES:
        offset = 0
        while True:
            query = urllib.parse.urlencode(dict(dataset=DATASET, config=CONFIG, split="latest", where=f"\"category\"='{cat}'",
                                                offset=offset, length=PAGE))
            page = fetch_json(f"{ROWS}?{query}")
            got = [r["row"] for r in page.get("rows", [])]
            rows += got
            offset += len(got)
            if not got or offset >= page.get("num_rows_total", 0):
                break
    dest.write_text(json.dumps(dict(dataset=DATASET, config=CONFIG, revision=revision, rows=rows), sort_keys=True), encoding="utf-8")


def key(name):
    """(normalized name, setting) of one Arena model name, or (None, None) when its parenthesis cannot be read."""
    name = " ".join(str(name).split()).lower()
    m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", name)
    base, setting, date = (m.group(1), [], None) if m else (name, [], None)
    if m:
        for part in (p.strip() for p in m.group(2).split(",")):
            if part in EFFORT:
                setting.append(part)
            elif DATE.match(part) and date is None:
                date = part
            else:
                return None, None
    slug = re.sub(r"[ .]+", "-", base + (f" {date}" if date else ""))
    return slug, " ".join(setting)


def spelled(slug):
    return re.sub(r"[ .]+", "-", slug.lower())


def catalog_slugs(catalog):
    seen = {}
    for e in catalog["hosted"] + catalog["open_weights"]:
        cid = e["id"]
        if cid.startswith("~") or ":" in cid:
            continue
        seen.setdefault(spelled(cid.split("/", 1)[1]), set()).add(cid)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def hidden(text):
    return any(w in text.lower() for w in BANNED)


def build(saved, catalog, retrieved):
    raw = json.loads(Path(saved).read_text(encoding="utf-8"))
    slugs = catalog_slugs(catalog)
    picked, counts = {}, {}
    for r in raw["rows"]:
        cat = r["category"]
        c = counts.setdefault(cat, dict(rows=0, matched_rows=0, few_votes=0, unmatched_names=0, variants_not_kept=0))
        c["rows"] += 1
        slug, setting = key(r["model_name"])
        cid = slugs.get(slug) if slug else None
        if cid is None:
            c["unmatched_names"] += 1
            continue
        if (r.get("vote_count") or 0) < MIN_VOTES:
            c["few_votes"] += 1
            continue
        c["matched_rows"] += 1
        best = picked.get((cat, cid))
        rank = (setting == "", r.get("vote_count") or 0)
        if best is None or rank > best[0]:
            if best is not None:
                c["variants_not_kept"] += 1
            picked[(cat, cid)] = (rank, r, setting)
        else:
            c["variants_not_kept"] += 1
    ratings = {}
    for (cat, cid), (_, r, setting) in sorted(picked.items()):
        model = advisor_bench.catalog_ref(cid) if hidden(cid) else cid
        name = "h-" + hashlib.sha256(r["model_name"].encode()).hexdigest()[:8] if hidden(r["model_name"]) else r["model_name"]
        ratings.setdefault(cat, {})[model] = dict(rating=round(r["rating"], 2), lower=round(r["rating_lower"], 2),
                                                  upper=round(r["rating_upper"], 2), votes=int(r["vote_count"]), name=name,
                                                  **({"setting": setting} if setting else {}))
    published = sorted({r.get("leaderboard_publish_date") for r in raw["rows"] if r.get("leaderboard_publish_date")})
    return dict(schema=1, kind="public_preference_ratings", retrieved=retrieved,
                source=dict(SOURCE, config=raw["config"], revision=raw["revision"], published=published[-1] if published else None,
                            sha256=hashlib.sha256(Path(saved).read_bytes()).hexdigest()),
                meaning="Bradley-Terry ratings on the Elo scale: model A is expected to win 1 / (1 + 10 ** ((B - A) / 400)) of the votes "
                        "between A and B on prompts of that category. A vote share, not a success rate.",
                matching=dict(min_votes=MIN_VOTES, per_category=counts,
                              rule="Exact: lower-cased Arena name, effort words in a trailing parenthesis dropped, one date kept, blanks and dots as "
                                   "hyphens, equal to the part after the provider of exactly one catalog id spelled the same way."),
                catalog=Path(datafiles.latest("catalog")).name, ratings=ratings)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=Path("data/advisor_bench"))
    ap.add_argument("--date", default=datetime.now(timezone.utc).date().isoformat())
    ap.add_argument("--out", type=Path, help="default: onism/data/preference-votes-<date>.json")
    ap.add_argument("--offline", action="store_true", help="use the file already saved in --raw")
    a = ap.parse_args(argv)
    a.raw.mkdir(parents=True, exist_ok=True)
    saved = a.raw / f"arena-{CONFIG}.json"
    if not a.offline:
        download(saved)
    catalog = json.loads(datafiles.latest("catalog").read_text(encoding="utf-8"))
    doc = build(saved, catalog, a.date)
    out = a.out or datafiles.DATA / f"preference-votes-{a.date}.json"
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out.name}: revision {doc['source']['revision'][:12]}, published {doc['source']['published']}")
    for cat, c in doc["matching"]["per_category"].items():
        print(f"  {cat:22s} rows {c['rows']:4d}  stored {len(doc['ratings'].get(cat, {})):3d}  unmatched {c['unmatched_names']:4d}  "
              f"few votes {c['few_votes']}  other settings {c['variants_not_kept']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
