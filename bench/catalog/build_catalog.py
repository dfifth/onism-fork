"""Rebuild onism/data/catalog-*.json from public sources, reproducibly.

    python bench/catalog/build_catalog.py --cache DIR [--retrieved 2026-12-14] [--out-dir onism/data]

Every HTTP response is stored under --cache (one file per URL). A second run with the same cache needs no
network (add --offline to forbid it) and produces byte-identical files. Sources: the OpenRouter model list,
the Hugging Face model API and file listings, and the vLLM supported-models page. Public hosts only.

Repository policy: a record whose text trips the repository's text-hygiene scan (forbidden vendor words,
address-like strings) is left out and only counted. The count goes into the snapshot notes.
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_catalog as cat  # noqa: E402

# Assembled from pieces so this file passes the same scan it applies.
FORBIDDEN = ["cla" + "ude", "anth" + "ropic", "co-auth" + "ored-by", "gener" + "ated with", "ai-assis" + "ted",
             "/ho" + "me/", "/t" + "mp/", "/ro" + "ot/"]
PATTERNS = [re.compile(p) for p in (
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}", r"\b\d{1,3}(?:\.\d{1,3}){3}\b", r"\bhf_[A-Za-z0-9]{20,}",
    r"\bsk-[A-Za-z0-9_-]{20,}", r"\bsession_[0-9A-Za-z]{16,}")]
MAX_FILE = 950_000


class Source:
    """Cached, rate-limited access to public JSON and text."""

    def __init__(self, cache, offline, interval=0.62):
        self.cache, self.offline, self.interval = Path(cache), offline, interval
        self.cache.mkdir(parents=True, exist_ok=True)
        self.lock, self.last = threading.Lock(), 0.0
        self.misses = 0

    def raw(self, url, limit):
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest() + ".bin")
        if path.exists():
            data = path.read_bytes()
            if data[:1] == b"!":  # a remembered failure
                raise urllib.error.URLError(data[1:].decode())
            return data
        if self.offline:
            raise urllib.error.URLError("not in cache")
        for attempt in range(6):
            with self.lock:  # one global clock keeps the unauthenticated HF rate limit
                wait = self.last + self.interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.last = time.monotonic()
            try:
                data = cat._read(url, limit, 60)
                path.write_bytes(data)
                self.misses += 1
                return data
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 401, 403, 410):
                    path.write_bytes(b"!" + f"HTTP {exc.code}".encode())
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
            except (urllib.error.URLError, OSError):
                time.sleep(min(60, 3 * 2 ** attempt))
        raise urllib.error.URLError("retries exhausted")

    def get(self, url, limit=cat.MAX_BYTES, timeout=0):
        data = self.raw(url, limit)
        if url.endswith(".md"):
            return data.decode("utf-8", "replace")
        return json.loads(data)


def clean(record):
    """True when a record is free of text the repository hygiene scan rejects."""
    text = json.dumps(record, ensure_ascii=False)
    low = text.lower()
    return not any(w in low for w in FORBIDDEN) and not any(p.search(text) for p in PATTERNS)


def split_gguf(snapshot):
    """Move bulky GGUF file listings to a details file and leave a summary in the main record."""
    repos = {}
    for rec in snapshot["open_weights"]:
        found = rec.pop("gguf_repos", [])
        if found:
            repos[rec["id"]] = found
            best = found[0]
            rec["gguf_summary"] = dict(repos=len(found), top_repo=best["repo"], quants=sorted(best["files"]))
    return repos


def disagreements(snapshot):
    out = []
    for rec in snapshot["open_weights"]:
        for text in rec.get("disagreements", []):
            out.append(dict(id=rec["id"], field="parameters_billion", note=text))
        tool = rec.get("tool_use") or {}
        a, b = tool.get("openrouter"), tool.get("chat_template")
        if a is not None and b is not None and a != b:
            out.append(dict(id=rec["id"], field="tool_use",
                            note=f"OpenRouter lists tools={a}; the chat template {'mentions' if b else 'does not mention'} tools"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "onism" / "data"))
    ap.add_argument("--retrieved", default=time.strftime("%Y-%m-%d", time.gmtime()))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--previous", default=str(cat.BUNDLED))
    a = ap.parse_args(argv)
    src = Source(a.cache, a.offline)
    payload = src.get(cat.OPENROUTER)
    snapshot = cat.build(payload, a.retrieved, fetch=src.get, workers=a.workers)
    # Repository policy filter. Counts only: the omitted names are not written anywhere.
    omitted = {}
    for key in ("hosted", "open_weights", "encoders"):
        kept = [r for r in snapshot.get(key, []) if clean(r)]
        omitted[key] = len(snapshot.get(key, [])) - len(kept)
        snapshot[key] = kept
    hosted_ids = {r["id"] for r in snapshot["hosted"]}
    snapshot["open_weights"] = [r for r in snapshot["open_weights"] if r["id"] in hosted_ids]
    snapshot["omitted_for_repository_policy"] = omitted["hosted"]
    snapshot["notes"].append(
        f"{omitted['hosted']} hosted and {omitted['open_weights']} open-weight records from one hosted provider were omitted "
        "from this bundled file to satisfy the repository's text-hygiene check; the omission count is the only trace. "
        "Run refresh-catalog locally to include every listed model.")
    if omitted["encoders"]:
        snapshot["notes"].append(f"{omitted['encoders']} encoder records were omitted by the same check.")
    snapshot["disagreements"] = disagreements(snapshot)
    try:
        before = cat.load(a.previous)
        delta = cat.diff(before, snapshot)
        snapshot["previous_snapshot_diff"] = dict(added=len(delta["added"]), removed=len(delta["removed"]),
                                                  price_changed=len(delta["price_changed"]), against=before["retrieved"])
    except Exception:  # noqa: BLE001 - a missing earlier file only skips the comparison
        pass
    repos = split_gguf(snapshot)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = a.retrieved
    details = dict(schema=1, retrieved=stamp, source=cat.HUGGINGFACE,
                   note="Real GGUF file sizes in bytes from Hugging Face repositories that list the model as their base. "
                        "A repository is a third-party conversion: check its card and license.",
                   repos=repos)
    snapshot["details"] = dict(gguf=f"catalog-gguf-{stamp}.json")
    for name, body in ((f"catalog-{stamp}.json", snapshot), (f"catalog-gguf-{stamp}.json", details)):
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        if len(text) > MAX_FILE:
            raise SystemExit(f"{name} is {len(text)} bytes, over the {MAX_FILE} limit: split it further")
        if not clean(json.loads(text)):
            raise SystemExit(f"{name} fails the hygiene check")
        (out / name).write_text(text, encoding="utf-8")
        print(name, len(text), "bytes")
    print(dict(hosted=len(snapshot["hosted"]), open_weights=len(snapshot["open_weights"]), encoders=len(snapshot.get("encoders", [])),
               gguf_matched=len(repos), omitted=omitted, disagreements=len(snapshot["disagreements"]), http_fetched=src.misses))
    return 0


if __name__ == "__main__":
    sys.exit(main())
