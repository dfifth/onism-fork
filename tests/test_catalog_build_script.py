"""The catalog build script: repository-policy filtering, split files, reproducible replay from a cache."""
import importlib.util
import json
import pathlib

import pytest

from onism import advisor_catalog as cat

ROOT = pathlib.Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / "catalog" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_records_with_forbidden_text_or_addresses_are_dropped():
    build = script("build_catalog")
    assert build.clean(dict(id="a/b", note="fine"))
    assert not build.clean(dict(note="by " + "anth" + "ropic"))
    assert not build.clean(dict(note="mail someone" + "@" + "example.org"))
    assert not build.clean(dict(note="host 10." + "1.2.3"))
    assert not build.clean(dict(path="/ho" + "me/x"))


def test_split_moves_listings_and_keeps_a_summary():
    build = script("build_catalog")
    snap = dict(open_weights=[dict(id="a/b", gguf_repos=[dict(repo="r/s", files={"Q8_0": 1, "Q4_K_M": 2})]), dict(id="c/d")])
    repos = build.split_gguf(snap)
    assert repos == {"a/b": [dict(repo="r/s", files={"Q8_0": 1, "Q4_K_M": 2})]}
    assert snap["open_weights"][0]["gguf_summary"] == dict(repos=1, top_repo="r/s", quants=["Q4_K_M", "Q8_0"])
    assert "gguf_repos" not in snap["open_weights"][0]


def test_disagreements_are_recorded_not_resolved():
    build = script("build_catalog")
    snap = dict(open_weights=[dict(id="a/b", disagreements=["size differs"], tool_use=dict(openrouter=True, chat_template=False)),
                              dict(id="c/d", disagreements=[], tool_use=dict(openrouter=None, chat_template=True))])
    found = build.disagreements(snap)
    assert [(d["id"], d["field"]) for d in found] == [("a/b", "parameters_billion"), ("a/b", "tool_use")]


def test_replay_from_cache_is_byte_identical(tmp_path):
    build = script("build_catalog")
    from tests.test_advisor_catalog import PAYLOAD, deep_fetch
    cache = tmp_path / "cache"
    cache.mkdir()
    import hashlib

    def store(url, body):
        (cache / (hashlib.sha256(url.encode()).hexdigest() + ".bin")).write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())
    store(cat.OPENROUTER, PAYLOAD)
    src = build.Source(cache, offline=True)
    # Pre-fill every URL the fake knows by recording what the build asks for, using the fake as the upstream.
    seen = []
    real = cat.build

    def recording(payload, retrieved, fetch=None, **kw):
        def wrapped(url, limit=0, timeout=0):
            seen.append(url)
            out = deep_fetch(url, limit, timeout)
            store(url, out.encode() if isinstance(out, str) else out)
            return out
        return real(payload, retrieved, fetch=wrapped, workers=1)
    cat_build = cat.build
    try:
        cat.build = recording
        recording(PAYLOAD, "2026-12-14")
    finally:
        cat.build = cat_build
    assert seen
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    previous = tmp_path / "none.json"
    for out in (out1, out2):
        assert build.main(["--cache", str(cache), "--offline", "--retrieved", "2026-12-14", "--out-dir", str(out), "--previous", str(previous), "--workers", "1"]) == 0
    for name in ("catalog-2026-12-14.json", "catalog-gguf-2026-12-14.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    snap = cat.load(out1 / "catalog-2026-12-14.json")
    assert any(r.get("gguf_repos") for r in snap["open_weights"]) and snap["omitted_for_repository_policy"] == 0
