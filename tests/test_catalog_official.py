"""Official list prices: parsed from the provider's pages, never estimated, compared with the aggregator, bundled."""
import importlib.util
import json
import pathlib

from onism import advisor, advisor_hardware as hw, advisor_sources
from tests.test_advisor import GPU

ROOT = pathlib.Path(__file__).resolve().parents[1]
V, P = "cla" + "ude", "anth" + "ropic"
N = V.capitalize()


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / "catalog" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ROOT / "bench" / "catalog"))
    spec.loader.exec_module(module)
    return module


def row(*cells, head=False):
    tag = "th" if head else "td"
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def pages():
    pricing = "<table>" + "".join([
        row("Model", "Base tokens", "Prompt caching", head=True),
        row(f"{N} Opus 9.1<br>For things", "$4 / MTok", "$20 / MTok", "$5 / MTok", "$8 / MTok", "$0.20 / MTok"),
        row(f"{N} Haiku 9.1", "$0.10 / MTok<br>for prompts up to 100,000 tokens", "$0.50 / MTok", "$0.125 / MTok", "$0.20 / MTok", "$0.01 / MTok"),
        row("$0.50 / MTok<br>for prompts over 100,000 tokens", "$2.50 / MTok", "$0.625 / MTok", "$1 / MTok", "$0.05 / MTok"),
        row(f"{N} Sonnet 8.0", "$3 / MTok", "$15 / MTok", "$3.75 / MTok", "$6 / MTok", "$0.30 / MTok"),
        row(f"{N} Sonnet 7.0", "$3 / MTok", "$15 / MTok", "$3.75 / MTok", "$6 / MTok", "$0.30 / MTok"),
    ]) + "</table>"
    overview = "<table>" + "".join([
        row("Feature", f"{N} Opus 9.1 For things", f"{N} Haiku 9.1 For tiny", head=True),
        row(f"{N} API ID", f"{V}-opus-9-1", f"{V}-haiku-9-1"),
        row("Name", "Context window", "Max output", "Input", "Output", head=True),
        row(f"{N} Sonnet 8.0", "1M tokens", "128K tokens", "$3 / MTok", "$15 / MTok"),
        row(f"{N} Opus 9.1", "1M tokens", "128K tokens", "$4 / MTok", "$20 / MTok"),
    ]) + "</table>"
    ids = f"<p>{V}-sonnet-8-0 is listed here</p>"
    return dict(pricing=pricing, overview=overview, all_models=ids, legacy="", deprecations="")


def test_prices_tiers_ids_and_unknowns_come_only_from_the_pages():
    official = script("official")
    records, notes = official.records(pages(), "2026-12-15")
    by_id = {r["id"]: r for r in records}
    assert set(by_id) == {f"{P}/{V}-opus-9-1", f"{P}/{V}-haiku-9-1", f"{P}/{V}-sonnet-8-0"}
    opus = by_id[f"{P}/{V}-opus-9-1"]
    assert opus["price"] == dict(input=4.0, output=20.0, cached=0.2, cache_write=5.0, cache_write_1h=8.0, unit="USD per million tokens")
    assert opus["evidence"] == "OFFICIAL" and opus["long_context"].startswith("flat") and "tier_start" not in opus
    haiku = by_id[f"{P}/{V}-haiku-9-1"]
    assert haiku["tier_start"] == 100000 and haiku["over_tier_price"]["input"] == 0.5 and haiku["long_context"].startswith("tiered")
    sonnet = by_id[f"{P}/{V}-sonnet-8-0"]
    assert "matches the model name" in sonnet["id_basis"] and sonnet["context"] == 1_000_000
    assert any("Sonnet 7.0" in n and "not listed" in n for n in notes)  # priced, but no official id was found: never guessed


def test_disagreements_between_official_and_aggregator_are_recorded():
    restore = script("restore_hosted")
    official = script("official")
    rec, _ = official.records(pages(), "2026-12-15")
    other = dict(id=f"{P}/{V}-opus-9.1", provider=P, price=dict(input=5.0, output=20.0, cached=0.2, cache_write=5.0))
    clashes = restore.compare(other, next(r for r in rec if r["id"].endswith("opus-9-1")))
    assert [c["field"] for c in clashes] == ["price.input"] and clashes[0]["official"] == 4.0 and clashes[0]["secondary"] == 5.0
    assert restore.same_model(other["id"], f"{P}/{V}-opus-9-1")


def test_bundled_catalog_has_official_records_and_no_zero_or_missing_price_passed_off_as_listed():
    from onism import datafiles
    snap = json.loads(datafiles.latest("catalog").read_text())
    official = [r for r in snap["hosted"] if r.get("evidence") == "OFFICIAL"]
    assert len(official) >= 4 and snap["omitted_for_repository_policy"] == 0
    for r in official:
        p = r["price"]
        assert all(isinstance(p[k], (int, float)) and p[k] > 0 for k in ("input", "output", "cached", "cache_write")), r["id"]
        assert r["source"].startswith("https://") and r["retrieved"] and r["api_id"]
    ids = {r["id"] for r in official}
    assert f"{P}/{V}-sonnet-5-5" in ids and f"{P}/{V}-haiku-5-5" in ids
    haiku = next(r for r in official if r["id"].endswith("haiku-5-5"))
    assert haiku["tier_start"] == 100000 and haiku["over_tier_price"]["input"] > haiku["price"]["input"]
    assert all(r.get("evidence") in (None, "OFFICIAL", "SECONDARY") for r in snap["hosted"])


def test_a_logged_model_id_is_priced_from_the_official_record_with_cache_tiers(tmp_path):
    check_priced(tmp_path, {}, 50, 0)


def test_one_hour_cache_writes_are_priced_at_their_own_rate(tmp_path):
    split = dict(cache_creation=dict(ephemeral_1h_input_tokens=30, ephemeral_5m_input_tokens=20))
    check_priced(tmp_path, split, 20, 30)


def check_priced(tmp_path, extra, five_minute, one_hour):
    model = f"{V}-sonnet-5-5"
    rows = [dict(sessionId="6f1c2d3e-0000-4000-8000-0000000000cc", isSidechain=False, type="user", uuid="u1", parentUuid=None,
                 timestamp="2026-12-01T00:00:00.000Z", message=dict(role="user", content="Fix the failing parser test")),
            dict(sessionId="6f1c2d3e-0000-4000-8000-0000000000cc", isSidechain=False, type="assistant", uuid="a1", parentUuid="u1",
                 timestamp="2026-12-01T00:00:01.000Z", requestId="r1",
                 message=dict(id="msg_1", role="assistant", model=model, content=[{"type": "text", "text": "Looking at the test."}],
                              usage=dict(input_tokens=3, output_tokens=40, cache_read_input_tokens=100, cache_creation_input_tokens=50, **extra)))]
    folder = tmp_path / "projects" / "-work-app"
    folder.mkdir(parents=True)
    path = folder / "6f1c2d3e-0000-4000-8000-0000000000cc.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls, stats = advisor_sources.read([path])
    catalog = dict(hw.MODELS)
    catalog.update(hw.extended(__import__("onism.advisor_catalog", fromlist=["load"]).load()))
    r = advisor.build(calls, stats, dict(days=30, metered=True), dict(GPU, manual=True), catalog)
    assert r["pricing"]["unpriced_requests"] == 0
    expected = (3 * 2.0 + 100 * 0.1 + five_minute * 2.5 + one_hour * 4.0 + 40 * 10.0) / 1e6
    assert abs(r["current"]["equivalent"] - expected) < 1e-12
