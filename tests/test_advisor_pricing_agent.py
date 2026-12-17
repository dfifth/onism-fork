"""Agent logs with a model and per-turn usage are priced at list rates once per message, and unpriced models are named."""
import json

import pytest

from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources, sensitive
from tests.test_advisor import GPU


def session(tmp_path, model="model-omega"):
    sid = "6f1c2d3e-0000-4000-8000-0000000000aa"
    usage = {"input_tokens": 3, "output_tokens": 40, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 50}
    rows = [dict(sessionId=sid, isSidechain=False, type="user", uuid="u1", parentUuid=None, timestamp="2026-12-01T00:00:00.000Z",
                 message=dict(role="user", content="Fix the failing parser test"))]
    # One API message streamed as three events (thinking, text, tool use) that repeat the same usage block.
    for i, block in enumerate(({"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "Looking at the test."},
                               {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a.py"}})):
        rows.append(dict(sessionId=sid, isSidechain=False, type="assistant", uuid=f"a{i}", parentUuid="u1",
                         timestamp="2026-12-01T00:00:01.000Z", requestId="req_1",
                         message=dict(id="msg_1", role="assistant", model=model, content=[block], usage=usage)))
    folder = tmp_path / "projects" / "-work-app"
    folder.mkdir(parents=True)
    path = folder / f"{sid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def build(path, profile):
    calls, stats = advisor_sources.read([path])
    return calls, advisor.build(calls, stats, dict(metered=True, **profile), dict(GPU, manual=True), hw.MODELS)


def test_usage_is_counted_once_per_message_and_priced_with_cache_tiers(tmp_path):
    path = session(tmp_path)
    rates = {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}
    calls, r = build(path, dict(rates={"model-omega": rates}))
    assert len(calls) == 1 and calls[0].output_tokens == 40
    expected = (3 * rates["input"] + 100 * rates["cached"] + 50 * rates["write"] + 40 * rates["output"]) / 1e6
    assert r["current"]["equivalent"] == pytest.approx(expected)
    assert r["pricing"]["priced_requests"] == 1 and r["pricing"]["unpriced_requests"] == 0
    assert "API-EQUIVALENT" in r["pricing"]["label"] and "never actual spend" in r["pricing"]["label"]


def test_model_not_in_catalog_is_listed_and_never_free(tmp_path):
    calls, r = build(session(tmp_path), {})
    assert r["current"]["equivalent"] is None
    pr = r["pricing"]
    assert pr["unpriced_requests"] == 1 and pr["unpriced"][0]["model"] == "model-omega"
    assert pr["unpriced"][0]["reason"] == "model not in catalog: unpriced"
    assert (pr["unpriced"][0]["cached_tokens"], pr["unpriced"][0]["cache_write_tokens"]) == (100, 50)
    assert "rates" in pr["override"]
    for text in (advisor_report.summary(r), advisor_report.markdown(r), advisor_report.markdown(r)):
        flat = " ".join(text.split())
        assert "model-omega" in flat and "model not in catalog: unpriced" in flat


def two_message_session(tmp_path, secret=True, second="2026-12-01"):
    """Two assistant messages with usage; the second one's answer carries a credential-like string, so it is left out."""
    sid = "6f1c2d3e-0000-4000-8000-0000000000dd"
    fake_key = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    rows = [dict(sessionId=sid, isSidechain=False, type="user", uuid="u1", parentUuid=None, timestamp="2026-12-01T00:00:00.000Z",
                 message=dict(role="user", content="Fix the failing parser test"))]
    for i, text in enumerate(("Looking at the test.", f"Use the key {fake_key} to log in." if secret else "Run it again.")):
        rows.append(dict(sessionId=sid, isSidechain=False, type="assistant", uuid=f"a{i}", parentUuid="u1" if i == 0 else "u2",
                         timestamp=("2026-12-01" if i == 0 else second) + f"T00:0{i}:01.000Z", requestId=f"r{i}",
                         message=dict(id=f"msg_{i}", role="assistant", model="model-omega", content=[{"type": "text", "text": text}],
                                      usage=dict(input_tokens=3, output_tokens=40, cache_read_input_tokens=100, cache_creation_input_tokens=50,
                                                 cache_creation=dict(ephemeral_1h_input_tokens=30, ephemeral_5m_input_tokens=20)))))
        if i == 0:
            rows.append(dict(sessionId=sid, isSidechain=False, type="user", uuid="u2", parentUuid="a0", timestamp="2026-12-01T00:00:02.000Z",
                             message=dict(role="user", content="Go on")))
    folder = tmp_path / "projects" / "-work-app"
    folder.mkdir(parents=True)
    path = folder / f"{sid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, fake_key


def test_requests_left_out_as_credential_like_are_still_priced_from_their_token_counts(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    path, fake_key = two_message_session(tmp_path)
    rates = {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}
    calls, r = build(path, dict(rates={"model-omega": rates}))
    assert len(calls) == 1 and r["stats"]["credentials"] == 1
    each = (3 * 3.0 + 100 * 0.3 + 50 * 3.75 + 40 * 15.0) / 1e6
    left_out = r["pricing"]["excluded_credential_like"]
    assert left_out["requests"] == 1 and abs(left_out["api_equivalent_usd"] - each) < 1e-9
    assert abs(r["current"]["equivalent"] - each) < 1e-9  # the analyzed request alone; the left-out one is reported apart
    for text in (json.dumps(r), advisor_report.summary(r), advisor_report.markdown(r), advisor_report.markdown(r)):
        assert fake_key not in text
    assert "left out as credential-like" in " ".join(advisor_report.summary(r).split())


def test_a_short_history_is_labelled_with_its_span_in_every_format(tmp_path):
    path, _ = two_message_session(tmp_path, secret=False)  # two requests a minute apart: under one hour
    rates = {"model-omega": {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}}
    calls, r = build(path, dict(rates=rates))
    assert r["pricing"]["observed_span"] == "under 1 hour"
    text = advisor_report.summary(r)
    assert "USD FOR THE UNDER 1 HOUR OBSERVED, NOT SCALED TO A MONTH" in text and "USD PER MONTH" not in text
    md = " ".join(advisor_report.markdown(r).split())
    assert "amounts are USD for the under 1 hour observed, not for a month" in md
    assert "treated as one month" not in md and "Amounts in USD per month" not in md
    page = advisor_report.markdown(r)
    flat = " ".join(page.split())
    assert "for the under 1 hour observed" in flat and "Per month" not in flat and "per month</strong>" not in flat


def test_the_span_is_stated_in_hours_under_two_days_and_in_days_after():
    from onism.advisor_economics import span_label
    assert span_label(30) == "under 1 hour" and span_label(15 * 3600 + 700) == "about 15 hours"
    assert span_label(3600) == "about 1 hour" and span_label(47 * 3600) == "about 47 hours"
    assert span_label(5 * 86400) == "about 5 days" and span_label(None) is None


def test_a_long_history_keeps_the_monthly_label(tmp_path):
    path, _ = two_message_session(tmp_path, secret=False, second="2026-02-01")
    calls, r = build(path, dict(rates={"model-omega": {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}}))
    assert len(calls) == 2 and r["pricing"]["observed_days"] >= 28
    assert "USD PER MONTH" in advisor_report.summary(r)


def test_analyzed_plus_left_out_tokens_equal_the_log_totals_by_category(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    path, _ = two_message_session(tmp_path)
    calls, stats = advisor_sources.read([path])
    fresh = sum(c.input_tokens - c.cached_tokens - c.cache_write_tokens for c in calls)
    left = stats["excluded_usage"][0]
    assert (fresh + left["input"], sum(c.cached_tokens for c in calls) + left["cached"],
            sum(c.cache_write_tokens for c in calls) + left["write"], sum(c.cache_write_1h_tokens for c in calls) + left["write_1h"],
            sum(c.output_tokens for c in calls) + left["output"]) == (6, 200, 100, 60, 80)


def test_a_rate_override_can_set_the_one_hour_write_price(tmp_path):
    path, _ = two_message_session(tmp_path, secret=False)
    with_rate = {"input": 3.0, "cached": 0.3, "write": 3.75, "write_1h": 6.0, "output": 15.0}
    calls, r = build(path, dict(rates={"model-omega": with_rate}))
    each = (3 * 3.0 + 100 * 0.3 + 20 * 3.75 + 30 * 6.0 + 40 * 15.0) / 1e6
    assert abs(r["current"]["equivalent"] - 2 * each) < 1e-9
    assert "one-hour lifetime" not in r["pricing"]["basis"] and "one_hour_writes_at_five_minute_rate" not in r["pricing"]


def test_one_hour_writes_without_an_override_rate_are_flagged_as_priced_at_the_five_minute_rate(tmp_path):
    path, _ = two_message_session(tmp_path, secret=False)
    calls, r = build(path, dict(rates={"model-omega": {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}}))
    each = (3 * 3.0 + 100 * 0.3 + 50 * 3.75 + 40 * 15.0) / 1e6
    assert abs(r["current"]["equivalent"] - 2 * each) < 1e-9
    pr = r["pricing"]
    assert pr["one_hour_writes_at_five_minute_rate"] == dict(requests=2, tokens=60)
    assert "60 tokens" in pr["basis"] and "5-minute write rate" in pr["basis"] and "underestimate" in pr["basis"]
    assert "5-minute write rate" in " ".join(advisor_report.summary(r).split())


def test_the_one_hour_override_rate_is_validated(tmp_path):
    import pytest
    from onism.errors import ConfigError
    path, _ = two_message_session(tmp_path, secret=False)
    for bad in (-1, "6", True):
        with pytest.raises(ConfigError):
            build(path, dict(rates={"model-omega": {"input": 3.0, "output": 15.0, "write_1h": bad}}))


