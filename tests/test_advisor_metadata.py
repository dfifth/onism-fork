"""Metadata-only spending evidence: separate kinds, no invented calls, honest overlap."""
import json
import subprocess
import sys

import pytest

from onism import advisor, advisor_hardware as hw, advisor_sources
from onism.advisor_metadata import dedupe, from_csv, split, summarize
from collections import Counter

HW = {"manual": True}


def analyze(paths, profile=None):
    calls, stats = advisor_sources.read(paths)
    return advisor.build(calls, stats, profile or {}, HW, hw.MODELS), stats


def write(tmp, name, data):
    path = tmp / name
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


LANGFUSE = [
    {"id": "a", "type": "GENERATION", "name": "route", "model": "gpt-4o-mini", "totalCost": 0.003,
     "usageDetails": {"input": 1200, "output": 100}, "startTime": "2026-01-02T12:00:00Z"},
    {"id": "b", "type": "GENERATION", "name": "route", "model": "gpt-4o-mini", "totalCost": 0.002,
     "usageDetails": {"input": 600, "output": 50}, "startTime": "2026-02-20T12:00:00Z"},
    {"id": "c", "type": "GENERATION", "name": "extract", "model": "gpt-4o"},
    {"id": "d", "type": "SPAN", "name": "parent"},
]




def test_request_level_langfuse_without_content(tmp_path):
    report, _ = analyze([write(tmp_path, "lf.json", LANGFUSE)])
    k = report["metadata"]["kinds"]["request_metadata"]
    assert k["requests"] == 3 and k["usd_records"] == 2 and report["metadata"]["incomplete"]
    assert k["observed_usd"] == pytest.approx(0.005)
    eq = report["metadata"]["api_equivalent"]["request_metadata"]
    assert eq["records_priced"] == 2 and eq["usd"] > 0  # list-price estimate, kept apart from observed
    assert report["stats"]["requests"] == 0


def test_short_history_not_scaled_but_long_history_gets_range(tmp_path):
    short = [dict(r, startTime="2026-01-02T00:00:00Z") for r in LANGFUSE[:2]]
    r1, _ = analyze([write(tmp_path, "s.json", short)])
    assert r1["metadata"]["monthly_equivalent"] is None
    r2, _ = analyze([write(tmp_path, "l.json", LANGFUSE)])
    assert r2["metadata"]["monthly_equivalent"] is not None  # 49 days of dates


def test_litellm_otel_provider_buckets_and_csv(tmp_path):
    lite = [{"request_id": "r1", "model": "gpt-4o", "spend": 0.5, "prompt_tokens": 10, "completion_tokens": 5,
             "startTime": "2026-03-01T00:00:00Z", "call_type": "completion"}]
    otel = {"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "t", "spanId": "s", "name": "chat",
            "startTimeUnixNano": 1772323200000000000,
            "attributes": [{"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                           {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 100}},
                           {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 20}}]}]}]}]}
    usage = {"data": [{"object": "bucket", "start_time": 1772323200, "end_time": 1772409600, "results": [
        {"object": "organization.usage.completions.result", "input_tokens": 5000, "output_tokens": 800,
         "input_cached_tokens": 1000, "num_model_requests": 12, "model": "gpt-4o-mini"}]}]}
    costs = {"data": [{"object": "bucket", "start_time": 1772323200, "end_time": 1772409600, "results": [
        {"object": "organization.costs.result", "amount": {"value": 1.25, "currency": "usd"},
         "line_item": "gpt-4o-mini, input"}]}]}
    csv_text = "date,model,input_tokens,output_tokens,cost\n2026-03-01,gpt-4o,1000,200,0.75\n"
    paths = [write(tmp_path, "lite.json", lite), write(tmp_path, "otel.json", otel), write(tmp_path, "use.json", usage),
             write(tmp_path, "cost.json", costs), write(tmp_path, "bill.csv", csv_text),
             write(tmp_path, "other.csv", "a,b\n1,2\n")]
    report, stats = analyze(paths)
    kinds = report["metadata"]["kinds"]
    assert set(kinds) == {"request_metadata", "aggregate_usage", "billing_record"}
    assert kinds["aggregate_usage"]["requests"] == 12 and kinds["aggregate_usage"]["observed_usd"] is None
    assert kinds["billing_record"]["observed_usd"] == pytest.approx(2.0)
    assert stats["unrecognized_tables"] == 1 and stats["excluded"] == 0
    assert report["metadata"]["ambiguities"]  # money appears in two kinds: range, not a silent sum
    rng = report["metadata"]["observed_usd_range"]
    assert rng["low"] < rng["high"]


def test_duplicates_and_conversation_overlap(tmp_path):
    conv = {"id": "a", "type": "GENERATION", "name": "route", "model": "gpt-4o-mini", "totalCost": 0.003,
            "input": [{"role": "user", "content": "Cancel my plan"}], "output": "billing",
            "usageDetails": {"input": 12, "output": 1}, "startTime": "2026-01-02T12:00:00Z"}
    paths = [write(tmp_path, "conv.json", [conv]), write(tmp_path, "meta.json", LANGFUSE),
             write(tmp_path, "copy.json", LANGFUSE)]
    report, stats = analyze(paths)
    assert report["stats"]["requests"] == 1
    dedup = report["metadata"]["dedup"]
    assert dedup["matched_to_conversations"] == 2 and dedup["duplicates"] == 2
    assert report["metadata"]["kinds"]["request_metadata"]["requests"] == 2
    assert any("Conversation history and metadata" in a for a in report["metadata"]["ambiguities"])
    assert not report["answer"].startswith("Recorded spending")


def test_identical_assessment_reports_are_deduplicated_but_different_sources_are_ambiguous():
    group = dict(workflow="w", model="m", calls=2, priced=2, observed_usd=1.0)
    report = dict(source="langfuse", window="x", groups=[group], skipped=0)
    meta, rest = split([report, report], Counter())
    kept, stats = dedupe(meta)
    assert len(kept) == 1 and stats["duplicates"] == 1 and not rest
    request = dict(id="1", model="m", totalCost=1.0, usageDetails=dict(input=1, output=1), name="w")
    meta2, _ = split([report, request], Counter())
    summary = summarize(dedupe(meta2)[0], set(), hw.MODELS)
    assert any("cannot be ruled out" in a for a in summary["ambiguities"])
    assert summary["observed_usd_range"] == dict(low=1.0, high=2.0)


def test_hostile_values_are_rejected_not_trusted():
    rows = [dict(id="x", model="m", totalCost=float("inf"), usageDetails=dict(input=-1, output=True)),
            dict(id="y", model="m", totalCost="1e999"), dict(results=[{"amount": {"value": "NaN"}}], start_time=1)]
    meta, rest = split(rows, Counter())
    assert not meta
    assert from_csv(b"model,cost\nm,-5\nm,abc\n", Counter(), 10) == []


def test_profile_subscription_does_not_hide_observed_metadata(tmp_path):
    report, _ = analyze([write(tmp_path, "lf.json", LANGFUSE)], {"monthly": [20.0]})
    assert report["metadata"]["kinds"]["request_metadata"]["observed_usd"] == pytest.approx(0.005)


def test_default_analysis_makes_no_network_connection(tmp_path, monkeypatch):
    """Metadata, catalog fit, specialization and onboarding all run with every socket call forbidden."""
    import socket
    def forbidden(*a, **k):
        pytest.fail("unexpected network access")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    path = tmp_path / "lf.json"
    path.write_text(json.dumps(LANGFUSE))
    out = tmp_path / "out"
    from onism import cli
    assert cli.main(["analyze", str(path), "--out", str(out)]) == 0
    assert not (out / "report.html").exists()
