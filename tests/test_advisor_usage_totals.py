"""Usage totals: a counts-only CSV with one lifetime total per session (no requests, no text, no per-day breakdown)."""
import json

import pytest

from onism import advisor, advisor_hardware as hw, advisor_metadata, advisor_report, advisor_sources, cli
from tests.test_advisor import GPU

HEADER = "session,created_at,updated_at,configured_model,cost_usd,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens"


def table(rows, header=HEADER):
    """rows: (session, created, updated, cost, in, out, cache read, cache write); the model label is invented."""
    lines = [header]
    for s, c, u, cost, i, o, cr, cw in rows:
        lines.append(f"{s},{c},{u},model-omega,{cost},{i},{o},{cr},{cw}")
    return "\n".join(lines) + "\n"


# Invented: a 61-day window, one dominant session (cost 700 of 1,000).
ROWS = [
    ("a1", "2026-01-01T00:00:00Z", "2026-01-03T00:00:00Z", 700.0, 1000, 5000, 900000, 40000),
    ("a2", "2026-01-10T00:00:00Z", "2026-01-11T00:00:00Z", 200.0, 500, 2000, 300000, 10000),
    ("a3", "2026-02-20T00:00:00Z", "2026-03-02T00:00:00Z", 100.0, 100, 1000, 100000, 5000),
]


def build(tmp_path, text, profile=None, name="totals.csv"):
    path = tmp_path / name
    path.write_text(text)
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile or {}, dict(GPU, manual=True), hw.MODELS), stats


def test_sums_window_and_the_average_per_30_days(tmp_path):
    r, stats = build(tmp_path, table(ROWS))
    t = r["metadata"]["usage_totals"]
    assert t["sessions"] == 3 and t["total_usd"] == pytest.approx(1000.0)
    assert t["input_tokens"] == 1600 and t["output_tokens"] == 8000 and t["cache_read_tokens"] == 1300000 and t["cache_write_tokens"] == 55000
    assert t["window_days"] == pytest.approx(60.0)  # 2026-01-01 to 2026-03-02, first created to last updated
    assert t["per_30_days"] == pytest.approx(500.0)
    assert t["label"] == "AS RECORDED BY THE SOURCE" and "own_or_frontier" not in r
    assert r["stats"]["coverage"]["metadata_only"] == {"usage-totals": 3}


def test_concentration_names_the_largest_session_and_the_figure_without_it(tmp_path):
    t = build(tmp_path, table(ROWS))[0]["metadata"]["usage_totals"]
    assert t["largest_share"] == pytest.approx(0.7)
    assert t["without_largest_per_30_days"] == pytest.approx(150.0)  # (200 + 100) over the same 60 days, per 30
    text = " ".join(advisor_report.summary(build(tmp_path, table(ROWS))[0]).split())
    assert "70%" in text and "largest session" in text


def test_a_window_under_28_days_gives_no_monthly_figure_and_no_plan_comparison(tmp_path):
    short = [(s, c.replace("2026-02", "2026-01").replace("2026-01-10", "2026-01-05"), u.replace("2026-03-02", "2026-01-12"), *rest)
             for s, c, u, *rest in ROWS]
    r, _ = build(tmp_path, table(short), dict(monthly=[100.0]))
    t = r["metadata"]["usage_totals"]
    assert t["window_days"] < 28 and t["per_30_days"] is None and r["plan_comparison"] is None
    text = " ".join(advisor_report.summary(r).split())
    assert "under 28 days" in text and "not shown" in text
    assert advisor_report.for_json(r)["plan_comparison"] is None


def test_a_flat_plan_is_compared_with_the_average_and_says_it_is_an_average(tmp_path):
    above = build(tmp_path, table(ROWS), dict(monthly=[100.0]))[0]["plan_comparison"]
    assert above["relation"] == "above" and above["label"] == "HEURISTIC"
    assert "average" in above["sentence"] and "as recorded by the source" in above["sentence"].lower() and "not a monthly series" in above["sentence"]
    assert "above your plan" in above["sentence"]
    assert build(tmp_path, table(ROWS), dict(monthly=[2000.0]))[0]["plan_comparison"]["relation"] == "below"
    assert build(tmp_path, table(ROWS), dict(monthly=[520.0]))[0]["plan_comparison"]["relation"] == "about equal"
    assert "your plan" not in build(tmp_path, table(ROWS))[0]["metadata"]["usage_totals"].get("sentence", "")
    assert build(tmp_path, table(ROWS))[0].get("plan_comparison") is None  # no plan stated
    assert build(tmp_path, table(ROWS), dict(monthly=[100.0], metered=True))[0].get("plan_comparison") is None


def test_model_labels_are_never_used_to_recompute_a_list_price(tmp_path):
    r, _ = build(tmp_path, table(ROWS), dict(monthly=[100.0]))
    assert r["metadata"]["api_equivalent"] == {}
    text = " ".join(advisor_report.summary(r).split())
    assert "stored labels" in text and "no list price is recomputed" in text


def test_the_report_says_why_totals_cannot_support_a_routing_change(tmp_path):
    r, _ = build(tmp_path, table(ROWS), dict(monthly=[100.0]))
    assert "lifetime total per session" in r["answer"] and "no routing or model change" in r["answer"]


def test_bad_rows_are_counted_and_never_summed(tmp_path):
    text = table(ROWS) + "\n".join([
        "b1,2026-01-05T00:00:00Z,2026-01-04T00:00:00Z,model-omega,5,1,1,1,1",     # updated before created
        "b2,not a date,2026-01-04T00:00:00Z,model-omega,5,1,1,1,1",
        "b3,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z,model-omega,-5,1,1,1,1",     # negative cost
        "b4,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z,model-omega,abc,1,1,1,1",     # not a number
        "=cmd|x,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z,model-omega,5,1,1,1,1",   # formula-like cell
        "b6,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z,model-omega,1e30,1,1,1,1",    # absurd amount
    ]) + "\n"
    r, stats = build(tmp_path, text)
    t = r["metadata"]["usage_totals"]
    assert t["sessions"] == 3 and t["total_usd"] == pytest.approx(1000.0) and t["rejected_rows"] == 6
    assert stats["malformed"] >= 6


def test_a_table_without_the_required_columns_is_not_read_as_usage_totals(tmp_path):
    counts = {}
    assert advisor_metadata.usage_totals_from_csv(b"session,created_at,cost_usd\nx,2026-01-01T00:00:00Z,1\n", counts, 100) is None
    assert advisor_metadata.usage_totals_from_csv(b"a,b\n1,2\n", counts, 100) is None


def test_the_table_is_read_with_a_row_limit(tmp_path):
    counts = {}
    big = table([("s%d" % i, "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", 1.0, 1, 1, 1, 1) for i in range(50)]).encode()
    out = advisor_metadata.usage_totals_from_csv(big, counts, 10)
    assert len(out) == 10 and counts["oversized_documents"] == 1


def test_no_session_label_reaches_any_report_format(tmp_path):
    secret = "session-label-that-must-not-appear"
    rows = [(secret,) + ROWS[0][1:]] + ROWS[1:]
    r, _ = build(tmp_path, table(rows))
    for page in (json.dumps(r), advisor_report.summary(r), advisor_report.markdown(r), advisor_report.markdown(r)):
        assert secret not in page


def test_list_sources_names_the_usage_totals_input(capsys):
    assert cli.main(["analyze", "--list-sources", "--source", "codex"]) == 0
    assert "usage totals" in capsys.readouterr().out.lower()


def test_a_wording_mutation_is_caught(tmp_path, monkeypatch):
    """Mutation check: if above and below were swapped, the sentence would contradict the numbers."""
    for plan, word in ((100.0, "above your plan"), (2000.0, "below your plan")):
        c = build(tmp_path, table(ROWS), dict(monthly=[plan]))[0]["plan_comparison"]
        assert word in c["sentence"] and (c["average_per_30_days"] > c["flat_monthly"]) == (word == "above your plan")


def test_the_invented_example_table_is_read_and_compared_with_a_plan():
    import pathlib
    folder = pathlib.Path(__file__).resolve().parents[1] / "examples" / "advisor" / "usage-totals"
    calls, stats = advisor_sources.read([folder])
    r = advisor.build(calls, stats, dict(monthly=[100.0]), dict(GPU, manual=True), hw.MODELS)
    t = r["metadata"]["usage_totals"]
    assert t["sessions"] == 6 and t["total_usd"] == pytest.approx(604.7) and t["window_days"] > 28
    assert r["plan_comparison"]["relation"] in ("above", "below", "about equal") and "own_or_frontier" not in r
