"""Price the requests that would move. All histories and success counts here are invented."""
import json
from pathlib import Path
import runpy

import pytest

from onism import cli

PERSONAS = runpy.run_path(str(Path(__file__).parents[1] / "examples/advisor/personas/make_personas.py"))


def run(tmp_path, capsys, upkeep=10, *, n=150, hard=20, short=False, **billing):
    # 150 invoices cost $6.525 per 30 days. Just 20 debugging calls cost $9.90.
    rows = PERSONAS["invoices"](n, "gpt-5.4") + PERSONAS["hard"](hard, "gpt-5.4", 5000)
    profile = dict(PERSONAS["GPU"], days=3, local_monthly=upkeep, minimum_success=.9,
                   rates={"gpt-5.4": {"input": 2.5, "output": 15}},
                   outcomes=[dict(task="extraction", model="qwen3:8b", route="local", successes=196, total=200)],
                   **billing)
    if short:
        profile.pop("days")
        for row in rows:
            row["timestamp"] = "2026-03-01T10:00:00Z"
    data, config, out = tmp_path / "history.json", tmp_path / "profile.json", tmp_path / "report"
    data.write_text(json.dumps(rows))
    config.write_text(json.dumps(profile))
    assert cli.main(["analyze", str(data), "--profile", str(config), "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    return report["own_or_frontier"]["workflows"][0], " ".join(capsys.readouterr().out.split()), report


@pytest.mark.parametrize("upkeep,expected", [(3, "split"), (6.525, "frontier"), (10, "frontier"), (50, "frontier")])
def test_split_uses_covered_prices_instead_of_count_share(tmp_path, capsys, upkeep, expected):
    w, text, report = run(tmp_path, capsys, upkeep, metered=True)
    assert w["verdict"] == expected
    assert w["covered_share"] == pytest.approx(150/170, abs=.0001)
    assert report["current"]["total"] == pytest.approx(16.425)
    assert w["billing"]["covered_api"] == pytest.approx(6.525)
    assert w["billing"]["monthly_change"] == pytest.approx(upkeep - 6.525)
    assert "qwen3:8b" in text and "150" in text and "170" in text


@pytest.mark.parametrize("plan", [dict(monthly=[0]), dict(annual=[0]), dict(monthly=[20]), dict(annual=[240])])
def test_retaining_a_plan_avoids_no_charges(tmp_path, capsys, plan):
    w, text, report = run(tmp_path, capsys, 1, **plan)
    assert w["verdict"] == "frontier"
    assert w["billing"]["avoidable"] == 0 and w["billing"]["monthly_change"] == 1
    assert "fixed" in text and "replace the" not in report["answer"]
    if report["current"]["total"] == 0:
        assert "you pay for" not in text


def test_free_is_not_unknown_even_at_full_coverage(tmp_path, capsys):
    w, text, _ = run(tmp_path, capsys, 1, n=250, hard=0, monthly=[0])
    assert w["verdict"] == "frontier"
    assert w["training"][0]["verdict"] == "not worth it"
    assert "earn" not in text


def test_unknown_billing_labels_the_estimate(tmp_path, capsys):
    w, text, _ = run(tmp_path, capsys, 3)
    assert w["billing"]["basis"] == "list estimate"
    assert w["billing"]["monthly_change"] is None
    assert "--metered" in text


def test_an_extra_fixed_fee_does_not_change_the_metered_saving(tmp_path, capsys):
    w, _, report = run(tmp_path, capsys, 3, metered=True, monthly=[20])
    assert report["current"]["total"] == pytest.approx(36.425)
    assert w["billing"]["monthly_change"] == pytest.approx(-3.525)


def test_a_repeated_task_cannot_claim_the_cost_of_other_work(tmp_path, capsys):
    w, _, _ = run(tmp_path, capsys, 12, n=250, metered=True)
    entry = w["training"][0]
    assert entry["verdict"] == "not worth it"
    assert entry["value_per_30_days"] == pytest.approx(249 * .00435 * 10)


def test_full_coverage_prices_cancellation_only_conditionally(tmp_path, capsys):
    workflow, text, _ = run(tmp_path, capsys, 3, n=150, hard=0, monthly=[20])
    assert workflow["billing"]["basis"] == "cancel plan"
    assert workflow["billing"]["monthly_change"] == -17
    assert "only if you cancel" in text


def test_pricing_only_the_covered_subset_does_not_hide_unpriced_calls():
    from onism.portfolio import RoutingCosts
    from tests.test_advisor_decide import call
    from dataclasses import replace
    prices = RoutingCosts([call(1), replace(call(2), model="unlisted")],
                          {"m": dict(input=2., output=10.)}, {"metered": True, "days": 30}, 30)
    assert prices.compare([0], 1)["covered_api"] == pytest.approx(.101)
    assert prices.compare([0, 1], 1)["monthly_change"] is None
    assert prices.compare([1], 1)["avoidable"] is None


def test_allocation_uses_original_cache_and_tier_rates():
    from onism.portfolio import RoutingCosts
    from tests.test_advisor_decide import call
    from dataclasses import replace
    calls = [replace(call(1, inp=1000, out=0), cached_tokens=700, cache_write_tokens=100),
             call(2, inp=300_000, out=100)]
    catalog = {"m": dict(input=2., cached=.25, output=10., write=3., tier_start=200_000,
                         over_tier=dict(input=4., output=15.))}
    prices = RoutingCosts(calls, catalog, {"metered": True, "days": 15}, 15)
    assert prices.compare([0], 2)["avoidable"] == pytest.approx(2 * (200 * 2 + 700 * .25 + 100 * 3) / 1e6)
    assert prices.compare([1], 2)["avoidable"] == pytest.approx(2 * (300_000 * 4 + 100 * 15) / 1e6)


def test_unknown_prices_are_visible_and_largest_workflow_leads(tmp_path, capsys):
    data = tmp_path / "input.json"
    rows = PERSONAS["invoices"](30, "gpt-5.4") + PERSONAS["hard"](4, "example-model-unpriced", 100)
    data.write_text(json.dumps(rows))
    out = tmp_path / "report"
    assert cli.main(["analyze", str(data), "--metered", "--out", str(out)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Prices cover 30 of 34 requests" in text
    report = json.loads((out / "report.json").read_text())
    assert report["current"]["total"] is None
    assert report["own_or_frontier"]["workflows"][0]["share_of_cost"] is None


def test_a_free_agent_plan_never_pays_for_a_helper():
    from tests.test_advisor_decide import CAT, GPU, SNAPSHOT, D, off_table, rows_for, tool_session
    calls = tool_session()
    w = D.decide(calls, ["s"] * len(calls), rows_for(calls), SNAPSHOT, off_table(),
                 {"monthly": [0]}, 30, {"agent: build and run": dict(cost=300.)},
                 catalog=CAT, hw=GPU)["workflows"][0]
    assert w["offload"] is None and w["verdict"] == "frontier"


def test_rounding_is_for_display_only(tmp_path, capsys):
    w, text, _ = run(tmp_path, capsys, 10, metered=True)
    assert "$6.53" in text and "$3.48 more" in text
    assert w["billing"]["covered_api"] == pytest.approx(6.525)


def test_one_day_does_not_authorize_a_monthly_savings_claim(tmp_path, capsys):
    w, text, _ = run(tmp_path, capsys, .01, short=True, metered=True)
    assert w["billing"]["monthly_change"] is None
    assert "Monthly savings are unknown" in text
    assert w["verdict"] == "frontier"
