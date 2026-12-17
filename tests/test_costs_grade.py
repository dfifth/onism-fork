import pytest

from onism import costs, grade
from onism.errors import ConfigError


def test_api_cost_by_hand():
    # 1,000 calls x (500 in x $3/M + 100 out x $15/M) = 1,000 x (0.0015 + 0.0015) = $3
    assert costs.api_monthly_cost(1000, 500, 100, 3.0, 15.0) == pytest.approx(3.0)
    assert costs.api_monthly_cost(0, 500, 100, 3.0, 15.0) == 0.0


def test_selfhost_on_demand_by_hand():
    # 3.6e6 tokens at 1,000 tok/s and 50% utilisation = 7,200 s = 2 GPU-hours; 2 h x $2 = $4; ops 3 h x $10 = $30
    got = costs.selfhost_monthly_cost(3.6e6, 2.0, 1000, 0.5, "on_demand", 1, 730, 3, 10)
    assert got == pytest.approx(34.0)


def test_selfhost_always_on_floor_and_ceiling():
    low = costs.selfhost_monthly_cost(3.6e6, 2.0, 1000, 0.5, "always_on", 1, 730, 0, 0)
    assert low == pytest.approx(730 * 2.0)                      # the always-on floor wins
    high = costs.selfhost_monthly_cost(3.6e6 * 1000, 2.0, 1000, 0.5, "always_on", 1, 730, 0, 0)
    assert high == pytest.approx(2000 * 2.0)                    # 3.6e9 tokens = 2,000 GPU-hours at $2: above the floor


@pytest.mark.parametrize(
    "args",
    [(-1, 1, 1, 1, 1), (1, 1, 1, True, 1), (1, "x", 1, 1, 1)],
)
def test_api_cost_rejects_bad_numbers(args):
    with pytest.raises(ConfigError):
        costs.api_monthly_cost(*args)


def test_selfhost_rejects_bad_settings():
    with pytest.raises(ConfigError):
        costs.selfhost_monthly_cost(1e6, 2.0, 1000, 1.5, "on_demand", 1, 730, 0, 0)
    with pytest.raises(ConfigError):
        costs.selfhost_monthly_cost(1e6, 2.0, 1000, 0.5, "sometimes", 1, 730, 0, 0)
    with pytest.raises(ConfigError):
        costs.selfhost_monthly_cost(1e6, 2.0, 1000, 0.5, "always_on", 0, 730, 0, 0)
    with pytest.raises(ConfigError):
        costs.selfhost_monthly_cost(1e6, 0, 1000, 0.5, "on_demand", 1, 730, 0, 0)


def test_finetune_cost_and_payback():
    assert costs.finetune_oneoff_cost(6, 2.0, 24, 60.0) == pytest.approx(12 + 1440)
    assert costs.payback_months(1200.0, 100.0) == pytest.approx(12.0)
    assert costs.payback_months(1200.0, 0.0) is None
    assert costs.payback_months(1200.0, -5.0) is None
    assert costs.payback_months(1200.0, float("nan")) is None


def test_money_formatting():
    assert costs.fmt_usd(0.14) == "$0.14" and costs.fmt_usd(99.994) == "$99.99" and costs.fmt_usd(1234.5) == "$1,234"


def test_exact_grader_ignores_case_and_whitespace_only():
    assert grade.grade("exact", " Billing\n", "billing")
    assert grade.grade("exact", "a  b", "A b")
    assert not grade.grade("exact", "billing.", "billing")


def test_json_equal_grader_compares_values_not_text():
    assert grade.grade("json_equal", '{"b": 2, "a": 1}', '{"a":1,"b":2}')
    assert not grade.grade("json_equal", '{"a": 1}', '{"a": 2}')
    assert not grade.grade("json_equal", "not json", '{"a": 1}')
    assert not grade.grade("json_equal", '{"a": 1.0}', '{"a": 1, "b": 2}')


def test_unknown_grader_stops_the_run():
    with pytest.raises(ConfigError):
        grade.grade("vibes", "a", "a")
