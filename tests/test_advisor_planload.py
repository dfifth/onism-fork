"""How hard the use presses on a flat plan's windows, and how far a change stretches it (invented requests)."""
from onism import advisor_planload as P
from onism.logs import Call

SPEC = {"m": dict(input=3., cached=.3, write=3.75, output=15.)}


def call(i, at, tokens=10_000):
    return Call(call_id=str(i), model="m", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=tokens,
                output_tokens=100, timestamp=at, workflow="w", accepted=None)


def test_the_busiest_window_and_the_usual_one_come_from_the_timestamps():
    day = 86400
    calls = [call(i, i * 60) for i in range(30)]                       # one busy half hour on day 0
    calls += [call(100 + i, 3 * day + i * 3600) for i in range(5)]      # a quiet day later: one request an hour
    load = P.plan_load(calls, SPEC, (0.2, 0.25))
    five = next(w for w in load["windows"] if w["window"] == "5-hour")
    one = 10_000 * 3 / 1e6 + 100 * 15 / 1e6
    assert abs(five["busiest"] - 30 * one) < .01 and five["windows_used"] == 2 and abs(five["usual"] - 35 * one / 2) < .01
    assert load["change"]["stretch"] == [1.25, 1.33]


def test_no_timestamps_or_prices_give_no_answer():
    assert P.plan_load([call(i, None) for i in range(30)], SPEC) is None
    assert P.plan_load([call(i, i) for i in range(30)], {}) is None


# --- your busiest windows against public measurements of each plan -----------------------------------------------------

import json  # noqa: E402
import re  # noqa: E402

from onism import advisor_report  # noqa: E402

KEY = P.provider_key("acme/model")
TABLE = {"kind": "plan_limits", "retrieved": "2026-12-16", "meter": [],
         "sources": {"s1": dict(name="one", url="https://example.org/{v}-limits", method="m", read="2026-12-14"),
                     "s2": dict(name="two", url="https://example.org/two", method="m", read="2026-12-14")},
         "providers": {KEY: [
             dict(plan="Small", monthly=20, five_hour_limit=True, weekly=[dict(source="s1", value=200)], five_hour=[dict(source="s1", value=25)]),
             dict(plan="Seat", monthly=25, five_hour_limit=True, team=True, weekly=[dict(source="s1", value=300)],
                  five_hour=[dict(source="s1", value=200)]),
             dict(plan="Middle", monthly=100, five_hour_limit=True, weekly=[dict(source="s1", value=800), dict(source="s2", value=1200)],
                  five_hour=[dict(source="s1", value=40), dict(source="s2", value=120)]),
             dict(plan="Big", monthly=200, five_hour_limit=False, weekly=[dict(source="s1", value=2000)], five_hour=[])]}}


def load(week, five, usual=None):
    return dict(windows=[dict(window="5-hour", busiest=five, usual=five / 3), dict(window="7-day", busiest=week, usual=usual or week / 4)])


def fit(week, five, monthly=None):
    calls = [Call(call_id=str(i), model="acme/model", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=10,
                  output_tokens=1, timestamp=i, workflow="w", accepted=None) for i in range(3)]
    return P.plan_fit(load(week, five), calls, {"acme/model": dict(input=1., cached=.1, write=1., output=5.)}, monthly, TABLE)


def test_a_plan_holds_when_even_its_lowest_measurement_is_above_your_busiest_window():
    f = fit(150, 100, [100])
    rows = {r["plan"]: r for r in f["plans"]}
    assert f["current"] == "Middle" and not rows["Middle"]["holds"] and rows["Middle"]["may_hold"] and rows["Middle"]["tight"] == ["5 hours"]
    assert rows["Small"]["tight"] == ["5 hours"] and rows["Big"]["holds"]   # no 5-hour limit on Big
    assert rows["Middle"]["busiest_week_share"] == [0.125, 0.188] and rows["Middle"]["busiest_five_hour_share"] == [0.833, 2.5]
    assert f["cheapest_that_holds"] == "Big" and f["cheapest_that_may_hold"] == "Middle"
    assert "Seat" not in {f["cheapest_that_holds"], f["cheapest_that_may_hold"], f["holds_week_not_five_hours"]}   # a team seat
    assert f["sources"]["s1"]["url"] == "https://example.org/-limits"   # no product word known for this provider


def test_a_cheaper_plan_that_holds_everything_is_named_with_the_saving():
    f = fit(150, 20, [100])
    text = " ".join(advisor_report.plan_fit_lines(dict(plan_load=dict(load(150, 20), plans=f))))
    assert "Small ($20 a month) would hold your busiest week and busiest 5 hours too: about $80 a month less" in text


def test_use_above_every_measurement_says_so_and_names_the_plan_that_holds_it():
    f = fit(900, 100, [20])
    text = " ".join(advisor_report.plan_fit_lines(dict(plan_load=dict(load(900, 100), plans=f))))
    assert "on Small ($20 a month) your busiest week used 4.5 times the weekly limit" in text
    assert "went above what public measurements put this plan at" in text and "Big ($200 a month) surely does" in text


def test_no_provider_in_the_table_gives_no_plan_check():
    calls = [Call(call_id="1", model="other/model", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=10,
                  output_tokens=1, timestamp=1, workflow="w", accepted=None)]
    assert P.plan_fit(load(10, 1), calls, {"other/model": dict(input=1., cached=.1, output=1.)}, [20], TABLE) is None


def test_the_bundled_plan_table_is_consistent_and_cites_every_value():
    table = P.load_plans()
    assert table["retrieved"] and table["meter"]
    for key, plans in table["providers"].items():
        assert re.fullmatch(r"h-[0-9a-f]{8}", key)
        for plan in plans:
            assert plan["monthly"] > 0 and plan["weekly"]
            for v in plan["weekly"] + plan["five_hour"]:
                assert v["source"] in table["sources"] and v["value"] > 0
                assert v.get("low", v["value"]) <= v["value"] <= v.get("high", v["value"])
            five = [v["value"] for v in plan["five_hour"]]
            assert not five or max(five) < min(v["value"] for v in plan["weekly"])   # a 5-hour window is less than a week
    for s in table["sources"].values():
        assert s["url"].startswith("https://") and s["read"] <= table["retrieved"]
    json.dumps(table)
