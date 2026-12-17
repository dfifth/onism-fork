"""Where the cost of agent work goes: models, kinds of turn, context size, light turns on the strongest model, local fit.
Invented models and prices only."""
import json

import pytest

from onism import advisor_agentcost as A, advisor_report
from onism.logs import Call
from tests.test_advisor_agent_profile import SECRET, agent_session, build

CATALOG = {"big": dict(input=15., cached=1.5, write=18.75, output=75.), "mid": dict(input=3., cached=.3, write=3.75, output=15.)}


def call(i, model, tool=None, out=100, inp=50_000, cached=40_000, written=0):
    output = f"[tool call] {tool} {{}}" if tool else "Done."
    return Call(call_id=str(i), model=model, system="", prompt="p", messages=(("user", "p"),), output=output, input_tokens=inp,
                output_tokens=out, timestamp=1.8e9 + i, workflow="agent-tool" if tool else "agent-text", accepted=None,
                cached_tokens=cached, cache_write_tokens=written)


def calls():
    out = [call(i, "big", "Read", out=80) for i in range(10)]                  # light: reads on the strongest model
    out += [call(10 + i, "big", None, out=150) for i in range(5)]             # light: short replies
    out += [call(20 + i, "big", "Edit", out=900) for i in range(5)]           # not light: long edits
    out += [call(30 + i, "big", "Task", out=50) for i in range(2)]            # never light: hands work to a subagent
    out += [call(40 + i, "mid", "Bash", out=300, inp=250_000, cached=240_000, written=5_000) for i in range(20)]
    return out


def test_light_turns_on_the_strongest_model_are_priced_on_the_cheaper_model_already_used():
    b = A.breakdown(calls(), CATALOG, local_context=60_000)
    light = b["light_turns_on_strongest_model"]
    assert (light["model"], light["alternative"], light["requests"]) == ("big", "mid", 15)
    assert light["kinds"] == {"read or search": 10, "reply without a tool": 5}
    expected = sum(c for c in (A._cost(x, CATALOG["big"]) - A._cost(x, CATALOG["mid"]) for x in calls()[:15]))
    assert light["difference"] == pytest.approx(expected, abs=0.01) and light["difference"] > 0


def test_cost_splits_add_up_and_name_kinds_models_and_context():
    b = A.breakdown(calls(), CATALOG, local_context=60_000)
    assert sum(m["cost"] for m in b["models"]) == pytest.approx(b["api_equivalent"], abs=0.02)
    assert sum(k["cost"] for k in b["kinds"]) == pytest.approx(b["api_equivalent"], abs=0.02)
    assert {k["kind"] for k in b["kinds"]} == {"read or search", "reply without a tool", "edit a file", "hand work to a subagent",
                                              "run a command"}
    assert {c["band"]: c["requests"] for c in b["context"]} == {"32K to 128K": 22, "over 200K": 20}
    assert b["local_fit"] == dict(context=60_000, requests=22, share_of_requests=round(22 / 42, 4),
                                  share_of_cost=b["local_fit"]["share_of_cost"])
    assert b["cache"]["writes_cost"] == pytest.approx(20 * 5_000 * 3.75 / 1e6, abs=0.01)
    assert b["cache"]["saved_by_reads"] > 0 and "never actual spend" in b["basis"]


def test_no_light_turn_comparison_without_a_cheaper_model_in_use():
    only_big = [call(i, "big", "Read") for i in range(25)]
    assert A.breakdown(only_big, CATALOG)["light_turns_on_strongest_model"] is None
    assert A.breakdown(only_big[:10], CATALOG) is None


def test_the_report_shows_the_breakdown_and_no_text(tmp_path):
    r = build(agent_session(tmp_path))
    assert r["agent_costs"]["requests"] == 24
    for text in (advisor_report.summary(r), advisor_report.markdown(r), advisor_report.markdown(r), json.dumps(advisor_report.for_json(r))):
        assert SECRET not in text and "pytest -q" not in text
    summary = advisor_report.summary(r)
    assert "WHERE THE COST GOES" in summary
    assert any(line.startswith("  By kind of turn:") for line in summary.splitlines())
    assert "Where the cost of agent work goes: kinds of turn" in advisor_report.markdown(r)
