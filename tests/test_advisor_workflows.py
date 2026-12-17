"""Workflow types by session shape, their costs and model mix, session habits, and quality-against-price advice.
Invented models, prices and sessions only."""
import json

import pytest

from onism import advisor_report, advisor_workflows as W
from onism.logs import Call
from tests.test_advisor_agent_profile import SECRET, agent_session, build

CATALOG = {"big": dict(input=15., cached=1.5, write=18.75, output=75.), "mid": dict(input=3., cached=.3, write=3.75, output=15.),
           "small": dict(input=1., cached=.1, write=1.25, output=5.)}


def call(i, model, tool=None, at=0., inp=50_000, cached=40_000, written=0, workflow=None, out=300):
    output = f"[tool call] {tool} {{}}" if tool else "Done."
    return Call(call_id=str(i), model=model, system="", prompt="p", messages=(("user", "p"),), output=output, input_tokens=inp,
                output_tokens=out, timestamp=1.8e9 + at, workflow=workflow or ("agent-tool" if tool else "agent-text"),
                accepted=None, cached_tokens=cached, cache_write_tokens=written)


def history():
    calls, ids = [], []

    def add(sid, rows):
        calls.extend(rows)
        ids.extend([sid] * len(rows))

    # build and run, on the strongest model, with very long context
    add("build", [call(i, "big", ("Bash", "Edit", "Read")[i % 3], at=10 * i, inp=250_000, cached=240_000, written=2_000) for i in range(30)])
    # orchestration: hands work to subagents, which are marked
    add("orch", [call(100 + i, "big", "Task", at=10 * i) for i in range(4)]
        + [call(200 + i, "big", "Read", at=50 + 10 * i, workflow="subagent:agent-tool") for i in range(12)])
    # conversation, resumed after long pauses that rewrite the cache
    add("chat", [call(300 + i, "mid", None, at=1000 * i, inp=60_000, cached=10_000 if i else 0, written=50_000) for i in range(8)])
    # quick question
    add("quick", [call(400, "mid", None, at=0, inp=3_000, cached=0)])
    # a little use of the small model elsewhere, so it counts as one in use
    add("other", [call(500 + i, "small", None, at=10 * i, inp=2_000, cached=0) for i in range(3)])
    return calls, ids


def by_name(result):
    return {f["workflow"]: f for f in result["workflows"]}


def test_sessions_get_a_workflow_type_from_their_shape():
    got = by_name(W.analyze(*history(), CATALOG))
    assert {k: v["sessions"] for k, v in got.items()} == {"agent: build and run": 1, "orchestration": 1,
                                                           "conversation and writing": 1, "quick question": 2}
    assert got["orchestration"]["subagent_requests"] == 12


def test_orchestration_prices_only_its_subagents_on_a_cheaper_model_and_names_the_risk():
    o = by_name(W.analyze(*history(), CATALOG))["orchestration"]
    assert o["move"]["requests"] == 12 and o["move"]["scope"] == "subagent requests only" and o["move"]["alternative"] == "mid"
    assert o["move"]["difference"] > 0 and "high for the main thread" in o["quality_risk"]


def test_long_context_and_resumes_after_a_pause_are_priced_as_habits():
    got = by_name(W.analyze(*history(), CATALOG))
    assert got["agent: build and run"]["long_context_share_of_cost"] == 1.0
    assert got["agent: build and run"]["resumed_after_pause"] == 0   # cache writes 10 seconds apart are not resumes
    assert any(a.startswith("Habit: 100% of this workflow's cost comes from requests with over 200K") for a in got["agent: build and run"]["advice"])
    chat = got["conversation and writing"]
    assert chat["resumed_after_pause"] == 7 and chat["resume_share_of_cost"] > 0.05
    assert any("after a pause of more than 5 minutes" in a for a in chat["advice"])


def test_shares_add_up_and_the_basis_says_heuristic():
    r = W.analyze(*history(), CATALOG)
    assert sum(f["cost"] for f in r["workflows"]) == pytest.approx(r["api_equivalent"], abs=0.05)
    assert "HEURISTIC" in r["basis"] and "never actual spend" in r["basis"]


def test_subagents_not_marked_are_said_so():
    calls, ids = history()
    calls = [c if not c.workflow.startswith("subagent:") else Call(**{**c.__dict__, "workflow": "agent-tool"}) for c in calls]
    o = by_name(W.analyze(calls, ids, CATALOG))["orchestration"]
    assert o["move"]["scope"].startswith("all of its requests")
    assert any("cannot be priced apart" in a for a in o["advice"])


def test_the_report_shows_workflows_and_no_text(tmp_path):
    r = build(agent_session(tmp_path))
    assert r["workflow_types"]["workflows"][0]["workflow"] == "agent: build and run"
    assert "workflows" not in r   # one engine: the old per-task routes are gone
    for text in (advisor_report.summary(r), advisor_report.markdown(r), advisor_report.markdown(r), json.dumps(advisor_report.for_json(r))):
        assert SECRET not in text
    assert "WORKFLOWS" in advisor_report.summary(r) and "Workflow recommendations" in advisor_report.markdown(r)
