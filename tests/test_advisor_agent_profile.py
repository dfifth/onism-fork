"""The agent-traffic profile uses structure only, appears in every format, and never moves agent work."""
import json

from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources, sensitive
from tests.test_advisor import GPU, records

SECRET = "quarterly_payroll_reconciliation.py"


def agent_session(tmp_path, turns=24):
    sid = "6f1c2d3e-0000-4000-8000-0000000000bb"
    rows = [dict(sessionId=sid, isSidechain=False, type="user", uuid="u0", parentUuid=None, timestamp="2026-12-01T00:00:00.000Z",
                 message=dict(role="user", content=f"Please fix {SECRET}"))]
    parent = "u0"
    for i in range(turns):
        tool, args = (("Edit", {"file": SECRET}), ("Bash", {"command": "pytest -q"}), ("Read", {"file": SECRET}))[i % 3]
        rows.append(dict(sessionId=sid, isSidechain=False, type="assistant", uuid=f"a{i}", parentUuid=parent,
                         timestamp=f"2026-12-01T00:{i // 2:02d}:{(i % 2) * 30:02d}.000Z",
                         message=dict(id=f"msg_{i}", role="assistant", model="model-omega",
                                      content=[dict(type="tool_use", id=f"t{i}", name=tool, input=args)],
                                      usage=dict(input_tokens=1000 + 500 * i, output_tokens=60, cache_read_input_tokens=800, cache_creation_input_tokens=0))))
        rows.append(dict(sessionId=sid, isSidechain=False, type="user", uuid=f"r{i}", parentUuid=f"a{i}", timestamp="2026-12-01T00:30:00.000Z",
                         message=dict(role="user", content=[dict(type="tool_result", tool_use_id=f"t{i}", content="ok output text")])))
        parent = f"r{i}"
    folder = tmp_path / "projects" / "-work-app"
    folder.mkdir(parents=True)
    path = folder / f"{sid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def build(path, rows=None):
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, dict(days=30, metered=True, local_monthly=1), dict(GPU, manual=True), hw.MODELS)


def test_profile_describes_structure_and_nothing_is_routed(tmp_path):
    r = build(agent_session(tmp_path))
    ag = r["agent_profile"]
    assert ag["tool_call_requests"] == ag["requests"] == 24 and ag["tool_call_share"] == 1.0
    assert {t["tool"] for t in ag["tool_types"]} == {"Edit", "Bash", "Read"}
    assert ag["tool_loops"]["count"] == 1 and ag["tool_loops"]["longest"] == 24
    assert ag["edit_run_cycles"]["edit_then_run"] == 8 and ag["edit_run_cycles"]["run_then_edit"] == 0
    assert ag["context_growth"]["last_over_first_median"] > 1
    assert "routes nothing" not in ag["routing"] and "not routed by label" in ag["routing"]
    assert ag["cannot_decide"]


def test_profile_appears_in_every_format_without_any_text_from_the_session(tmp_path):
    r = build(agent_session(tmp_path))
    outputs = {"json": json.dumps(r), "md": advisor_report.markdown(r), "html": advisor_report.markdown(r), "terminal": advisor_report.summary(r)}
    for name, text in outputs.items():
        assert SECRET not in text and "pytest -q" not in text, name
    assert "AGENT TRAFFIC" in outputs["terminal"] and "Agent traffic profile" in outputs["md"] and "Agent traffic profile" in outputs["html"]


def test_chat_traffic_has_no_agent_profile(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(records(60)))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(days=1, metered=True), dict(GPU, manual=True), hw.MODELS)
    assert "agent_profile" not in r


def test_plain_conversation_rows_are_not_agent_traffic(tmp_path):
    path = tmp_path / "chat.jsonl"
    path.write_text("".join(json.dumps(dict(conversation=[dict(role="user", content=f"What is {i} + 2? Reply with the number only."),
                                                          dict(role="assistant", content=str(i + 2))],
                                           model="gpt-4o", timestamp=f"2026-12-01T10:{i:02d}:00Z")) + "\n" for i in range(30)))
    calls, stats = advisor_sources.read([path])
    assert len(calls) == 30
    r = advisor.build(calls, stats, dict(days=1, metered=True), dict(GPU, manual=True), hw.MODELS)
    assert "agent_profile" not in r


def test_a_left_out_tool_call_changes_the_profile_and_leaks_nothing(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    fake_key = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    path = agent_session(tmp_path, turns=24)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    last = rows[-1]
    rows.append(dict(sessionId=last["sessionId"], isSidechain=False, type="assistant", uuid="a_secret", parentUuid=last["uuid"],
                     timestamp="2026-12-01T01:00:00.000Z",
                     message=dict(id="msg_secret", role="assistant", model="model-omega",
                                  content=[dict(type="tool_use", id="t_secret", name="Bash", input=dict(command=f"login --token {fake_key}"))],
                                  usage=dict(input_tokens=1000, output_tokens=60, cache_read_input_tokens=800, cache_creation_input_tokens=0))))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls, stats = advisor_sources.read([path])
    assert len(calls) == 24 and stats["credentials"] == 1
    without = advisor.build(calls, dict(stats, left_out_turns=[]), dict(days=30, metered=True), dict(GPU, manual=True), hw.MODELS)["agent_profile"]
    r = advisor.build(calls, stats, dict(days=30, metered=True), dict(GPU, manual=True), hw.MODELS)
    ag = r["agent_profile"]
    assert without["requests"] == 24 and ag["requests"] == 25 and ag["left_out_requests"] == 1
    assert ag["tool_call_requests"] == 25 and ag["tool_loops"]["longest"] == 25 and without["tool_loops"]["longest"] == 24
    assert "left out as credential-like" in " ".join(ag["caveats"])
    for name, text in {"json": json.dumps(r), "md": advisor_report.markdown(r), "html": advisor_report.markdown(r),
                       "terminal": advisor_report.summary(r)}.items():
        assert fake_key not in text and "login --token" not in text, name


def test_a_tool_call_after_a_sentence_still_counts_as_a_tool_call():
    from onism.advisor_agent import _tool
    assert _tool("I'll read the file first.\n[tool call] Read {}") == "Read"
    assert _tool("[tool call] Bash {}") == "Bash" and _tool("Just text, no call.") is None
    assert _tool("Mentions [tool call] inline but not at a line start") is None
