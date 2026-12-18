"""check-helper: a measured helper report on your own long tool outputs, with invented sessions and a fake local server."""
import json

import pytest

import fakeserver
from onism import advisor_helper as H
from onism import cli
from onism.errors import ConfigError

OUTPUT = "\n".join(["collected 40 items", "tests/test_app.py::test_ok PASSED"] * 400
                   + ["FAILED tests/test_app.py::test_total - AssertionError: 3 != 4", "1 failed, 39 passed in 2.1s"])


def sessions(tmp_path, n=6):
    """n invented agent jobs, each running one command whose output is long, then editing a file."""
    folder = tmp_path / "logs" / "projects" / "-work"
    folder.mkdir(parents=True)
    for s in range(n):
        sid = f"00000000-0000-4000-8000-{s:012d}"
        rows, parent = [dict(sessionId=sid, type="user", uuid="u0", parentUuid=None, timestamp="2026-12-01T09:00:00.000Z",
                             message=dict(role="user", content="Run the tests and fix the failure."))], "u0"
        for i, (tool, result) in enumerate((("Bash", OUTPUT), ("Edit", "ok"))):
            rows.append(dict(sessionId=sid, type="assistant", uuid=f"a{i}", parentUuid=parent, timestamp=f"2026-12-01T09:0{i}:00.000Z",
                             message=dict(id=f"m{s}{i}", role="assistant", model="model-omega",
                                          content=[dict(type="tool_use", id=f"t{i}", name=tool, input={"command": "pytest -q"})],
                                          usage=dict(input_tokens=500, output_tokens=40))))
            rows.append(dict(sessionId=sid, type="user", uuid=f"r{i}", parentUuid=f"a{i}", timestamp=f"2026-12-01T09:0{i}:30.000Z",
                             message=dict(role="user", content=[dict(type="tool_result", tool_use_id=f"t{i}", content=result)])))
            parent = f"r{i}"
        rows.append(dict(sessionId=sid, type="assistant", uuid="a9", parentUuid=parent, timestamp="2026-12-01T09:05:00.000Z",
                         message=dict(id=f"m{s}9", role="assistant", model="model-omega", content=[dict(type="text", text="Fixed.")],
                                      usage=dict(input_tokens=500, output_tokens=10))))
        (folder / f"{sid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder.parent.parent


def test_facts_are_paths_counts_and_error_lines():
    found = H.facts(OUTPUT)
    assert "tests/test_app.py::test_total" not in found and "tests/test_app.py" in found
    assert "1 failed" in found and "39 passed" in found and "assertionerror" in found


def test_the_helper_check_measures_report_size_and_kept_facts_and_keeps_no_text(tmp_path, capsys):
    logs = sessions(tmp_path)
    report = "1 failed, 39 passed. FAILED tests/test_app.py::test_total: AssertionError 3 != 4."

    def respond(path, headers, body):
        assert path == "/api/chat" and "1 failed, 39 passed" in body["messages"][1]["content"]
        return 200, {"message": {"content": report}, "prompt_eval_count": 4000, "eval_count": 30}

    with fakeserver.serve(respond) as (url, seen):
        assert cli.main(["check-helper", str(logs), "--helper", "tiny", "--base-url", url, "--yes", "--out", str(tmp_path / "h")]) == 0
    assert len(seen) == 6
    doc = json.loads((tmp_path / "h" / "helper.json").read_text())
    assert doc["samples"] == 6 and doc["simulated"] is True and doc["facts_kept"] == 1.0
    assert 0 < doc["report_share"]["median"] < 0.05
    assert "AssertionError" not in (tmp_path / "h" / "helper.json").read_text()
    assert "Measured on 6 of your outputs" in capsys.readouterr().out


def test_the_preview_sends_nothing_and_a_hosted_helper_needs_a_cap(tmp_path, capsys):
    logs = sessions(tmp_path)
    assert cli.main(["check-helper", str(logs), "--helper", "tiny", "--dry-run"]) == 0
    assert "Dry run: nothing was sent." in capsys.readouterr().out
    with pytest.raises(ConfigError, match="spend cap"):
        H.run(cli.build_parser().parse_args(["check-helper", str(logs), "--helper", "x", "--base-url", "https://example.org/v1",
                                             "--hosted-approved"]))


def test_a_measured_report_size_replaces_the_assumed_one_in_the_plan(tmp_path):
    from tests.test_advisor_decide import CAT, SNAPSHOT, off_table, rows_for, tool_session
    from onism import advisor_decide as D
    rows = tool_session()
    measured = dict(helper="tiny", samples=20, report_share=dict(median=0.05, p90=0.08), facts_kept=0.9)

    def run(m):
        return D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, off_table(), dict(helper_check=m) if m else {}, 30,
                        {"agent: build and run": dict(cost=300.)}, catalog=CAT)["workflows"][0]["offload"]
    assumed, real = run(None), run(measured)
    assert real["saved_share"][0] > assumed["saved_share"][0] and real["measured"]["samples"] == 20
    assert any("measured: 20 of your outputs" in r for r in real["reasons"])


def test_the_messages_api_sends_the_system_text_apart_and_reads_content_blocks(tmp_path, monkeypatch):
    logs = sessions(tmp_path, n=2)
    monkeypatch.setenv("HELPER_KEY", "k-123")

    def respond(path, headers, body):
        assert path == "/messages" and body["system"].startswith("You are a helper") and body["messages"][0]["role"] == "user"
        assert headers["x-api-key"] == "k-123" and headers["an" + "thropic-version"] and "temperature" not in body
        return 200, {"content": [{"type": "text", "text": "1 failed, 39 passed in tests/test_app.py"}], "usage": {"input_tokens": 9, "output_tokens": 12}}

    with fakeserver.serve(respond) as (url, seen):
        assert cli.main(["check-helper", str(logs), "--helper", "tiny", "--base-url", url, "--api", "messages",
                         "--api-key-env", "HELPER_KEY", "--yes", "--out", str(tmp_path / "h")]) == 0
    doc = json.loads((tmp_path / "h" / "helper.json").read_text())
    assert doc["samples"] == 2 and all(r["report_tokens"] == 12 for r in doc["rows"])


def test_code_identifiers_are_not_file_names_and_reads_are_told_from_runs():
    assert H.facts("x = call.model; p.get('a'); see src/app.py and README.md") == {"src/app.py", "readme.md"}
    assert H.READS.search('Bash {"command":"sed -n 1,40p onism/app.py"}') and H.READS.search('Read {"path": "a.py"}')
    assert not H.READS.search('Bash {"command":"pytest -q"}')


def test_a_helper_that_drops_most_key_facts_is_not_trusted_and_the_plan_says_what_to_do():
    from onism import advisor_report
    m = dict(facts_kept=0.15, by_kind={"command run": dict(facts_kept=0.25), "file read": dict(facts_kept=0.12)})
    text = advisor_report._weak_helper(m)
    assert "too few to trust" in text and "keep file reads with the boss" in text
    assert advisor_report._weak_helper(dict(facts_kept=0.9)) == ""


def test_the_helper_check_measures_speed_from_reported_counts_only(tmp_path, monkeypatch, capsys):
    from onism import advisor_validate
    logs = sessions(tmp_path)
    ticks = iter(range(0, 10_000_000, 2))   # each call takes two seconds of a clock that moves only when asked
    monkeypatch.setattr(advisor_validate, "_clock", lambda: next(ticks))
    reply = {"message": {"content": "1 failed, 39 passed. FAILED tests/test_app.py"}, "prompt_eval_count": 4000, "eval_count": 30}
    with fakeserver.serve(lambda *args: (200, reply)) as (url, seen):
        assert cli.main(["check-helper", str(logs), "--helper", "tiny", "--base-url", url, "--yes", "--out", str(tmp_path / "h")]) == 0
    doc = json.loads((tmp_path / "h" / "helper.json").read_text())
    assert doc["speed"] == dict(output_tokens_per_second=15.0, speed_calls=6)
    assert "Speed: 15.0 output tokens a second over 6 calls" in capsys.readouterr().out
    unreported = {"message": {"content": "1 failed, 39 passed."}}   # no eval_count: the size is estimated, so no speed
    with fakeserver.serve(lambda *args: (200, unreported)) as (url, seen):
        assert cli.main(["check-helper", str(logs), "--helper", "tiny", "--base-url", url, "--yes", "--out", str(tmp_path / "u")]) == 0
    assert "speed" not in json.loads((tmp_path / "u" / "helper.json").read_text())


@pytest.mark.parametrize("speed", [dict(output_tokens_per_second="fast", speed_calls=6), dict(output_tokens_per_second=-3, speed_calls=6),
                                   dict(output_tokens_per_second=9.5, speed_calls=True), "15 tokens/s", dict()])
def test_an_edited_speed_in_a_helper_file_is_dropped(tmp_path, speed):
    path = tmp_path / "helper.json"
    path.write_text(json.dumps(dict(kind=H.KIND, version=H.VERSION, helper="tiny", report_share=dict(median=.05, p90=.08), speed=speed)))
    assert "speed" not in H.load(path)


def test_a_measured_speed_is_carried_into_the_plan():
    from tests.test_advisor_decide import CAT, SNAPSHOT, off_table, rows_for, tool_session
    from onism import advisor_decide as D
    rows = tool_session()
    measured = dict(helper="tiny", samples=20, report_share=dict(median=0.05, p90=0.08), facts_kept=0.95, local=True,
                    speed=dict(output_tokens_per_second=21.5, speed_calls=20))
    off = D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, off_table(), dict(helper_check=measured), 30,
                   {"agent: build and run": dict(cost=300.)}, catalog=CAT)["workflows"][0]["offload"]
    assert off["measured"]["speed"] == measured["speed"]
    measured_reasons = [r for r in off["reasons"] if r.startswith("Measured on your own outputs: tiny")]
    assert measured_reasons and all("21.5 output tokens a second" in r for r in measured_reasons)
