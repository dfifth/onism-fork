"""Zero-configuration behavior: an unknown bill blocks savings claims, not the other findings."""
import json

import pytest

from onism import advisor, advisor_hardware as hw, advisor_onboarding as ob, advisor_sources, cli
from onism.errors import ConfigError
from tests.test_advisor import records


def build(tmp_path, rows=None, profile=None, machine=None):
    path = tmp_path / "calls.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (rows or records(40))))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile or {}, machine or {"manual": True}, hw.MODELS), stats


def test_unknown_bill_keeps_usage_findings_and_makes_no_savings_claim(tmp_path):
    r, _ = build(tmp_path)
    assert r["current"]["total"] is None and r["current"]["equivalent"] > 0 and r["stats"]["requests"] == 40
    assert r["answer"] and r["plan_comparison"] is None


def test_known_billing_removes_the_onboarding_block(tmp_path):
    r, _ = build(tmp_path, profile=dict(metered=True))
    assert "onboarding" not in r


def test_questions_follow_what_was_discovered():
    api = ob.questions(dict(adapters={"native": 3}), {"manual": True}, {})
    app = ob.questions(dict(adapters={"chatgpt": 3}), {}, {})
    assert "api" in {q["id"] for q in api} and "subscriptions" not in {q["id"] for q in api}
    assert {"subscriptions", "hardware"} <= {q["id"] for q in app}
    assert len(ob.questions(dict(adapters={}), {}, {})) <= 5
    known = ob.questions(dict(adapters={"native": 1}), {"manual": True}, dict(metered=True, private=False, local_monthly=3))
    assert known == []


def test_ask_applies_only_given_answers(monkeypatch):
    answers = iter(["y", "12.5"])
    p = advisor._ask({}, dict(adapters={"native": 1}), {"manual": True}, ask=lambda q: next(answers))
    assert p == {"metered": True, "local_monthly": 12.5}
    with pytest.raises(ConfigError):
        advisor._ask({}, dict(adapters={"native": 1}), {"manual": True}, ask=lambda q: "lots")
    # Closed input ends the questions without an error and keeps what was answered.
    assert advisor._ask({}, dict(adapters={"native": 1}), {"manual": True},
                        ask=lambda q: (_ for _ in ()).throw(EOFError)) == {}


def test_cli_ask_end_to_end_with_subscription_answer(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    path.write_text("".join(json.dumps(dict(r, source="chat")) + "\n" for r in records(40)))
    monkeypatch.setattr("builtins.input", lambda prompt="": "y" if "per token" in prompt else "")
    out = tmp_path / "out"
    assert cli.main(["analyze", str(path), "--ask", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["current"]["total"] is not None and "onboarding" not in report


def test_demo_is_self_contained_and_does_not_read_app_logs(tmp_path, monkeypatch, capsys):
    import socket

    def unexpected(*args, **kwargs):
        pytest.fail("The demo must not use a network, discover apps or detect hardware")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(advisor.advisor_sources, "discover", unexpected)
    monkeypatch.setattr(advisor.hardware, "detect", unexpected)
    monkeypatch.setattr(socket, "socket", unexpected)
    assert cli.main(["demo"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Invented" in text and "150 of 170" in text and "qwen3:8b" in text
    assert "onism analyze --ask" in text
    assert not list(tmp_path.iterdir())


def test_no_billing_questions_for_an_empty_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("An empty history needs no billing questions"))
    assert cli.main(["analyze", str(tmp_path), "--ask", "--out", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "No usable requests" in text and "onism demo" in text


def test_free_answer_distinguishes_zero_from_unknown():
    answers = iter(["free", "2"])
    assert advisor._ask({}, dict(adapters={"native": 1}), {"manual": True}, ask=lambda q: next(answers)) == {
        "monthly": [0], "local_monthly": 2}
