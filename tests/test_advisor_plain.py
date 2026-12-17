"""The plain summary: the default terminal output, built only from figures the report holds, in short sentences."""
import json
from pathlib import Path

from onism import advisor_report, cli
from tests.test_advisor_agent_profile import agent_session, build

import importlib.util

MAKE = Path(__file__).resolve().parents[1] / "examples" / "advisor" / "personas" / "make_personas.py"


def test_the_plain_summary_answers_first_and_explains_without_jargon(tmp_path):
    text = "\n".join(advisor_report.plain_summary(build(agent_session(tmp_path))))
    assert text.startswith("WHAT ONISM SAYS") and "Why:" in text
    for jargon in ("HEURISTIC", "API-EQUIVALENT", "90th percentile", "p90", "workflow_types"):
        assert jargon not in text
    assert "--details" in text


def test_the_plain_summary_follows_the_verdicts(tmp_path):
    spec = importlib.util.spec_from_file_location("make_personas", MAKE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(tmp_path, only={"hybrid", "own-locally", "complex-agents"})
    PERSONAS = tmp_path
    own = json.loads((PERSONAS / "hybrid" / "report.json").read_text())
    measure = json.loads((PERSONAS / "own-locally" / "report.json").read_text())
    frontier = json.loads((PERSONAS / "complex-agents" / "report.json").read_text())
    assert "Run your own model for 88% of this work" in " ".join(" ".join(advisor_report.plain_summary(own)).split())
    text = " ".join(" ".join(advisor_report.plain_summary(measure)).split())
    assert "Keep what you use for single requests for now" in text and "What would settle it" in text and "--next" in text
    assert "Keep using the AI you pay for now" in "\n".join(advisor_report.plain_summary(frontier))


def test_the_terminal_shows_the_plain_summary_and_details_on_request(tmp_path, capsys):
    path = agent_session(tmp_path)
    assert cli.main(["analyze", str(path.parent), "--non-interactive", "--metered", "--out", str(tmp_path / "a")]) == 0
    short = capsys.readouterr().out
    assert cli.main(["analyze", str(path.parent), "--non-interactive", "--metered", "--details", "--out", str(tmp_path / "b")]) == 0
    full = capsys.readouterr().out
    assert short.startswith("WHAT ONISM SAYS") and "WHAT IT COSTS" not in short
    assert "OWN OR FRONTIER" in full and "WHAT IT COSTS" in full


def test_the_plain_summary_is_the_same_for_the_same_report(tmp_path):
    r = build(agent_session(tmp_path))
    assert advisor_report.plain_summary(r) == advisor_report.plain_summary(r)


def test_old_bundled_data_is_named_with_its_age():
    from datetime import date
    report = dict(data_dates=dict(catalog="2026-01-01", benchmarks="2026-12-01"))
    line = advisor_report.stale_data(report, today=date(2026, 12, 16))
    assert line.startswith("Onism's bundled data is old: the model list (2026-01-01, 349 days old)") and "public scores" not in line
    assert advisor_report.stale_data(report, today=date(2026, 1, 2)) is None


def test_a_model_with_no_price_is_never_called_too_expensive_to_own():
    plain = dict(passes=True, tier="a server with eight 80 GB GPUs", model="open/x", gap=0.0, bar=0.05)
    report = dict(own_or_frontier=dict(workflows=[dict(workflow="agent: build and run", verdict="frontier", plain=plain, share_of_cost=None)]),
                  pricing=dict(priced_requests=0, unpriced=[dict(model="mystery-model", reason="model not in catalog: unpriced")]))
    text = " ".join(" ".join(advisor_report.plain_summary(report)).split())
    assert "cannot tell whether that would pay" in text and "does not pay for that" not in text
    assert "no price for mystery-model" in text and "(+0 points)" in text
