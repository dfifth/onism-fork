"""Materially different personas must reach materially different, honest conclusions."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "examples" / "advisor" / "personas"
spec = importlib.util.spec_from_file_location("make_personas", ROOT / "make_personas.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

EXPECTED = {"keep-renting": {"frontier"}, "own-locally": {"measure first"}, "hybrid": {"split"},
            "specialization": {"measure first"}, "apple-silicon": {"own"}, "several-subscriptions": {"frontier"},
            "free-tier": {"frontier"}, "complex-agents": {"frontier"}, "shared-accounts": {"frontier"}}


def _verdicts(report):
    return {w["verdict"].split(" (")[0] for w in report["own_or_frontier"]["workflows"]}


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("personas")
    mod.main(out)
    return out


@pytest.fixture(scope="module")
def reports(generated):
    return {p.name: json.loads((p / "report.json").read_text()) for p in generated.iterdir()}


@pytest.fixture(scope="module")
def markdown(generated):
    return {p.name: (p / "report.md").read_text() for p in generated.iterdir()}


def test_each_persona_reaches_its_expected_verdict(reports):
    assert {k: _verdicts(reports[k]) for k in EXPECTED} == EXPECTED


def test_one_answer_and_no_old_engine_fields(reports):
    for name, r in reports.items():
        assert r["answer"] and not {"strategy", "scenarios", "workflows", "recommendation", "savings_split"} & r.keys(), name
        if r.get("own_or_frontier"):
            assert r["answer"] == r["own_or_frontier"]["summary"]


def test_without_prompts_there_is_no_decision(reports):
    assert "own_or_frontier" not in reports["metadata-only"] and reports["metadata-only"]["answer"].startswith("Recorded spending")
    assert "makes no savings claim" in reports["metadata-only"]["answer"]


def test_unjustified_training_is_not_recommended(reports):
    worth = {t["verdict"] for w in reports["specialization-unjustified"]["own_or_frontier"]["workflows"] for t in w["training"]}
    assert "worth trying" not in worth


def test_apple_silicon_laptop_is_screened_by_memory_only(reports):
    """Hardware is entered by hand with the unified-memory flag, and the measured local quality decides the work."""
    r = reports["apple-silicon"]
    assert r["hardware"]["ram_gib"] == 32 and r["hardware"]["vram_gib"] == 0 and r["hardware"]["unified"]
    assert "measured on your own requests" in " ".join(r["own_or_frontier"]["workflows"][0]["reasons"])


def test_several_subscriptions_are_kept_and_charged_once_each(reports):
    r = reports["several-subscriptions"]
    assert r["current"]["fixed"] == 65 and r["current"]["total"] == 65


def test_free_user_pays_nothing_and_keeps_it(reports):
    r = reports["free-tier"]
    assert r["current"]["total"] == 0 and _verdicts(r) == {"frontier"}


def test_unknown_format_is_excluded_and_counted_honestly(reports):
    r = reports["unknown-format"]
    st = r["stats"]
    assert st["requests"] == 0 and st["files"] == 3 and st["excluded"] == 21 and st["malformed"] == 20
    assert any("21 records were left out" in text for text in r["limitations"])
    assert r["answer"].startswith("No usable requests") and "own_or_frontier" not in r


def test_complex_agent_workflows_stay_on_the_frontier(reports):
    assert _verdicts(reports["complex-agents"]) == {"frontier"}


def test_conflicting_data_is_counted_not_averaged(reports):
    r = reports["conflicting-data"]
    assert r["stats"]["malformed"] == 5 and r["stats"]["excluded"] == 5
    # Mixed currencies stay apart: the EUR line is counted but never added to the USD total.
    kind = r["metadata"]["kinds"]["billing_record"]
    assert kind["records"] == 2 and kind["non_usd_records"] == 1 and kind["observed_usd"] == 12.5
    assert any("5 records were left out" in text for text in r["limitations"])
    assert any("unlabeled overlap cannot be excluded" in text for text in r["limitations"])
    # Behavior pinned from the real code: repeated IDs with different content are kept as separate requests
    # (no duplicate is reported) and the contradictory token counts are used as given.
    assert r["stats"]["duplicates"] == 0 and r["stats"]["requests"] == 36 and r["stats"]["sessions"] == 30
    amb = r["stats"]["coverage"]["ambiguity"]
    assert amb.get("same_id_different_content", 0) >= 1 and amb.get("token_count_mismatch", 0) >= 1


def test_two_accounts_with_one_model_id_are_reported_as_ambiguous(reports):
    r = reports["shared-accounts"]
    assert r["stats"]["coverage"]["ambiguity"] == {"multiple_accounts_possible": True}
    assert r["current"]["fixed"] == 40


def test_mixed_cloud_and_local_history_keeps_both_sets_of_models(reports):
    r = reports["mixed-cloud-local"]
    assert set(r["models"]) == {"gpt-5.4", "qwen3:8b"} and r["models"]["qwen3:8b"] == 60
    assert r["current"]["equivalent"] is None   # a local model has no list price, and none is invented


def test_reports_never_contain_prompts_or_paths(reports, tmp_path_factory):
    """The privacy promise made in the README, checked on every persona report in all three formats."""
    import tempfile
    out = Path(tmp_path_factory.mktemp("privacy"))
    mod.main(out)
    for name, spec in mod.PERSONAS.items():
        text = "\n".join((out / name / part).read_text() for part in ("report.md", "report.json"))
        rows = spec["rows"]() if spec["rows"] else []
        prompts = {r["prompt"] for r in rows if isinstance(r, dict) and isinstance(r.get("prompt"), str)}
        for prompt in list(prompts)[:50]:
            assert prompt not in text and prompt[:40] not in text, (name, prompt[:40])
        for r in rows[:50]:
            if isinstance(r, dict):
                for turn in r.get("messages", [])[:3]:
                    assert turn["content"] not in text
        assert tempfile.gettempdir() not in text and "history.json" not in text and str(out) not in text, name


def test_own_or_frontier_is_not_one_answer_for_everyone(reports):
    seen = {v for r in reports.values() if r.get("own_or_frontier") for v in _verdicts(r)}
    assert {"frontier", "own"} <= seen and "measure first" in seen


def test_measured_local_quality_decides_its_task(reports):
    lines = " ".join(reports["hybrid"]["own_or_frontier"]["workflows"][0]["reasons"])
    assert "measured on your own requests: 98% success on extraction" in lines


def test_repeated_routine_work_points_at_training(reports):
    training = reports["specialization"]["own_or_frontier"]["workflows"][0]["training"]
    assert any(t["direction"] == "extraction" and t["verdict"] == "worth trying" for t in training)
