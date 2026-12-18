"""Different invented histories give different answers, end to end through `onism analyze` and the terminal summary."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_scenarios", ROOT / "examples/advisor/scenarios/make_scenarios.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    base = tmp_path_factory.mktemp("scenarios")
    out = {}
    for name in S.SCENARIOS:
        code, text = S.run(name, base / "logs", base / "reports")
        assert code == 0
        out[name] = flat(text)
        out[name + ".md"] = flat((base / "reports" / name / "report.md").read_text(encoding="utf-8"))
    for name in S.PERSONA_SCENARIOS:
        code, text, _ = S.run_persona(name, base / "logs", base / "reports")
        assert code == 0
        out[name] = flat(text)
        md = base / "reports" / name / "report.md"
        if md.is_file():
            out[name + ".md"] = flat(md.read_text(encoding="utf-8"))
    return out


def test_long_command_outputs_get_a_boss_a_hosted_helper_and_a_trained_helper(outputs):
    t = outputs["long-command-outputs"]
    assert "give its long, simple steps to a cheaper helper" in t and "Your plan, from your logs:" in t
    assert "it plans, decides and edits" in t and "720 of your 720 Bash calls printed 2,000+ tokens" in t
    assert "a. Now: gpt-5.6-luna, a cheaper paid model" in t and "condensing an agent's history 0.82 against 0.64" in t
    assert "no public test has scored it on condensing an agent's history" in t
    assert "b. Next: qwen3.8-27b" in t and "no public compaction score vouches for it" in t
    assert "A helper that summarizes your long Bash outputs: WORTH TRYING." in t
    assert "NOT WORTH IT" not in t                                   # the first answer names only what is worth trying
    assert "An open model trained to be the boss of your agent jobs | not worth it" in outputs["long-command-outputs.md"]
    assert "Your plan costs $100 a month." in t


def test_short_command_outputs_have_nothing_to_hand_off(outputs):
    t = outputs["short-command-outputs"]
    assert "Keep using the AI you pay for now." in t and "Your plan, from your logs:" not in t
    assert "A helper that summarizes" not in t and "NOT WORTH IT" not in t and "Training an open model" not in t
    assert "| not worth it |" in outputs["short-command-outputs.md"]
    assert "Paying per use would be cheaper." in t


def test_few_jobs_hand_off_but_are_not_enough_to_train_on(outputs):
    t = outputs["few-long-outputs"]
    assert "Your plan, from your logs:" in t
    assert "NOT YET" not in t
    assert "A helper that summarizes your long Bash outputs | not yet" in outputs["few-long-outputs.md"]
    assert "Onism wants 500" in outputs["few-long-outputs.md"]
    assert "under 28 days, so Onism does not compare their cost with your plan" in t


def test_without_a_cheaper_model_in_use_public_tests_still_pick_a_paid_helper(outputs):
    t = outputs["boss-only"]
    assert "a cheaper helper: gpt-5.6-luna, which public tests vouch for" in t
    assert "a. Now: gpt-5.6-luna, a cheaper paid model" in t and "b. Next: qwen3.8-27b" in t


def test_chat_and_extraction_histories_give_their_own_answers(outputs):
    assert "Keep using the AI you pay for now." in outputs["keep-renting"] and "Training an open model" not in outputs["keep-renting"]
    assert "A small model for your repeated 'extraction' requests: WORTH TRYING." in outputs["specialization"]
    assert "What it can earn: up to $" in outputs["specialization"]
    assert "NOT YET" not in outputs["specialization-unjustified"]
    assert "A small model for your repeated 'extraction' requests | not yet" in outputs["specialization-unjustified.md"]
    assert "Run your own model for 88% of this work (your extraction requests)" in outputs["hybrid"]


def test_every_answer_keeps_its_caveat_and_no_training_how(outputs):
    for name, t in outputs.items():
        if name.endswith(".md"):
            continue
        assert ("A best guess from public tests and your logs, not a measured result" in t
                or "The rest is a best guess from public tests and your logs" in t), name
        assert "How 1:" not in t and "LoRA" not in t, name
