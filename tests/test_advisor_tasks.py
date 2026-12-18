"""Contract checks for the input-only rules and descriptive matched comparisons."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from onism import advisor_lang
from onism.advisor_tasks import analyze
from onism.errors import ConfigError
from onism.logs import Call, read_calls


def example(text, **kw):
    call = Call("private-id", "private-model", "", text, (("user", text),), "private-output",
                50, 20, None, "private-workflow", None)
    return replace(call, **kw)




@pytest.mark.parametrize("text,label", [
    ("Debug a failing test", "debugging"),
    ("Review this diff", "code review"),
    ("Implement a new UI", "coding"),
    ("Prove this theorem", "math"),
    ("…", "unknown"),
])
def test_labels(text, label):
    rows, _ = analyze([example(text)], ["x"])
    assert rows[0]["task"] == label


def test_pre_request_decision_has_no_target_or_future_leakage():
    call = example("Extract dates from record 103")
    later = example("Extract dates from record 104")
    changed = replace(call, output="[tool call] read_file", accepted=False, truth="debugging",
                      model="different", workflow="agent-tool", output_tokens=5000)
    rows, summary = analyze([call, later], ["x", "y"], {"1": "extraction"})
    other, second = analyze([changed], ["x"], {"1": "extraction"})
    assert rows[0] == other[0]
    assert rows[0]["routine"] and not rows[0]["repeated"] and rows[1]["repeated"]
    assert summary["tool_replies"] == 0 and second["tool_replies"] == 1


def test_session_and_subtasks_are_distinct():
    calls = [example("Debug this error"), example("[tool result] review this diff"),
             example("Summarize and translate my medical file"), example("Draft a reply about today's news")]
    rows, summary = analyze(calls, ["id"] * 4)
    assert rows[1]["task"] == "tool use"
    assert rows[2]["labels"] == ["summarization", "translation"]
    assert rows[2]["sensitive"] and rows[3]["external"]
    assert not any(r["routine"] for r in rows)
    assert summary["session_tasks"] == {"debugging": 1}
    assert summary["multi_request_sessions"] == 1


def test_no_feedback_as_truth_no_secret_disclosure_and_equal_input_weight():
    a = example("Classify private-input", truth="target", output="target", accepted=False)
    b = replace(a, model="private-other", output="private-output", accepted=True)
    calls = [a, a, replace(a, output="other"), b, replace(b, truth=None),
             replace(b, messages=(("user", "private-new"),))]
    _, summary = analyze(calls, ["private-id"] * len(calls))
    assert summary["truth_count"] == 5 and summary["exact_matches"] == 2
    assert summary["accepted"] == 3 and summary["feedback_count"] == 6
    comparison, = summary["comparisons"]
    assert comparison["matched_inputs"] == 1
    assert comparison["a_exact_equivalents"] == pytest.approx(2 / 3)
    assert comparison["b_exact_equivalents"] == 0
    assert "private-" not in json.dumps(summary)


def test_manual_correction_cannot_override_sensitivity():
    rows, _ = analyze([example("patient record")], ["id"], {"1": "extraction"})
    assert rows[0]["task"] == "extraction" and not rows[0]["routine"]
    for bad in ({"1": "untrusted label"}, {"0": "question"}, {"2": "unknown"}, {"1": []}, []):
        with pytest.raises(ConfigError):
            analyze([example("patient record")], ["id"], bad)


def test_indirect_cues_need_review():
    rows, _ = analyze([example("Identify which of these are cities")], [0])
    assert rows[0]["task"] == "classification"
    assert not rows[0]["routine"]


@pytest.mark.parametrize("text,label", [
    ("9 + 12", "math"),
    ("    def foo(x):", "coding"),
    ("RuntimeError: interrupted", "debugging"),
])
def test_structural_clues(text, label, monkeypatch):
    monkeypatch.setattr(advisor_lang, "_MODEL", {})  # the structural rules are checked on their own here
    rows, _ = analyze([example(text)], [0])
    assert rows[0]["task"] == label
    if rows[0]["cue"] == "structural cue":
        assert not rows[0]["routine"]


def test_bare_function_stub_is_code_completion(monkeypatch):
    monkeypatch.setattr(advisor_lang, "_MODEL", {})
    stub = 'from typing import List\n\n\ndef total(xs: List[int]) -> int:\n    """ Sum the list. """\n'
    rows, _ = analyze([example(stub), example("def total(xs):\n    return sum(xs)")], [0, 1])
    assert rows[0]["task"] == "code completion" and rows[0]["cue"] == "structural cue"
    assert rows[1]["task"] == "coding"


def test_repetition_and_similar_wording_are_separate():
    base = "Extract totals for every invoice in "
    calls = [example(base + city) for city in ("Paris", "London", "Paris")]
    rows, summary = analyze(calls, ["one", "one", "two"])
    assert [r["cluster"] for r in rows] == [1, 1, 1]
    assert [r["repeated"] for r in rows] == [False, False, True]
    # An unreliable label alone never makes work routable, and three repeats are too few to route by repetition.
    assert [r["automation_candidate"] for r in rows] == [False, False, False]
    rows, summary = analyze(calls, ["one", "one", "two"], {"1": "extraction", "2": "extraction", "3": "extraction"})
    assert [r["automation_candidate"] for r in rows] == [False, False, True]
    assert summary["clusters"] == [dict(task="extraction", requests=3, tokens=210, sessions=2, first_request=1)]
    assert "Paris" not in json.dumps(summary)
    assert rows[:2] == analyze(calls[:2], ["one", "one"], {"1": "extraction", "2": "extraction"})[0]


def test_complexity_guard_uses_constraints_and_prior_turns():
    a = example("Extract dates " + "x" * 5000)
    b = example("Extract dates and then reconcile differences")
    c = example("Translate my password")
    rows, summary = analyze([a, b, c], [1, 2, 3], {"1": "extraction"})
    assert rows[0]["routine"]
    assert rows[1]["task"] == "extraction" and not rows[1]["routine"]
    assert rows[2]["sensitive"] and not rows[2]["routine"]
    assert summary["difficulty"] == {"elevated": 1, "routine candidate": 1, "uncertain": 1}


def test_paired_sensitivity_and_overlap_exclude_conflicts():
    calls = []
    for i, (a, b) in enumerate([(True, True), (True, False), (False, True), (True, True)]):
        call = example(f"Classify {i}", truth="yes", output="yes" if a else "no")
        calls.append(call)
        calls.append(replace(call, model="other", output="yes" if b else "no", truth="yes" if i < 3 else "no"))
    calls.append(example("Classify 4", truth="yes", output="yes"))
    _, summary = analyze(calls, list(range(len(calls))))
    pair, = summary["comparisons"]
    assert summary["conflicting_targets"] == 1
    assert pair["a_labeled_inputs"] == 4 and pair["b_labeled_inputs"] == 3
    assert pair["matched_inputs"] == 3 and pair["a_higher"] == pair["b_higher"] == pair["ties"] == 1
    assert pair["gap_a_minus_b"] == 0 and pair["leave_one_out_gap"] == [-0.5, 0.5]


def _plain(text, sid=0, **kw):
    return Call("id", "model", "", text, (("user", text),), "out", 5, 5, None, "wf", None)


def test_detail_mode_only_adds_fields():
    calls = [_plain("Classify the sentiment of this review: fine"), _plain("Look at the attached screenshot and fix the failing tests across the repo")]
    base, _ = analyze(calls, [0, 1])
    rich, _ = analyze(calls, [0, 1], detail=True)
    for a, b in zip(base, rich):
        assert {k: v for k, v in b.items() if k in a} == a
        assert set(b) - set(a) == {"label_details", "model_suggestion", "follows_session_objective", "indicators"}
    assert not any("indicators" in row for row in base)


def test_detail_lists_label_cue_and_confidence(monkeypatch):
    import json
    from onism import advisor_lang
    raw = json.loads(advisor_lang.MODEL_PATH.read_text(encoding="utf-8"))
    raw.pop("suppressed", None)
    monkeypatch.setattr(advisor_lang, "_MODEL", advisor_lang.parse_model(raw))
    rows, _ = analyze([_plain("Write a function that parses dates")], [0], detail=True)
    for item in rows[0]["label_details"]:
        assert set(item) == {"label", "cue", "confidence"} and item["cue"] == "prompt" and item["confidence"] is None
    rows, _ = analyze([_plain("Find the value of x if 2x + 5 = 3")], [0], detail=True)
    assert rows[0]["cue"] == "task model" and 0.5 < rows[0]["label_details"][0]["confidence"] <= 1
    assert rows[0]["model_suggestion"]["label"] == rows[0]["task"]


def test_corrections_appear_in_detail():
    rows, _ = analyze([_plain("Write a poem")], [0], {"1": "conversation"}, detail=True)
    assert rows[0]["label_details"] == [dict(label="conversation", cue="manual correction", confidence=None)]


def test_session_objective_flag():
    calls = [_plain("Summarize this report"), _plain("Translate it into German"), _plain("Summarize the second one")]
    rows, _ = analyze(calls, [7, 7, 7], detail=True)
    assert [r["follows_session_objective"] for r in rows] == [True, False, True]


def test_indicators_are_explainable_and_conservative():
    simple, hard, media = analyze([
        _plain("Classify the sentiment of this review: fine"),
        _plain("First, find the root cause across the repo. Then fix it step by step and run the tests until they pass.\n1. a\n2. b\n3. c"),
        _plain("Extract the total from the attached invoice image"),
    ], [0, 1, 2], detail=True)[0]
    assert simple["indicators"]["small_model_suitability"]["level"] == "plausible"
    assert simple["indicators"]["modality_requirement"]["level"] == "text"
    assert hard["indicators"]["complexity"]["level"] in ("medium", "high") and hard["indicators"]["complexity"]["signals"]
    assert hard["indicators"]["small_model_suitability"]["level"] != "plausible"
    assert media["indicators"]["modality_requirement"]["level"] == "needs image or file"
    assert media["indicators"]["small_model_suitability"]["level"] == "unlikely"
    for row in (simple, hard, media):
        for name, value in row["indicators"].items():
            assert "level" in value and "signals" in value, name


def test_labels_file_corrects_categories_end_to_end(tmp_path):
    import json
    from onism import cli
    data = tmp_path / "h.jsonl"
    data.write_text("".join(json.dumps(dict(id=str(i), prompt=f"Please look at item {i}", output="ok", model="gpt-4o",
                    usage=dict(prompt_tokens=100, completion_tokens=10))) + "\n" for i in range(3)))
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"1": "extraction", "2": "bogus"}))
    assert cli.main(["analyze", str(data), "--labels", str(labels), "--out", str(tmp_path / "bad"), "--monthly", "5"]) != 0
    labels.write_text(json.dumps({"overrides": {"1": "extraction"}}))
    assert cli.main(["analyze", str(data), "--labels", str(labels), "--out", str(tmp_path / "ok"), "--monthly", "5", "--explain-labels"]) == 0
    rows = json.loads((tmp_path / "ok" / "report.json").read_text())["tasks"]["requests"]
    assert rows[0]["task"] == "extraction" and rows[0]["cue"] == "manual correction" and rows[0]["label_details"]


def _task(text):
    from onism.logs import Call
    from onism import advisor_tasks
    return advisor_tasks._signals(Call(call_id="1", model="m", system="", prompt=text, messages=(("user", text),), output="",
                                       input_tokens=0, output_tokens=0, timestamp=0., workflow="chat", accepted=None), None)["task"]


def test_words_that_also_mean_something_else_do_not_make_a_coding_math_or_analysis_label():
    # Fixed on 2026-12-17 from counts on hand-labeled real prompts (WildChat) and checked on WildBench v2.
    assert _task("Write a script for a short film about two old friends meeting again") != "coding"
    assert _task("How would my cat react to a new puppy in the house?") != "coding"
    assert _task("Which computer is best for video editing on a budget?") != "math"
    assert _task("My wallpaper is 1920x1080, from 2020-2023 I used a smaller one") != "math"
    assert _task("I excel at swimming, give me a weekly plan") != "analysis"


def test_the_same_words_in_their_technical_sense_still_label_the_task():
    assert _task("Write a python script that renames every file in a folder") == "coding"
    assert _task("Build a React component for a login form") == "coding"
    assert _task("Calculate 12 * 7 and then 3 + 4") == "math"
    assert _task("Make a chart in Excel of my monthly sales") == "analysis"


def test_sensitive_check_of_a_long_session_is_linear():
    """Each call of an agent session carries every earlier message; the sensitive-text check runs once per distinct text."""
    from onism.advisor_tasks import _risky
    _risky.cache_clear()
    history = [("user", f"step {i} output " * 50) for i in range(300)]
    for n in range(1, len(history) + 1):
        any(_risky(text) for _, text in history[:n])
    assert _risky.cache_info().misses == len(history)


def test_named_secret_prefilter_keeps_every_match():
    from onism import sensitive
    texts = ["db_password = 'Xk9!pq2Lm7'", "PASSWD: Zq8mT3vLp9", "my_api_key=AbC123xyz789QwErTy456",
             "\u017fecret_value = aB3dE5gH7jK9mN1pQ3", "ACCESS_KEY: aB3dE5gH7jK9mN1pQ3sT5", "plain text"]
    required = dict(sensitive._REQUIRES)
    try:
        sensitive._REQUIRES.clear()
        unfiltered = [sensitive._matches(t) for t in texts]
    finally:
        sensitive._REQUIRES.update(required)
    assert [sensitive._matches(t) for t in texts] == unfiltered
    assert unfiltered[0] == ["named secret"] and unfiltered[-1] == []


def test_named_secret_prefilter_keeps_matches_with_look_alike_letters():
    """Case-insensitive matching treats four non-ASCII letters as ASCII ones (dotted and dotless i, long s, Kelvin sign).
    Each, at every position of every word the prefilter needs, must still match as it did without the prefilter."""
    from onism import sensitive
    alike = {"i": ("\u0130", "\u0131"), "s": ("\u017f",), "k": ("\u212a",)}
    words = {w for ws in sensitive._REQUIRES.values() for w in ws} | {"password", "passwd", "private_key", "api_key"}
    texts = []
    for word in sorted(words):
        for at, letter in enumerate(word):
            for other in alike.get(letter, ()):
                name = (word[:at] + other + word[at + 1:]).upper()
                texts += [f"{name}_X=aB3dE5gH7jK9mN1pQ3sT5", f"db_{name} = 'Xk9!pq2Lm7'"]
    required = dict(sensitive._REQUIRES)
    try:
        sensitive._REQUIRES.clear()
        unfiltered = [sensitive._matches(t) for t in texts]
    finally:
        sensitive._REQUIRES.update(required)
    assert texts and [sensitive._matches(t) for t in texts] == unfiltered
    assert sensitive._matches("CREDENT\u0130AL_X=aB3dE5gH7jK9mN1pQ3sT5") == ["named secret"]


def test_secret_prefilter_needs_only_text_its_pattern_spells_out():
    """Each literal a pattern is skipped without is spelled in that pattern, and the pattern does not ignore case."""
    import re
    from onism import sensitive
    assert len(sensitive._LITERALS) == len(sensitive.PATTERNS)
    for (_, pattern, _, _), literals in zip(sensitive.PATTERNS, sensitive._LITERALS):
        if literals:
            assert not pattern.flags & re.I and "(?i)" not in pattern.pattern
            source = re.sub(r"\\(.)", r"\1", pattern.pattern)
            assert all(literal in source for literal in literals), pattern.pattern


def test_secret_prefilter_keeps_every_match():
    import random
    from onism import sensitive
    from tests.test_secret_scan import QUIET, SHAPES
    texts = [text for text, _ in SHAPES] + [q if isinstance(q, str) else q[0] for q in QUIET]
    rnd = random.Random(3)
    texts += ["".join(rnd.choice(texts)[i:i + 30] for i in range(0, 90, 30)) for _ in range(300)]
    texts += [f"see {t} and {rnd.choice(texts)}" for t in texts[:60]]
    needs = dict(sensitive._NEEDS)
    try:
        sensitive._NEEDS.clear()
        unfiltered = [sensitive._matches(t) for t in texts]
    finally:
        sensitive._NEEDS.update(needs)
    assert [sensitive._matches(t) for t in texts] == unfiltered
    assert sum(map(bool, unfiltered)) >= len(SHAPES)


def test_cues_match_lower_cased_text_as_they_did_ignoring_case():
    """Ignoring case and mapping dotless i and long s match the same characters, for every character the cues spell and every
    character lower-cased text can hold, at the same positions; and on whole texts the labels and positions are unchanged."""
    import random
    import re
    from onism import advisor_lang
    sources = list(advisor_lang._SPELLED.values())
    bare = "".join(re.sub(r"\\.", "", source) for source in sources)
    assert not re.search(r"[A-Z]", bare)
    assert not re.search(r"\[\^?[^\]]*[A-Za-z]-[A-Za-z]", "".join(sources)) and not re.search(r"\[\^[^\]]*[A-Za-z]", bare)
    lowered = "".join(chr(c).lower() for c in range(0x110000) if not 0xD800 <= c < 0xE000)
    mapped = lowered.translate(advisor_lang._UNCASED)
    assert len(mapped) == len(lowered)
    atoms = {re.escape(ch) for ch in set("".join(sources))} | {r"\w", r"\d", r"\s", r"\S", ".", r"\b"}
    for atom in atoms:
        assert ([m.start() for m in re.finditer(atom, lowered, re.I)] == [m.start() for m in re.finditer(atom, mapped)]), atom
    rnd = random.Random(5)
    words = sorted({w for s in sources for w in re.findall(r"[a-z][a-z' -]{2,}", s)})
    odd = ["\u0130", "\u0131", "\u017f", "\u212a", "I", "S", "K", "\u0307", "-", "_", "1", "?", "\n", " ", "("]
    texts = []
    for _ in range(3000):
        text = " ".join(rnd.choice(words) if rnd.random() < .6 else rnd.choice(odd) for _ in range(rnd.randint(1, 25)))
        for a, b in (("i", "\u0131"), ("I", "\u0130"), ("s", "\u017f"), ("k", "\u212a")):
            if rnd.random() < .2:
                text = text.replace(a, b)
        texts.append(text.upper() if rnd.random() < .4 else text)

    def ignoring_case(text):
        folded = advisor_lang.fold_text(text)
        return {label: m.start() for label, rule in advisor_lang.cues().items() if (m := rule.search(folded))}

    assert [advisor_lang.folded_matches(t) for t in texts] == [ignoring_case(t) for t in texts]
    assert sum(map(bool, map(ignoring_case, texts))) > 1500


@pytest.mark.parametrize("text,wrong,right", [
    ("As a prompt generator you will create image prompts for the AI to visualize. Concept: a lighthouse", "analysis", None),
    ("Visualize the sales data by month", None, "analysis"),
    ("Write a product title, no html or formatting, only plain text", "coding", None),
    ("Write an html page with a contact form", None, "coding"),
    ("Giant pandas primarily eat bamboo. Write a paragraph about them", "coding", None),
    ("Group the rows by country using pandas", None, "coding"),
    ("Her coordination fails and the waves crash on the shore. Continue the story", "debugging", None),
    ("My build fails to compile after the upgrade", None, "debugging"),
    ("She walks to the cafe each day and the schedule never changes. Write the next scene", "automation", None),
    ("Write a script to back up my photos folder every night", None, "automation"),
    ("I collected the blue goo for research. Continue the scene", "research", None),
    ("Find peer-reviewed sources on sleep and memory", None, "research"),
    ("I want to create a process that randomly generates terrain", "agent", None),
    ("Review the provided character profiles and suggest improvements", "code review", None),
    ("What's the formula for the area of a square?", "document processing", None),
    ("Which of the following defines an array in programming?", "classification", None),
    ("Which of these are mammals: dog, shark, bat, eel", None, "classification"),
])
def test_cues_found_wrong_on_ai_labeled_real_prompts(text, wrong, right):
    # Found on 2026-12-17 on the tuning half of an AI-labeled WildChat sample (bench/labels); checked on its held-out half.
    task = _task(text)
    assert task != wrong if wrong else task == right


@pytest.mark.parametrize("text", [
    "As a prompt generator for an image AI, I will give you a concept and you will describe it in detail",
    "Generate an etsy title for an artwork that can go on mugs and shirts, within 140 characters",
    "Make an article on a defunct progressive school in Manhattan",
    "Fanfic: two rivals meet at a tournament. part 1",
    "(In the school clubroom...) Natsuki: \u201cYou're late.\u201d Yuri: (sitting down) \u201cSorry, the bus was slow.\u201d",
])
def test_writing_cues_that_only_suggest_a_label(text):
    # Added on 2026-12-17 for writing requests that had no label, found on the AI-labeled WildChat sample (bench/labels).
    from onism.logs import Call
    from onism import advisor_tasks
    row = advisor_tasks._signals(Call(call_id="1", model="m", system="", prompt=text, messages=(("user", text),), output="",
                                      input_tokens=0, output_tokens=0, timestamp=0., workflow="chat", accepted=None), None)
    assert (row["task"], row["cue"], row["routine"]) == ("writing", "indirect cue", False)
    assert "review label" in row["reason"]


def test_a_json_record_is_not_read_as_a_script():
    assert _task('{"Name": "a", "Role": "b"} parse this') != "writing"
