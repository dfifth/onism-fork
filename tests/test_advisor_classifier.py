import json
from dataclasses import replace

import pytest

from onism import advisor_lang
from onism.advisor_tasks import _LABELS, analyze
from onism.logs import Call


def call(text):
    return Call("id", "model", "", text, (("user", text),), "out", 5, 5, None, "wf", None)


def task(text, **kw):
    return analyze([call(text)], [0], **kw)[0][0]


@pytest.fixture
def rules_only():
    saved = advisor_lang._MODEL
    advisor_lang._MODEL = {}
    yield
    advisor_lang._MODEL = saved


@pytest.mark.parametrize("text,label", [
    ("Write a function that parses dates", "coding"),
    ("My script doesn't work and throws an error", "debugging"),
    ("Make this code more readable", "refactoring"),
    ("Design a scalable pipeline for events", "architecture"),
    ("Please review my pull request", "code review"),
    ("Find papers on retrieval with sources", "research"),
    ("Translate this paragraph into Spanish", "translation"),
    ("Give me a brief summary of this report", "summarization"),
    ("Return the result as JSON", "extraction"),
    ("Is this message spam or not", "classification"),
    ("Make this email sound more professional", "editing"),
    ("Write me a short story about a robot", "writing"),
])
def test_english_cues(text, label):
    assert label in task(text)["labels"]


def test_ticket_mentioning_a_bug_is_not_debugging():
    assert task("Ticket 287: customer writes about bug number 732.")["task"] != "debugging"


def test_pasted_material_does_not_set_the_task():
    middle = "filler " * 200 + "a poem, a story and an essay about translation " + "filler " * 200
    assert task("Summarize the following passage.\n\n" + middle + "\nThanks")["task"] == "summarization"
    assert task("Hello there\n\n" + middle + "\nThanks")["task"] not in ("writing", "translation")


def test_weak_cues_need_review():
    for text, label in [("Hello, how are you?", "conversation"), ("Extract from this PDF", "extraction")]:
        assert label in task(text)["labels"]
    row = task("Hello")
    assert row["task"] == "conversation" and not row["routine"] and row["cue"] in ("indirect cue", "task model")
    assert task("what's your name")["task"] == "conversation"
    assert "document processing" in task("Check this scanned form")["labels"]


def test_label_set_is_extended_not_changed():
    old = {"agent", "debugging", "code review", "refactoring", "architecture", "code completion", "research",
           "math", "analysis", "classification", "extraction", "translation", "summarization", "editing",
           "documentation", "writing", "explanation", "automation", "coding", "tool use", "question", "unknown"}
    assert old <= _LABELS and {"conversation", "document processing"} <= _LABELS
    row = task("Which of these are mammals: dog, shark, bat, eel", )
    assert row["task"] == "classification"
    rows, _ = analyze([call("Write a poem")], [0], {"1": "conversation"})
    assert rows[0]["task"] == "conversation" and rows[0]["cue"] == "manual correction"


def test_model_shape_and_size():
    params = advisor_lang.model()
    assert params and params["default"] == "other"
    targets = {"classification", "extraction", "summarization", "writing", "coding", "code completion", "debugging",
               "refactoring", "math", "analysis", "research", "tool use", "agent", "conversation"}
    assert set(params["thresholds"]) == targets and set(params["labels"]) == targets | {"other"}
    assert advisor_lang.MODEL_PATH.stat().st_size < 400_000
    raw = json.loads(advisor_lang.MODEL_PATH.read_text(encoding="utf-8"))
    assert len(raw["weights"]) < 20_000 and all(len(v) == len(raw["labels"]) for v in raw["weights"].values())
    # A label whose validation precision never reached the target is never proposed.
    for label, stats in raw["validation"].items():
        assert (raw["thresholds"][label] > 1) == bool(stats.get("never_proposed")), label
        assert stats.get("validation_precision", 1) >= raw["meta"]["hyper"]["precision"]


@pytest.fixture
def unsuppressed():
    """Exercise the bundled model before the natural-prompt policy suppresses labels."""
    raw = json.loads(advisor_lang.MODEL_PATH.read_text(encoding="utf-8"))
    raw.pop("suppressed", None)
    saved = advisor_lang._MODEL
    advisor_lang._MODEL = advisor_lang.parse_model(raw)
    yield
    advisor_lang._MODEL = saved


@pytest.mark.parametrize("text,label", [
    ("If $x^2 - 5x + 6 = 0$, what is the sum of all possible values of $x$?", "math"),
    ("Could you tell me the current weather conditions in Naples, Florida?", None),
    ("Are there any studies that explore contrastive learning for sentence embeddings?", "research"),
    ("How many unique passenger classes are present in the dataset?", "analysis"),
])
def test_model_proposes_new_labels_as_review_only(rules_only, unsuppressed, text, label):
    row = task(text)
    if label:
        assert row["task"] == label and row["cue"] in ("task model", "prompt")
    if row["cue"] == "task model":
        assert not row["routine"] and "review label" in row["reason"]


def test_model_labels_are_reviewed_suggestions_and_can_be_disabled(rules_only, unsuppressed):
    text = "Find the value of x if 2x + 5 = 3"
    shipped = advisor_lang._MODEL
    advisor_lang._MODEL = {}
    off = task(text)
    advisor_lang._MODEL = shipped
    on = task(text)
    assert on["task"] == "math" and on["cue"] == "task model" and not on["routine"]
    assert "review label" in on["reason"]
    assert off["cue"] != "task model"


def test_model_abstains_on_unrelated_text():
    for text in ["", "zzzz qqqq"]:
        assert advisor_lang.predict(text) is None


def test_model_never_overrides_an_explicit_rule():
    assert task("Debug this failing test: which of these fails")["task"] == "debugging"


def test_scores_are_probabilities_and_bounded_work():
    probs = advisor_lang.scores("Classify these items: a, b, c " * 500)
    assert abs(sum(probs.values()) - 1) < 1e-9
    assert len(advisor_lang.features("x " * 100000)) < 120


def test_fold_text_only_lowercases():
    assert advisor_lang.fold_text("Hello WORLD") == "hello world"


def test_model_json_is_missing_safe(monkeypatch, tmp_path):
    monkeypatch.setattr(advisor_lang, "MODEL_PATH", tmp_path / "none.json")
    monkeypatch.setattr(advisor_lang, "_MODEL", None)
    assert advisor_lang.model() == {} and advisor_lang.predict("Classify") is None
    monkeypatch.setattr(advisor_lang, "_MODEL", None)








def test_model_choice_by_environment(monkeypatch):
    monkeypatch.setattr(advisor_lang, "_MODEL", None)
    default = advisor_lang.model()
    assert default["meta"]["license_profile"].startswith("permissive only")
    assert default["meta"]["inputs"]["dolly"] is None
    assert not {"dolly", "arc", "codeinst", "glaive"} & set(default["meta"]["by_source"])
    allowed = {"MIT", "Apache-2.0", "CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"}
    assert set(default["meta"]["source_licenses"].values()) <= allowed
    monkeypatch.setattr(advisor_lang, "_MODEL", None)
    monkeypatch.setenv("ONISM_TASK_MODEL", "sharealike")
    assert advisor_lang.model() == {}
    assert not advisor_lang.MODEL_PATH.with_name("advisor-task-model-sharealike.json").exists()
    monkeypatch.setattr(advisor_lang, "_MODEL", None)
    monkeypatch.setenv("ONISM_TASK_MODEL", "off")
    assert advisor_lang.model() == {} and advisor_lang.predict("Write a poem about the sea") is None
    monkeypatch.setattr(advisor_lang, "_MODEL", None)


