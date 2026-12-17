"""The graders: what passes, what fails, and what is an error in the reference rather than a failure of the candidate."""

import pytest

from onism import grade
from onism.errors import ConfigError, ReplayError


def g(spec, output, reference):
    return grade.grade(spec, output, reference)


def test_json_equal_does_not_let_true_equal_one_at_any_depth():
    assert g("json_equal", '{"a": 1}', '{"a": 1.0}')
    assert not g("json_equal", '{"a": true}', '{"a": 1}')
    assert not g("json_equal", '{"a": [1, false]}', '{"a": [1, 0]}')
    assert g("json_equal", '{"a": [1, {"b": true}]}', '{"a": [1, {"b": true}]}')
    assert not g("json_equal", '{"a": 1, "b": 2}', '{"a": 1}')
    assert g("json_equal", "[1, 2, 3]", "[1, 2, 3]")
    assert not g("json_equal", "[1, 2]", "[1, 2, 3]") and not g("json_equal", "[1, 2, 3]", "[1, 2]")   # a list is not equal to a prefix of it
    assert not g("json_equal", '{"a": [1]}', '{"a": [1, 2]}')


def test_a_reference_that_is_not_json_is_an_error_not_a_failure():
    with pytest.raises(ReplayError, match="reference output is not valid JSON"):
        g("json_equal", '{"a": 1}', "plain text")
    assert not g("json_equal", "plain text", '{"a": 1}')


FIELDS = {"type": "json_fields", "fields": ["vendor", "total", "meta.currency"]}


def test_json_fields_compares_only_the_listed_fields():
    ref = '{"vendor": "acme", "total": 10.5, "meta": {"currency": "EUR", "note": "x"}, "extra": 1}'
    assert g(FIELDS, '{"total": 10.5, "vendor": "acme", "meta": {"currency": "EUR"}}', ref)
    assert not g(FIELDS, '{"total": 10.6, "vendor": "acme", "meta": {"currency": "EUR"}}', ref)
    assert not g(FIELDS, '{"vendor": "acme", "total": 10.5}', ref)                   # a listed field is missing
    assert not g(FIELDS, "not json", ref)
    with pytest.raises(ReplayError, match="no field 'meta.currency'"):
        g(FIELDS, ref, '{"vendor": "acme", "total": 1}')


def test_number_close_uses_both_tolerances_and_refuses_what_is_not_a_finite_number():
    spec = {"type": "number_close", "rel_tol": 0.01, "abs_tol": 0.5}
    assert g(spec, "100.9", "100") and not g(spec, "102", "100")
    assert g(spec, "0.4", "0") and not g(spec, "0.6", "0")                              # absolute tolerance near zero
    assert not g(spec, "about 100", "100") and not g(spec, "nan", "100") and not g(spec, "inf", "100")
    with pytest.raises(ReplayError, match="reference output is not a number"):
        g(spec, "5", "five")
    with pytest.raises(ReplayError):
        g(spec, "5", "nan")


def test_regex_extract_compares_the_captured_text():
    spec = {"type": "regex_extract", "pattern": r"(?i)answer:\s*(\w+)", "group": 1}
    assert g(spec, "I think... Answer: Blue, final", "answer: blue")
    assert not g(spec, "answer: red", "answer: blue")
    assert not g(spec, "no marker here", "answer: blue")
    with pytest.raises(ReplayError, match="does not match the reference"):
        g(spec, "answer: blue", "no marker here")


@pytest.mark.parametrize(
    "spec,fragment",
    [
        ("vibes", "unknown grader 'vibes'"),
        ({"type": "exact", "fields": ["a"]}, "does not take"),
        ({"type": "json_fields"}, "needs 'fields'"),
        ({"type": "json_fields", "fields": []}, "non-empty list"),
        ({"type": "number_close", "rel_tol": 0.1}, "needs 'abs_tol'"),
        ({"type": "number_close", "rel_tol": -1, "abs_tol": 0}, ">= 0"),
        ({"type": "number_close", "rel_tol": True, "abs_tol": 0}, ">= 0"),
        ({"type": "regex_extract", "pattern": "(", "group": 0}, "regular expression"),
        ({"type": "regex_extract", "pattern": "(a)", "group": 2}, "0 to 1"),
        ({"type": "regex_extract", "pattern": "a"}, "needs 'group'"),
        (5, "grader name or an object"),
    ],
)
def test_a_grader_that_cannot_work_is_refused_with_its_reason(spec, fragment):
    with pytest.raises(ConfigError, match=fragment):
        grade.normalize_spec(spec)


def test_the_judge_is_not_graded_here():
    with pytest.raises(ConfigError, match="judge decides through a model"):
        g("judge", "a", "a")


def test_per_workflow_graders_override_the_default_and_are_checked(settings):
    settings["replay"]["workflow_graders"] = {"invoice-extraction": FIELDS}
    assert grade.grader_of(settings, "ticket-triage") == {"type": "exact"}
    assert grade.grader_of(settings, "invoice-extraction") == FIELDS
    settings["replay"]["workflow_graders"] = {"x": {"type": "number_close"}}
    with pytest.raises(ConfigError, match="replay.workflow_graders.x"):
        grade.grader_of(settings, "x")
    settings["replay"]["workflow_graders"] = ["x"]
    with pytest.raises(ConfigError, match="object of workflow name"):
        grade.graders_for(settings)
