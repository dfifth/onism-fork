"""An answer that says "run your own model" from public tests always comes with the check that measures it first."""
from onism import advisor, advisor_report, advisor_next
from tests.test_advisor_decide import build_session, decide


def report_of(workflows):
    return dict(own_or_frontier=dict(workflows=workflows, summary="", frontier_reference="", basis=""), answer="")


def test_an_unmeasured_own_verdict_carries_the_check_that_would_measure_it():
    w = decide(build_session(), cost=300.)[0]
    assert w["verdict"].startswith("own") and not w["plain"].get("measured")
    v = w["verify"]
    model = w["tasks"][v["task"]]
    assert v["model"] == model and v["bar"] == 0.9
    assert v["command"].startswith("onism check-quality LOGS --candidate ") and f"--catalog-id {model}" in v["command"]
    assert v["then"] == "onism analyze LOGS --validation quality/validation.json"
    assert "keep your current model for them" in v["flips"]


def test_the_plain_answer_puts_the_check_right_after_how_sure():
    w = decide(build_session(), cost=300.)[0]
    lines = advisor_report.plain_summary(report_of([w]))
    text = "\n".join(lines)
    assert "Before you switch, check it on your own requests" in text
    head = text.index("Before you switch")
    assert head < text.index("Why:") and text.index("How sure:") < head
    command = next(x for x in lines if x.lstrip().startswith("onism check-quality"))
    assert command == "      " + w["verify"]["command"]                      # printed whole, so it runs when pasted


def test_the_terminal_copy_names_the_folder_just_analyzed():
    w = decide(build_session(), cost=300.)[0]
    shown = advisor.with_paths(report_of([w]), ["my logs"])
    v = shown["own_or_frontier"]["workflows"][0]["verify"]
    assert v["command"].startswith("onism check-quality 'my logs' --candidate") and v["then"].startswith("onism analyze 'my logs' ")
    assert w["verify"]["command"].startswith("onism check-quality LOGS")    # the saved report keeps the placeholder


def test_a_measured_or_frontier_verdict_asks_for_no_check():
    w = decide(build_session(), cost=300.)[0]
    measured = dict(w, plain=dict(w["plain"], measured=True))
    measured.pop("verify")
    from onism.advisor_decide import _verify
    assert _verify(None, measured, {}) is None
    assert _verify(None, dict(w, verdict="frontier"), {}) is None
    assert "Before you switch" not in "\n".join(advisor_report.plain_summary(report_of([measured])))


def test_onism_next_lists_the_check_for_a_switch_too():
    w = decide(build_session(), cost=300.)[0]
    text = "\n".join(advisor_next.lines(report_of([w])))
    assert "Before you switch" in text and w["verify"]["command"] in text


def test_a_model_that_needs_another_machine_is_checked_there():
    w = decide(build_session(), cost=300.)[0]
    assert w["verdict"] == "own (rent a machine)" and w["verify"]["where"] == "rent"
    text = " ".join(" ".join(advisor_report.plain_summary(report_of([w]))).split())
    assert "does not fit this computer: run these on a rented machine that holds it" in text
    assert "run the model on this computer" not in text
