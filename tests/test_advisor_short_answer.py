"""The first answer stays short: one line for the machine and one for speed. --details keeps every figure."""
from onism import advisor_report, advisor_speed
from tests.test_advisor_decide import build_session, decide
from tests.test_advisor_verify import report_of


def answer(w):
    return " ".join(" ".join(advisor_report.plain_summary(report_of([w]))).split())


def test_the_first_answer_names_the_cheapest_machine_and_the_wait_but_not_every_option():
    w = decide(build_session(), cost=300.)[0]
    text = answer(w)
    assert "The cheapest machine that holds it costs about $0.27 a month, renting" in text
    assert "Buy a PC with" not in text and "Rent one RTX A5000" not in text                  # the options are under --details
    assert "tokens a second" not in text                                                   # so is the full speed estimate
    assert "On RTX A5000, a typical request of yours would take about 14–16 seconds" in text
    assert any(r.startswith("  Rent ") for r in w["reasons"]) and any("tokens a second" in r for r in w["reasons"])


def test_the_short_speed_line_follows_the_estimate():
    est = dict(device="GPU X", seconds=(3., 2.), pace=10., cached=True)   # (slow end, fast end)
    assert advisor_speed.short_words(None) == []
    assert advisor_speed.short_words(est) == ["On GPU X, a typical request of yours would take about 2.0–3.0 seconds, inside the "
                                              "10 seconds between your requests now."]


def test_training_directions_not_worth_trying_stay_out_of_the_first_answer():
    d = dict(workflows=[dict(workflow="w", training=[
        dict(direction="a", title="A small model", verdict="not yet", why=["too few"]),
        dict(direction="b", title="A helper", verdict="worth trying", why=["many"])])])
    short = " ".join(advisor_report.training_lines(d))
    assert "A helper: WORTH TRYING." in short and "A small model" not in short
    every = " ".join(advisor_report.training_lines(d, only_worth_trying=False))
    assert "A small model: NOT YET." in every and "A helper: WORTH TRYING." in every


def test_an_answer_a_check_decided_does_not_call_itself_a_best_guess():
    from onism import advisor_demo
    text = " ".join(" ".join(advisor_report.plain_summary(advisor_demo.example_report(3))).split())
    assert "A quality check on your own extraction requests decided it" in text
    assert "Measured on your own extraction requests. The rest is a best guess" in text
    assert "not a measured result" not in text
