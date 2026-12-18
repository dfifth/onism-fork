"""Which hand-set bars an answer rests on. Invented decisions and figures only."""
from onism import advisor_bars, advisor_decide, advisor_offload, advisor_report, advisor_sensitivity as S
from tests.test_advisor_decide import build_session, decide
from tests.test_advisor_verify import report_of


def fake(base_verdict="own", name="w"):
    """A decision that flips to frontier when the quality bar for most work drops under 0.08."""
    def run():
        return dict(workflows=[dict(workflow=name, verdict=base_verdict if advisor_bars.GAP >= 0.08 else "frontier")])
    return run


def test_a_move_that_changes_the_verdict_is_reported_with_both_values():
    out = S.check(fake(), fake()())
    assert out["unchecked"] == [] and set(out["checked"]) == set(S.MOVES)
    assert out["flips"] == [dict(bar="GAP", workflow="w", value=0.05, now=0.10, verdict="own", becomes="frontier",
                                 words=S.MOVES["GAP"][2])]
    text = S.lines(out, "w")[0]
    assert text.startswith("It rests on rules of thumb that, moved one step, change it: the quality bar for most work "
                           "(10% below what you use now): at 5% it would be frontier.")


def test_every_bar_comes_back_whatever_happens():
    before = {m.__name__: getattr(m, "GAP", None) for m in S.MODULES}

    def broken():
        if advisor_bars.GAP != 0.10:
            raise RuntimeError("boom")
        return dict(workflows=[dict(workflow="w", verdict="own")])
    try:
        S.check(broken, broken())
    except RuntimeError:
        pass
    assert {m.__name__: getattr(m, "GAP", None) for m in S.MODULES} == before
    assert advisor_decide.GAP == advisor_bars.GAP == 0.10 and advisor_offload.GAP == 0.10


def test_a_rerun_that_disagrees_with_the_answer_reports_nothing():
    assert S.check(fake("frontier"), fake("own")()) is None
    assert S.lines(None, "w") == []


def test_a_long_check_stops_and_says_what_it_did_not_check(monkeypatch):
    monkeypatch.setattr(S, "MAX_SECONDS", 40)
    ticks = iter(range(0, 1000, 15))
    out = S.check(fake(), fake()(), clock=lambda: next(ticks))
    assert out["checked"] and out["unchecked"] and out["checked"] + out["unchecked"] == list(S.MOVES)
    assert S.lines(dict(out, flips=[]), "w") == []          # no claim of robustness from a partial check


def test_the_real_decision_reads_the_moved_bar(monkeypatch):
    s = build_session()
    base = dict(workflows=decide(s, cost=300.))
    assert base["workflows"][0]["verdict"].startswith("own")
    monkeypatch.setattr(S, "MOVES", {"GAP": (0.001, 0.5, S.MOVES["GAP"][2])})   # no open model is within a tenth of a point
    out = S.check(lambda: dict(workflows=decide(s, cost=300.)), base)
    assert [(f["bar"], f["value"], f["verdict"]) for f in out["flips"]] == [("GAP", 0.001, "own")]
    assert advisor_decide.GAP == 0.10


def test_the_plain_answer_says_which_bars_it_rests_on():
    w = decide(build_session(), cost=300.)[0]
    run = fake(name=w["workflow"])
    report = dict(report_of([w]), sensitivity=S.check(run, run()))
    text = " ".join(" ".join(advisor_report.plain_summary(report)).split())
    assert "It rests on rules of thumb that, moved one step, change it" in text
    assert text.index("How sure:") < text.index("It rests on") < text.index("Before you switch")
