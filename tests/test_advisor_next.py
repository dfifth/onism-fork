"""Every "measure first" names what would settle it: the public score that is missing and the result that would flip it,
plus an optional test on your own requests whose result really flips it. `onism next` prints that from a report and runs
nothing. Invented models, scores and sessions only."""
import json
import socket
from pathlib import Path

import pytest

from onism import advisor_decide as D, advisor_next, advisor_report, cli
from tests.test_advisor_decide import GPU, SCORES, SNAPSHOT, call, offload, off_table, rows_for, table, tool_session

ROOT = Path(__file__).resolve().parents[1]
TINY = dict(SNAPSHOT, hosted=SNAPSHOT["hosted"] + [dict(id="open/tiny-4b", open_weight=True, context=32_000)])


def extraction(p=None, tab=None):
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    rows = rows_for(calls, task="extraction", routine=True, repeated=True)
    tab = tab or table(dict(SCORES, **{"open/tiny-4b": .70}), incumbent=None)
    return D.decide(calls, [f"s{i}" for i in range(30)], rows, TINY, tab, p or {}, 30, {"quick question": dict(cost=50.)},
                    hw=GPU)["workflows"][0]


def test_a_routine_task_without_a_fair_reference_names_the_missing_score_and_the_flip():
    w = extraction()
    assert w["verdict"] == "measure first"
    item, = w["deciding"]
    assert item["about"] == "extraction" and "no public score for m on Bench b8" in item["missing"]
    assert "move to your own model" in item["public"]
    assert item["test"]["model"] == "open/tiny-4b" and "--catalog-id open/tiny-4b" in item["test"]["command"]
    assert "95% lower bound" in item["test"]["flips"] and "stay on the frontier" in item["test"]["flips"]


def test_the_test_it_names_really_flips_the_answer_both_ways():
    good = dict(outcomes=[dict(task="extraction", model="open/tiny-4b", route="local", successes=196, total=200, lower=.95)])
    w = extraction(good)
    assert w["verdict"].split(" (")[0] in ("own", "split") and not w["deciding"]
    bad = dict(outcomes=[dict(task="extraction", model="open/tiny-4b", route="local", successes=100, total=200, lower=.44)])
    w = extraction(bad)
    assert w["verdict"] == "frontier" and not w["deciding"]   # a failed check settles it: nothing is left to measure


def test_a_stricter_public_bar_settles_what_no_fair_one_could():
    """No score for your model and too few peers priced like it: if an open model is within the bar of the best closed model
    of its time, it is within the bar of yours too, so the task is decided without a test."""
    extra = [dict(m=f"lab/closed-{k}", b="b8", v=.74) for k in range(3)]
    snap = dict(TINY, hosted=TINY["hosted"] + [dict(id=f"lab/closed-{k}", open_weight=False, context=200_000,
                                                    released="2026-06-01") for k in range(3)])
    tab = table(dict(SCORES, **{"open/tiny-4b": .70}), incumbent=None, extra=extra)
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    rows = rows_for(calls, task="extraction", routine=True, repeated=True)
    # Your model costs $2 per million output tokens; the scored closed models cost $30, far outside the price band.
    priced = {"m": dict(input=.5, output=2.), **{f"lab/closed-{k}": dict(input=10., output=30.) for k in range(3)}}
    decide = lambda t: D.decide(calls, [f"s{i}" for i in range(30)], rows, snap, t, {}, 30, {"quick question": dict(cost=50.)},
                                catalog=priced, hw=GPU)["workflows"][0]
    w = decide(tab)
    assert w["verdict"].split(" (")[0] in ("own", "split") and not w["deciding"]
    assert any("the best closed model released within a year of m" in r for r in w["reasons"])
    # Failing the stricter bar decides nothing: it stays open, and the answer says how far the closest model is.
    harder = table(dict(SCORES, **{"open/tiny-4b": .50}), incumbent=None, extra=[dict(m=f"lab/closed-{k}", b="b8", v=.99) for k in range(3)])
    w = decide(harder)
    assert w["verdict"] == "measure first" and w["deciding"]
    assert any("that stricter bar cannot rule it out" in r for r in w["reasons"])


def test_an_owned_helper_without_public_vouching_names_the_compaction_score_and_the_flip():
    w = offload(tool_session(), off_table(with_tools=False))
    assert w["verdict"] == "measure first"
    item, = w["deciding"]
    assert item["about"] == "helper" and item["flips_to"] == "hybrid" and "check-helper" in item["test"]["command"]
    assert f"at least {D.KEEP_MIN:.0%} of the key facts" in item["test"]["flips"]


def helper_check(kept):
    return dict(kind="onism-helper-check", version=1, helper="small:8b", local=True, simulated=False, samples=20,
                report_share=dict(median=.1, p90=.2), facts_kept=kept, by_kind={})


def test_a_measured_helper_really_flips_the_answer_both_ways():
    rows, tab = tool_session(), off_table(with_tools=False)
    run = lambda kept: D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, tab, dict(helper_check=helper_check(kept)), 30,
                                {"agent: build and run": dict(cost=300.)}, catalog={"m": dict(input=3., cached=.3, write=3.75, output=15.)},
                                hw=GPU)["workflows"][0]
    good = run(.9)
    assert good["verdict"] == "hybrid" and not good["deciding"] and good["offload"]["helpers"][0]["kind"] == "owned, measured"
    bad = run(.5)
    assert bad["verdict"] == "frontier" and not bad["deciding"]


def report(tmp_path, profile=None, name="out"):
    prof = tmp_path / f"{name}.json"
    prof.write_text(json.dumps(profile or json.loads((ROOT / "examples/advisor/profile.json").read_text())))
    out = tmp_path / name
    assert cli.main(["analyze", str(ROOT / "examples/advisor/history"), "--profile", str(prof), "--out", str(out)]) == 0
    return out


def test_the_plain_summary_says_what_would_settle_it_and_never_just_test_it_first(tmp_path, capsys):
    report(tmp_path)
    text = " ".join(capsys.readouterr().out.split())
    assert "What would settle it (add --next for details)" in text and "Test it first" not in text
    assert "a public LiveBench data analysis average score for gpt-4o" in text and "--next" in text


def test_onism_next_prints_the_open_parts_from_a_report_and_runs_nothing(tmp_path, capsys, monkeypatch):
    out = report(tmp_path)
    capsys.readouterr()
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network"))
    assert cli.main(["next", str(out)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert text.startswith("ONISM NEXT") and "1 part is still open" in text
    assert "Missing on public tests: no public score for gpt-4o" in text and "It flips when one is published" in text
    assert "onism check-quality LOGS" in text and "optional" in text
    assert cli.main(["next", str(out / "report.json")]) == 0   # the file itself works too


def test_onism_next_on_a_settled_answer_says_nothing_is_open(tmp_path, capsys):
    out = report(tmp_path, dict(json.loads((ROOT / "examples/advisor/profile.json").read_text()), outcomes=[
        dict(task="extraction", model="meta-llama/llama-3.2-3b-instruct", route="local", successes=196, total=200)]), "settled")
    capsys.readouterr()
    assert cli.main(["next", str(out)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Nothing is left open" in text


def test_onism_next_refuses_what_is_not_a_report(tmp_path, capsys):
    (tmp_path / "x.json").write_text("[]")
    assert cli.main(["next", str(tmp_path / "x.json")]) != 0
    assert cli.main(["next", str(tmp_path / "missing")]) != 0
    assert "not an Onism report" in capsys.readouterr().err
    assert advisor_next.lines(dict(answer="Frontier calls for all of your work."))[-1].startswith("Nothing is left open")


def test_every_open_part_on_the_invented_personas_names_its_missing_score(tmp_path):
    from tests.test_advisor_personas import mod
    mod.main(tmp_path)
    for folder in tmp_path.iterdir():
        r = json.loads((folder / "report.json").read_text())
        for w in (r.get("own_or_frontier") or {}).get("workflows", []):
            for part in w.get("parts") or [w]:
                if part["verdict"] == "measure first":
                    assert part["deciding"] and all(x["missing"] and x["public"] for x in part["deciding"]), folder.name
        assert advisor_report.plain_summary(r) is not None
