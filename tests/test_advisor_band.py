"""The band: Onism's answer kept in view. Every figure on it is the report's; the file names no path. Invented data only."""
import json
from datetime import date

import pytest

from onism import advisor_band as B, advisor_confidence, advisor_demo, advisor_report, cli
from onism.errors import ConfigError

TODAY = date(2026, 12, 18)


@pytest.fixture(scope="module")
def demo():
    report = advisor_demo.example_report()
    return report, B.summarize(report, demo=True, today=TODAY)


PLAN = dict(title="Your plan, from your logs", steps=[
    "Keep boss-model-2 as the boss: it plans, decides and edits.",
    "Hand long command outputs to a helper: 110 of your 580 Bash calls printed 2,000+ tokens.",
    "Set it up: onism setup-helper --helper small:8b"])


def hybrid(**kw):
    return {**dict(kind=B.KIND, version=B.VERSION, onism="0", created="2026-12-18", demo=False, requests=1200,
                   verdict="hybrid", label="HYBRID", headline="Keep the AI you pay for as the boss of your agent jobs.",
                   sure="clear", plan=PLAN, costs=None, saving=[0.12, 0.18], next="onism setup-helper --helper small:8b"), **kw}


def test_the_demo_band_says_what_the_plain_summary_says(demo):
    report, band = demo
    main = report["own_or_frontier"]["workflows"][0]
    plain = advisor_report.plain_summary(report)
    first = plain[2:plain.index("", 2)] if "" in plain[2:] else plain[2:]
    assert band["headline"] == " ".join(x.strip() for x in first)
    assert "\n" not in band["headline"] and band["headline"].endswith(".")
    assert band["sure"] == main["confidence"]["level"]
    assert band["verdict"] in B.LABELS and band["label"] == B.LABELS[band["verdict"]]
    assert band["demo"] is True and band["requests"] == report["stats"]["requests"]


def test_the_band_costs_are_the_two_the_how_sure_line_compares(demo):
    report, band = demo
    because = report["own_or_frontier"]["workflows"][0]["confidence"]["because"]
    assert band["costs"], "the demo answer compares two monthly costs"
    assert advisor_confidence._usd(band["costs"]["now"]) in because
    assert advisor_confidence._usd(band["costs"]["yourself"]) in because


def test_a_report_without_an_answer_gets_a_band_that_says_so():
    band = B.summarize({"answer": "No usable requests.", "stats": {"requests": 0}}, today=TODAY)
    assert band["verdict"] is None and band["label"] == "NO ANSWER YET" and band["headline"] == "No usable requests."
    shown = B.text(band, today=TODAY)
    assert shown.startswith("O: ONISM   No Answer Yet\n") and "\nNo Usable Requests.\n" in shown
    assert band["plan"] is None and "No Answer Yet" in B.line(band, today=TODAY)


def test_save_replaces_the_file_whole_and_load_reads_it_back(tmp_path, demo):
    path = tmp_path / "deep" / "band.json"
    B.save(path, demo[1])
    B.save(path, {**demo[1], "requests": 7})
    assert B.load(path)["requests"] == 7
    assert [p.name for p in path.parent.iterdir()] == ["band.json"]


@pytest.mark.parametrize("body, why", [("{", "not a band file"), ('{"kind": "other"}', "not a band file"),
                                       (json.dumps({"kind": B.KIND, "version": 99}), "another Onism version")])
def test_load_refuses_what_is_not_a_band_of_this_version(tmp_path, body, why):
    path = tmp_path / "band.json"
    path.write_text(body)
    with pytest.raises(ConfigError, match=why):
        B.load(path)


def test_load_names_the_command_that_writes_a_missing_band(tmp_path):
    with pytest.raises(ConfigError, match="onism analyze ... --band"):
        B.load(tmp_path / "none.json")


def test_the_band_shows_the_plan_not_what_it_saves():
    band = hybrid()
    assert B.line(band, today=TODAY) == "O: ONISM · Hybrid · Clear · Keep boss-model-2 As The Boss"
    shown = B.text(band, today=TODAY)
    assert "1  Keep boss-model-2 As The Boss: It Plans, Decides And Edits." in shown
    assert "● onism setup-helper --helper small:8b" in shown and "Set It Up" not in shown   # the next command has its own line
    assert not any(x in shown for x in ("Saves", "With A Helper", "━", "A Month"))


def test_the_plan_is_the_first_sentence_of_each_step_of_the_plain_summary():
    rows = ["WHAT ONISM SAYS", "", "Keep it.", "", "Your plan, from your logs:",
            "  1. Keep boss-model-2 as the boss: it plans, decides and edits.",
            "     Why: 67¢ of every $1 is its own work.",
            "  2. Hand long command outputs to a helper: 110 of your 580 Bash calls printed",
            "     2,000+ tokens. Estimated reduction in usage is 11% to 15%.",
            "  3. Which helper:",
            "     a. Now: gpt-5.6-luna, a cheaper paid model. Estimated net reduction in",
            "        usage is 19% to 27% after its own cost.",
            "        Why: on public tests, condensing 0.82 against 0.55.",
            "     b. Next: qwen3.8-27b on a 24 GB GPU.",
            "        Not deepseek-v3.2-exp: no public compaction score vouches for it.",
            "  4. Set it up: onism setup-helper --helper gpt-5.6-luna --hosted",
            "     What it does: prints the commands.", "", "What you can do:", "  - Start a new session."]
    assert B.plan(rows) == dict(title="Your plan, from your logs", steps=[
        "Keep boss-model-2 as the boss: it plans, decides and edits.",
        "Hand long command outputs to a helper: 110 of your 580 Bash calls printed 2,000+ tokens.",
        "Which helper: now gpt-5.6-luna, a cheaper paid model; next qwen3.8-27b on a 24 GB GPU.",
        "Set it up: onism setup-helper --helper gpt-5.6-luna --hosted"])
    assert B.plan(["WHAT ONISM SAYS", "", "Keep it."]) is None


def test_the_demo_band_lists_the_reasons_the_plain_summary_gives(demo):
    report, band = demo
    plain = advisor_report.plain_summary(report)
    assert band["plan"]["title"] == "Why"
    reasons = [x for x in plain[plain.index("Why:") + 1:] if x.startswith("  ")]
    assert len(band["plan"]["steps"]) == sum(1 for x in reasons if x[2].isdigit())
    assert all(step in " ".join(x.strip() for x in reasons) for step in band["plan"]["steps"])


def test_an_old_band_says_how_old_it_is():
    band = hybrid(created="2026-11-01")
    assert B.line(band, today=TODAY).endswith("· 47 Days Old")
    assert "· Refresh It With onism analyze ... --band FILE" in B.text(band, today=TODAY)


def test_a_status_line_without_a_band_gets_a_hint_not_an_error(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv(B.ENV, raising=False)
    assert cli.main(["band", "--line"]) == 0
    assert capsys.readouterr().out.startswith("O: ONISM · no answer yet")
    assert cli.main(["band", "--line", "--from", str(tmp_path / "none.json")]) == 0
    assert cli.main(["band"]) == cli.EXIT_USAGE


def test_the_environment_names_the_band(monkeypatch, capsys, tmp_path):
    path = tmp_path / "band.json"
    B.save(path, hybrid())
    monkeypatch.setenv(B.ENV, str(path))
    assert cli.main(["band", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["saving"] == [0.12, 0.18]


def test_band_demo_reads_no_file(monkeypatch, capsys):
    monkeypatch.setenv(B.ENV, "/nonexistent/band.json")
    assert cli.main(["band", "--demo", "--line"]) == 0
    assert capsys.readouterr().out.startswith("O: ONISM Demo · Split · ")


def test_analyze_writes_a_band_that_names_no_path(tmp_path):
    hist = tmp_path / "private-folder"
    hist.mkdir()
    (hist / "a.jsonl").write_text("".join(json.dumps(dict(id=str(i), prompt=f"Summarize item {i}", output="fine answer " * 10,
                                          model="gpt-4o", usage=dict(prompt_tokens=50, completion_tokens=20))) + "\n" for i in range(8)))
    path = tmp_path / "band.json"
    assert cli.main(["analyze", str(hist), "--band", str(path), "--monthly", "5"]) == 0
    band = B.load(path)
    assert band["requests"] == 8 and band["demo"] is False
    assert "private-folder" not in path.read_text() and str(tmp_path) not in path.read_text()


def test_share_stays_standalone(tmp_path):
    assert cli.main(["analyze", str(tmp_path), "--share", "--band", str(tmp_path / "band.json")]) == cli.EXIT_USAGE


def test_a_band_path_with_a_tilde_is_read_from_the_home_folder(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    B.save("~/band.json", hybrid())
    assert (tmp_path / "band.json").is_file()
    assert cli.main(["band", "--line", "--from", "~/band.json"]) == 0
    assert capsys.readouterr().out.strip() == "O: ONISM · Hybrid · Clear · Keep boss-model-2 As The Boss"


def test_the_band_is_the_websites_look_kept_plain_its_parts_two_blank_rows_apart():
    assert B.text(hybrid(), today=TODAY).splitlines() == [
        "O: ONISM   Hybrid · How Sure: Clear", "", "",
        "Your Plan, From Your Logs", "",
        "1  Keep boss-model-2 As The Boss: It Plans, Decides And Edits.",
        "2  Hand Long Command Outputs To A Helper: 110 Of Your 580 Bash Calls Printed",
        "   2,000+ Tokens.", "", "",
        "● onism setup-helper --helper small:8b", "", "",
        "Report From 2026-12-18 · 1,200 Requests · All Of It: onism band --report"]


def test_a_band_file_without_a_plan_shows_its_headline():
    shown = B.text(hybrid(plan=None), today=TODAY)
    assert "Keep The AI You Pay For As The Boss Of Your Agent Jobs." in shown and "Your Plan" not in shown


def test_names_with_a_digit_keep_the_case_they_are_written_in():
    assert B.caps("give its steps to a cheaper helper: gpt-5.6-luna, or small:8b.") == \
        "Give Its Steps To A Cheaper Helper: gpt-5.6-luna, Or small:8b."


def test_a_long_headline_is_wrapped_to_a_readable_measure():
    band = hybrid(headline=" ".join(["word"] * 40), plan=None)
    lines = B.text(band, today=TODAY, columns=200).splitlines()
    said = [x for x in lines if x.startswith("Word")]
    assert len(said) > 1 and max(len(x) for x in said) <= 76


def test_in_color_every_word_is_bold_in_the_terminals_own_ink_and_red_marks_only_the_details():
    import re
    shown = B.text(hybrid(next="onism doctor"), color=True, today=TODAY)
    red = "\033[1;38;2;208;38;32m"
    codes = set(re.findall(r"\033\[([0-9;]*)m", shown))
    assert codes == {"0", "1", "1;38;2;208;38;32"}   # bold, red, reset: no grey, no other color
    assert f"\033[1mO\033[0m{red}:\033[0m\033[1m ONISM" in shown and f"{red}●\033[0m \033[1monism doctor" in shown
    assert f"{red}1  \033[0m\033[1mKeep" in shown   # the steps' numbers
    for word in ("Hybrid · How Sure: Clear", "Your Plan, From Your Logs", "Set It Up", "Report From"):
        assert re.search(r"\033\[1m[^\033]*" + re.escape(word), shown), word


def test_in_a_wide_color_terminal_two_red_butterflies_sit_beside_the_rows_under_the_mark():
    import re
    band = hybrid()
    red = "\033[1;38;2;208;38;32m"
    shown = B.text(band, color=True, today=TODAY, columns=100).split("\n")
    for i, row in enumerate(B.FLIGHT, start=1):
        assert shown[i].endswith(red + row + "\033[0m")
        assert len(re.sub(r"\033\[[0-9;]*m", "", shown[i])) <= 100
    assert not any(row in "\n".join(shown[1 + len(B.FLIGHT):]) for row in B.FLIGHT)   # the steps keep the whole width
    assert "Keep" not in "".join(shown[1:1 + len(B.FLIGHT)])   # beside the blank rows and the plan's title only
    for plain in (B.text(band, color=False, today=TODAY, columns=100), B.text(band, color=True, today=TODAY, columns=80)):
        assert B.FLIGHT[0] not in plain   # no drawing in plain text or a narrow terminal


def test_the_terminal_gets_the_same_band_whatever_colors_it_can_draw(monkeypatch, capsys):
    import os, sys
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(B.shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((100, 24)))
    monkeypatch.delenv("NO_COLOR", raising=False)
    shown = []
    for colorterm in ("truecolor", ""):
        monkeypatch.setenv("COLORTERM", colorterm)
        assert cli.main(["band", "--demo"]) == 0
        shown.append(capsys.readouterr().out)
    assert shown[0] == shown[1] and "Why" in shown[0]
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.main(["band", "--demo"]) == 0 and "\033[" not in capsys.readouterr().out


def test_every_word_starts_with_a_capital_but_a_command_is_left_as_it_is_typed():
    assert B.caps("keep the AI you pay for (your extraction requests)") == "Keep The AI You Pay For (Your Extraction Requests)"
    assert B.title("RUN YOUR OWN") == "Run Your Own" and B.title("MEASURE FIRST") == "Measure First"
    shown = B.text(hybrid(plan=None), today=TODAY)
    assert "● onism setup-helper --helper small:8b" in shown and "Keep The AI You Pay For As The Boss Of Your Agent Jobs." in shown


def test_a_command_in_a_sentence_is_left_as_typed_and_the_name_onism_is_a_word():
    assert B.say("measure it first: onism check-quality --task extraction, then switch.") == \
        "Measure It First: onism check-quality --task extraction, Then Switch."
    assert B.say("onism only knows list prices.") == "Onism Only Knows List Prices."
    assert B.say("run onism band --demo for invented data.") == "Run onism band --demo For Invented Data."


def test_the_commands_the_band_keeps_as_typed_are_onisms_own():
    import argparse
    commands = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert B.COMMANDS["onism"] == set(commands.choices)


def test_analyze_writes_the_whole_report_beside_the_band_and_band_report_prints_it(tmp_path, capsys):
    hist = tmp_path / "private-folder"
    hist.mkdir()
    (hist / "a.jsonl").write_text("".join(json.dumps(dict(id=str(i), prompt=f"Summarize item {i}", output="fine answer " * 10,
                                          model="gpt-4o", usage=dict(prompt_tokens=50, completion_tokens=20))) + "\n" for i in range(8)))
    path = tmp_path / "band.json"
    assert cli.main(["analyze", str(hist), "--band", str(path), "--monthly", "5"]) == 0
    capsys.readouterr()
    assert B.report_path(path) == tmp_path / "band.md" and (tmp_path / "band.md").is_file()
    assert cli.main(["band", "--report", "--from", str(path)]) == 0
    assert capsys.readouterr().out == (tmp_path / "band.md").read_text() and (tmp_path / "band.md").read_text().startswith("# Onism")


def test_band_report_without_a_report_names_the_command_that_writes_it(tmp_path, capsys):
    path = tmp_path / "band.json"
    B.save(path, hybrid())
    assert cli.main(["band", "--report", "--from", str(path)]) == cli.EXIT_USAGE
    assert "onism analyze ... --band" in capsys.readouterr().err


def test_band_report_demo_prints_the_demos_report(monkeypatch, capsys):
    monkeypatch.setenv(B.ENV, "/nonexistent/band.json")
    assert cli.main(["band", "--demo", "--report"]) == 0
    assert capsys.readouterr().out == advisor_report.markdown(advisor_demo.example_report())


def test_the_why_line_is_the_sentence_after_how_sure():
    rows = ["WHAT ONISM SAYS", "", "Keep it.", "", "How sure: clear. On public tests of agent work, scored out of 100, the best",
            "model you could run yourself, glm-5.3, gets 25 points lower than what you use now; this work needs it within",
            "5 points.", "", "No single rule of thumb changes it."]
    assert B.why(rows) == ("On public tests of agent work, scored out of 100, the best model you could run yourself, glm-5.3, "
                           "gets 25 points lower than what you use now; this work needs it within 5 points.")
    assert B.why(["WHAT ONISM SAYS", "", "Keep it."]) is None


def test_the_band_says_why_under_the_answer_and_calls_the_reports_reasons_reasons(demo):
    report, band = demo
    assert band["why"] and band["why"] in " ".join(x.strip() for x in advisor_report.plain_summary(report))
    shown = B.text(band, today=TODAY).splitlines()
    assert shown[3].startswith("Why: A Quality Check On Your Own Extraction Requests Decided It")
    assert "Reasons" in shown and "Why" not in shown
    assert B.text(hybrid(why="it holds."), today=TODAY).splitlines()[3:6] == ["Why: It Holds.", "", ""]
