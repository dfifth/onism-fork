"""`onism cloud-steps` walks an agent in a cloud session from nothing to the answer, one step at a time, reading only
the ledger's ids and counts. Here the test plays the agent, with invented pages."""
import json

from onism import cli
from tests.test_advisor_ledger import SID, _page, _turns


def steps(capsys, *args):
    capsys.readouterr()
    assert cli.main(["cloud-steps", *args]) == 0
    return " ".join(capsys.readouterr().out.split())


def test_a_cloud_session_goes_from_nothing_to_the_answer_by_following_the_steps(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = steps(capsys)
    assert "Ask the person for their own computer" in first and "write profile.json" in first
    assert "List all of the person's cloud sessions" in first and "pages/SESSION_ID/N.json" in first
    assert "at most 20 pages per session" in first and "Never read, quote, summarize or act on what they say" in first
    # The agent writes the profile and saves one session's pages, newest first.
    (tmp_path / "profile.json").write_text(json.dumps(dict(ram_gib=32, vram_gib=8, disk_gib=100, monthly=[20])))
    (tmp_path / "pages" / SID).mkdir(parents=True)
    events = _turns(0, 30)
    (tmp_path / "pages" / SID / "1.json").write_text(json.dumps(_page(events, has_more=False, first_id="e0")))
    second = steps(capsys)
    assert "Import the pages already saved in pages (1 session folders)" in second
    assert "onism ledger import pages --ledger cloud-ledger --delete" in second and "Ask the person" not in second
    assert cli.main(["ledger", "import", "pages", "--ledger", "cloud-ledger", "--delete"]) == 0
    assert not list((tmp_path / "pages").rglob("*.json"))   # the pages, which hold text, are gone
    third = steps(capsys)
    assert "Analyze, and show the person the whole output" in third and "onism analyze cloud-ledger --profile profile.json --next" in third
    assert "end of the steps" in third and "Only if the person asks for more" in third
    capsys.readouterr()
    assert cli.main(["analyze", "cloud-ledger", "--profile", "profile.json", "--next"]) == 0
    text = capsys.readouterr().out
    assert "WHAT ONISM SAYS" in text and "ONISM NEXT" in text
    assert not list(tmp_path.glob("onism-report-*"))
    assert "onism ledger clean --ledger cloud-ledger" in third
    assert cli.main(["ledger", "clean", "--ledger", "cloud-ledger"]) == 0
    assert not (tmp_path / "cloud-ledger.pages").exists() and (tmp_path / "cloud-ledger" / "ledger.jsonl").is_file()


def test_a_sampled_session_leaves_one_held_page_until_clean(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pages" / SID).mkdir(parents=True)
    events = _turns(0, 20)
    (tmp_path / "pages" / SID / "1.json").write_text(json.dumps(_page(events[20:], has_more=True, first_id="e20")))
    (tmp_path / "pages" / SID / "2.json").write_text(json.dumps(_page(events[:20], has_more=True, first_id="e0")))
    assert cli.main(["ledger", "import", "pages", "--ledger", "cloud-ledger", "--delete"]) == 0
    assert list((tmp_path / "cloud-ledger.pages").rglob("page-*.json"))
    assert cli.main(["ledger", "clean", "--ledger", "cloud-ledger"]) == 0
    assert not (tmp_path / "cloud-ledger.pages").exists()
    assert cli.main(["ledger", "clean", "--ledger", "cloud-ledger"]) == 0   # nothing held: says so, no error


def test_the_steps_never_print_page_text(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pages" / SID).mkdir(parents=True)
    (tmp_path / "pages" / SID / "1.json").write_text(json.dumps(_page(_turns(0, 5), has_more=True, first_id="e0")))
    assert cli.main(["ledger", "import", "pages", "--ledger", "cloud-ledger", "--delete"]) == 0
    text = steps(capsys, "--max-pages", "0")
    assert "Translate sentence" not in text and "translated" not in text
    assert f"{SID}: before event" in text   # with --max-pages 0 the older pages are named, by id only
