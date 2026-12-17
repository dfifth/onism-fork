import json
import sqlite3
from pathlib import Path

from onism import advisor_coverage, advisor_sources, sensitive
from onism.advisor_sources import read

ROOT = Path(__file__).resolve().parent.parent


def test_legacy_inputs_carry_no_coverage_key():
    """Existing reports stay byte-identical: the key only appears when something beyond the old counts applies."""
    calls, stats = read([ROOT / "examples/advisor/history"])
    assert calls and "coverage" not in stats
    calls, stats = read([ROOT / "examples/sessions/inbox", ROOT / "examples/sessions/cloud-export.json"])
    assert "coverage" not in stats


def test_summary_can_always_be_built_from_legacy_statistics():
    _, stats = read([ROOT / "examples/advisor/history"])
    summary = advisor_coverage.summarize(stats)
    assert summary["analyzed"] == {"api-log": 120} and summary["excluded"] == []
    assert summary["adapter_evidence"] == {"native": "documented"}
    assert json.loads(json.dumps(summary)) == summary


def test_coverage_is_json_and_holds_no_private_text(tmp_path):
    secret = "ZZ-private-prompt-text"
    (tmp_path / "t.json").write_text(json.dumps(dict(
        uuid="c", chat_messages=[dict(uuid="m1", parent_message_uuid="0", sender="human", text=secret),
                                 dict(uuid="m2", parent_message_uuid="m1", sender="assistant", text="ok"),
                                 dict(uuid="m3", parent_message_uuid="m1", sender="assistant", text="again")])))
    calls, stats = read([tmp_path])
    assert calls and secret not in json.dumps(stats["coverage"])
    assert set(stats["coverage"]) == {"version", "sources_found", "analyzed", "metadata_only", "deduplicated", "excluded",
                                      "ambiguity", "branches", "adapter_evidence", "real_data_validation", "skipped_sidecars"}


def test_every_exclusion_reason_is_named(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    (tmp_path / "bad.json").write_text("[{")
    (tmp_path / "cred.jsonl").write_text(json.dumps(dict(model="m", prompt="Hi", output="ghp_" + "c" * 36)) + "\n")
    (tmp_path / "ok.conversation.json").write_text(json.dumps(dict(messages=[dict(versions=[dict(
        type="singleStep", role="user", content=[dict(type="text", text="Hi")])])])))
    _, stats = read([tmp_path])
    codes = {e["code"]: e["reason"] for e in stats["coverage"]["excluded"]}
    assert {"malformed", "credentials", "incomplete_sessions"} <= set(codes)
    assert all(codes.values()) and all(" " in reason for reason in codes.values())


def test_database_reads_are_bounded(tmp_path, monkeypatch):
    con = sqlite3.connect(tmp_path / "opencode.db")
    con.executescript("create table session(id text, time_created int); create table message(id text, session_id text, time_created int, data text);"
                      "create table part(id text, message_id text, session_id text, time_created int, data text);")
    con.execute("insert into session values ('ses_1', 1)")
    for i in range(10):
        con.execute("insert into part values (?, 'm', 'ses_1', ?, '{\"type\":\"text\",\"text\":\"x\"}')", (f"p{i}", i))
    con.commit()
    con.close()
    monkeypatch.setattr(advisor_sources, "MAX_DB_ROWS", 5)
    _, stats = read([tmp_path])
    assert stats["limit_reached"] == 1


def test_linked_database_is_not_opened(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    sqlite3.connect(real / "opencode.db").close()
    (tmp_path / "scan").mkdir()
    (tmp_path / "scan/opencode.db").symlink_to(real / "opencode.db")
    assert read([tmp_path / "scan"])[1]["files"] == 0


def test_coverage_section_reaches_the_report(tmp_path):
    from onism import cli
    import json, shutil
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "examples" / "advisor" / "sources"
    home = tmp_path / "home"
    shutil.copytree(src, home)
    out = tmp_path / "out"
    assert cli.main(["analyze", str(home), "--out", str(out)]) == 0
    text = (out / "report.md").read_text()
    assert "## History sources and coverage" in text and "Counts only" in text
    assert str(tmp_path) not in text and "coverage" in json.loads((out / "report.json").read_text())["stats"]
