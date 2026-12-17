"""The counts-only ledger: what it keeps, what it never keeps, and that a report read from it matches one read from the history.
All data is invented."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from onism import advisor, advisor_hardware as hw, advisor_ledger, advisor_report, advisor_sources, advisor_validate, cli
from tests.test_advisor import GPU
from tests.test_advisor_webevents import SID, assistant, at, user

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "examples" / "advisor" / "history"


def report(paths):
    calls, stats = advisor_sources.read(paths)
    return calls, advisor.build(calls, stats, dict(metered=True, explain_labels=True), dict(GPU, manual=True), hw.MODELS)


def test_a_report_from_the_ledger_matches_the_report_from_the_history(tmp_path):
    run, _ = advisor_ledger.add([HISTORY], tmp_path / "L")
    assert run["added"] == 120 and run["requests_read"] == 120
    direct_calls, direct = report([HISTORY])
    ledger_calls, ledger = report([tmp_path / "L"])
    assert len(ledger_calls) == len(direct_calls) == 120
    for key in ("answer", "own_or_frontier", "current", "workflow_types", "pricing", "days", "period", "plan_comparison"):
        assert json.dumps(ledger[key], sort_keys=True, default=str) == json.dumps(direct[key], sort_keys=True, default=str), key
    assert ledger["tasks"]["clusters"] == [] and direct["tasks"]["clusters"]   # clusters need the text
    assert ledger["stats"]["adapters"] == {"ledger": 120}
    assert any("120 requests were read from a counts-only ledger" in x for x in ledger["limitations"])
    assert not any("counts-only ledger" in x for x in direct["limitations"])


def test_the_ledger_holds_no_text_and_no_path(tmp_path):
    words = "Zephyrine quarterly marmalade ledger for Ostrovia"
    history = tmp_path / "h" / "calls.jsonl"
    history.parent.mkdir()
    history.write_text("".join(json.dumps(dict(id=f"c{i}", model="model-omega", prompt=f"Extract the totals of {words} {i}",
                                               output=f"Totals for {words}: {i}", usage=dict(prompt_tokens=50, completion_tokens=5)))
                               + "\n" for i in range(5)))
    advisor_ledger.add([history], tmp_path / "L")
    for name in ("ledger.jsonl", "cursors.json", "runs.jsonl"):
        text = (tmp_path / "L" / name).read_text()
        for word in ("Zephyrine", "marmalade", "Ostrovia", "Extract the totals", str(tmp_path), "calls.jsonl", '"c1"'):
            assert word not in text, (name, word)
    rows = [json.loads(line) for line in (tmp_path / "L" / "ledger.jsonl").read_text().splitlines()]
    assert {r["signals"]["task"] for r in rows} == {"extraction"} and all(r["input"] == 50 for r in rows)
    assert oct((tmp_path / "L" / ".key").stat().st_mode & 0o777) == "0o600"
    assert oct((tmp_path / "L" / "ledger.jsonl").stat().st_mode & 0o777) == "0o600"


def test_adding_the_same_history_again_adds_nothing(tmp_path):
    advisor_ledger.add([HISTORY], tmp_path / "L")
    run, _ = advisor_ledger.add([HISTORY], tmp_path / "L")
    assert run["added"] == 0 and run["already_recorded"] == 120 and run["ledger_rows"] == 120
    assert len((tmp_path / "L" / "ledger.jsonl").read_text().splitlines()) == 120


def test_digests_are_keyed_so_two_ledgers_never_share_them(tmp_path):
    advisor_ledger.add([HISTORY], tmp_path / "A")
    advisor_ledger.add([HISTORY], tmp_path / "B")
    ids = lambda name: {json.loads(line)["id"] for line in (tmp_path / name / "ledger.jsonl").read_text().splitlines()}
    assert len(ids("A")) == 120 and not ids("A") & ids("B")


def _page(events, has_more, first_id):
    last = next(events[-1][k] for k in ("user", "assistant", "result") if k in events[-1])
    return {"ccr": dict(data=events, has_more=has_more, first_id=first_id, last_id=last["uuid"])}


def _turns(start, n):
    """n invented prompt-and-answer pairs, one minute apart, starting at minute `start`."""
    out = []
    for i in range(start, start + n):
        out.append(user(f"u{i}", f"Translate sentence number {i} into plain English", at=at(2 * i)))
        out.append(assistant(f"a{i}", {"type": "text", "text": f"Sentence {i}, translated."}, msg_id=f"msg_{i}", at=at(2 * i + 1)))
    return out


def test_pages_read_newest_first_fill_the_ledger_and_the_cursors(tmp_path):
    events = _turns(0, 6)
    newest = _page(events[5:], has_more=True, first_id="e5")   # starts with an answer whose prompt is on the older page
    older = _page(events[:6], has_more=False, first_id="e0")
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "page.json").write_text(json.dumps(newest))
    run, state = advisor_ledger.add([tmp_path / "p1"], tmp_path / "L")
    assert run["added"] == 3   # the answer at the page edge has no prompt in what was read
    assert state[SID]["older_remaining"] is True and state[SID]["oldest_id"] == "e5"
    # The next read holds the older page and, as context, the oldest page already read.
    (tmp_path / "p2").mkdir()
    (tmp_path / "p2" / "older.json").write_text(json.dumps(older))
    (tmp_path / "p2" / "edge.json").write_text(json.dumps(newest))
    run, state = advisor_ledger.add([tmp_path / "p2"], tmp_path / "L")
    assert run["added"] == 3 and run["already_recorded"] == 3 and run["ledger_rows"] == 6
    assert state[SID]["older_remaining"] is False and state[SID]["oldest_id"] == "e0"
    assert "sentence" not in (tmp_path / "L" / "cursors.json").read_text().lower()
    calls, r = report([tmp_path / "L"])
    assert len(calls) == 6 and {row["task"] for row in r["tasks"]["requests"]} == {"translation"}


def test_a_ledger_folder_is_read_without_its_sidecar_files_and_bad_rows_are_counted(tmp_path):
    advisor_ledger.add([HISTORY], tmp_path / "L")
    with (tmp_path / "L" / "ledger.jsonl").open("a") as f:
        f.write("{not json\n" + json.dumps({"onism_ledger": 1, "id": "x"}) + "\n")
    calls, stats = advisor_sources.read([tmp_path / "L"])
    assert len(calls) == 120 and stats["malformed"] == 2
    assert not stats.get("unrecognized_logs") and stats["coverage"]["skipped_sidecars"] >= 2


def test_a_ledger_request_can_never_be_sent_to_a_model(tmp_path):
    advisor_ledger.add([HISTORY], tmp_path / "L")
    calls, _ = advisor_sources.read([tmp_path / "L"])
    row = dict(sensitive=False, tool_context=False)
    assert calls and not any(advisor_validate._eligible(c, row, 10**9) for c in calls)
    assert all(c.prompt == "" for c in calls)


def test_masked_requests_stay_marked_in_the_ledger(tmp_path):
    from tests.test_advisor_masking import KEY, conversation
    advisor_ledger.add([conversation(tmp_path)], tmp_path / "L")
    assert KEY not in (tmp_path / "L" / "ledger.jsonl").read_text()
    calls, stats = advisor_sources.read([tmp_path / "L"])
    assert len(calls) == 3 and stats["masked_requests"] == 3


def test_tool_calls_keep_their_name_for_the_agent_profile(tmp_path):
    events = [user("u0", "Fix the failing test in the invented module", at=at(0))]
    for i in range(1, 25):
        events.append(assistant(f"a{i}", {"type": "tool_use", "id": f"t{i}", "name": "Bash" if i % 2 else "Edit", "input": {"n": i}},
                                msg_id=f"msg_{i}", at=at(2 * i)))
        events.append(user(f"r{i}", [dict(type="tool_result", tool_use_id=f"t{i}", content="ok", is_error=False)],
                           tool_use_result={}, at=at(2 * i + 1)))
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "page.json").write_text(json.dumps(_page(events, False, "u0")))
    _, direct = report([tmp_path / "p"])
    advisor_ledger.add([tmp_path / "p"], tmp_path / "L")
    _, ledger = report([tmp_path / "L"])
    profile = lambda r: (r.get("agent_profile") or {})
    assert profile(direct) and json.dumps(profile(ledger), sort_keys=True) == json.dumps(profile(direct), sort_keys=True)


def test_the_command_line_adds_and_reports_status(tmp_path, capsys):
    assert cli.main(["ledger", "add", str(HISTORY), "--ledger", str(tmp_path / "L")]) == 0
    assert cli.main(["ledger", "status", "--ledger", str(tmp_path / "L")]) == 0
    out = capsys.readouterr().out
    assert "Requests added: 120 of 120 read" in out and "Ledger rows: 120" in out
    assert cli.main(["analyze", str(tmp_path / "L"), "--non-interactive", "--metered", "--out", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "report.json").read_text())["stats"]["requests"] == 120


def test_paging_a_session_one_page_at_a_time_fills_the_ledger_and_leaves_no_text(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(advisor_ledger, "CHUNK", 2)
    events = _turns(0, 9)   # 18 events, 9 requests
    pages = [_page(events[12:], True, "e12"), _page(events[7:12], True, "e7"), _page(events[3:7], True, "e3"), _page(events[:3], False, "e0")]
    ledger = tmp_path / "L"
    results = []
    for i, page in enumerate(pages):
        saved = tmp_path / f"saved-{i}.txt"
        saved.write_text("header line from the tool\n    " + json.dumps(page) + "\n")
        assert cli.main(["ledger", "page", str(saved), "--session", SID, "--ledger", str(ledger), "--delete"]) == 0
        results.append(json.loads(capsys.readouterr().out))
        assert not saved.exists()
    assert [r["next_before"] for r in results] == ["e12", "e7", "e3", None] and results[-1]["done"]
    assert sum(r["added"] or 0 for r in results) == 9
    assert not (tmp_path / "L.pages" / SID).exists()
    assert not any("Translate" in p.read_text() for p in ledger.iterdir() if p.is_file())
    calls, _ = advisor_sources.read([ledger])
    assert len(calls) == 9


def test_held_pages_never_count_twice_when_the_ledger_is_analyzed(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_ledger, "CHUNK", 2)
    events = _turns(0, 4)
    advisor_ledger.take_page(json.dumps(_page(events[4:], True, "e4")), SID, tmp_path / "L")
    advisor_ledger.take_page(json.dumps(_page(events[2:4], True, "e2")), SID, tmp_path / "L")   # added; the oldest is held
    assert len(list((tmp_path / "L.pages" / SID).glob("page-*.json"))) == 1
    calls, _ = advisor_sources.read([tmp_path / "L"])
    assert len(calls) == advisor_ledger._existing(tmp_path / "L").__len__() == 3


def test_a_page_without_an_event_list_or_session_is_refused(tmp_path):
    with pytest.raises(advisor_ledger.ConfigError):
        advisor_ledger.take_page("not a page", SID, tmp_path / "L")
    with pytest.raises(advisor_ledger.ConfigError):
        advisor_ledger.take_page(json.dumps(_page(_turns(0, 1), False, "e0")), "../x", tmp_path / "L")


def test_a_page_printed_over_several_indented_lines_is_joined_back(tmp_path):
    """Seen on real saved pages: a text value with raw line breaks makes the tool print the page over several lines, each
    indented like the first."""
    events = _turns(0, 2)
    events[1]["assistant"][advisor_ledger.advisor_webevents.CATCH]["message"]["content"][0]["text"] = "line one\nline two\n  indented"
    raw = json.dumps(_page(events, False, "e0")).replace("\\n", "\n")
    saved = "header from the tool\n" + "\n".join("    " + line for line in raw.split("\n")) + "\n</end of block>\n"
    result = advisor_ledger.take_page(saved, SID, tmp_path / "L")
    assert result["done"] and result["added"] == 2


def _result(uuid, ids, outputs, at_):
    steps = [dict(input_tokens=3, cache_read_input_tokens=100, cache_creation_input_tokens=50, output_tokens=o, type="message")
             for o in outputs]   # the itemized requests (real pages often itemize only the last one)
    return {"created_at": at_, "result": {"uuid": uuid, advisor_ledger.advisor_webevents.CATCH: dict(
        begun_message_ids=ids, usage=dict(output_tokens=sum(outputs), iterations=steps), result="the final answer text")}}


def test_output_tokens_come_from_the_turn_result_even_when_it_was_read_pages_earlier(tmp_path, monkeypatch):
    """Seen on real pages: an assistant event's usage is a snapshot from when it began to stream (a few output tokens); the
    turn's result event, which comes after every request of the turn, holds the final counts."""
    monkeypatch.setattr(advisor_ledger, "CHUNK", 2)
    turn = _turns(0, 3)   # one prompt each; the usage on the events says 40 output tokens
    result = _result("r1", ["msg_0", "msg_1", "msg_2"], [700, 800, 900], at(30))
    pages = [_page([result], True, "r1"), _page(turn[4:], True, "e4"), _page(turn[2:4], True, "e2"), _page(turn[:2], False, "e0")]
    for page in pages:
        advisor_ledger.take_page(json.dumps(page), SID, tmp_path / "L")
    calls, _ = advisor_sources.read([tmp_path / "L"])
    assert sorted(c.output_tokens for c in calls) == [700, 800, 900]
    assert "final answer" not in "".join(p.read_text() for p in (tmp_path / "L").iterdir() if p.is_file())
    assert not (tmp_path / "L.pages" / SID).exists()


def test_when_only_the_last_request_is_itemized_the_turn_total_is_shared_and_marked_estimated(tmp_path):
    """Seen on real pages: a turn of 9 requests itemizes only its last one; its total output is still exact."""
    turn = _turns(0, 3)
    result = _result("r1", ["msg_0", "msg_1", "msg_2"], [400], at(30))
    result["result"][advisor_ledger.advisor_webevents.CATCH]["usage"]["output_tokens"] = 1001
    calls, stats = advisor_sources.read([_write_page(tmp_path, _page(turn + [result], False, "e0"))])
    out = {c.call_id.rsplit(":", 1)[-1]: (c.output_tokens, c.tokens_estimated) for c in calls}
    assert out == {"msg_0": (301, True), "msg_1": (300, True), "msg_2": (400, False)}
    assert sum(t for t, _ in out.values()) == 1001 and stats["estimated"] == 2


def test_a_turn_without_a_result_keeps_the_snapshot_counts(tmp_path):
    calls, _ = advisor_sources.read([_write_page(tmp_path, _page(_turns(0, 1), False, "e0"))])
    assert [(c.output_tokens, c.tokens_estimated) for c in calls] == [(40, False)]


def _write_page(tmp_path, page):
    path = tmp_path / "p" / "page.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(page))
    return path.parent


def _old_result(uuid, at_, cumulative, total):
    """A result event of the older shape: no request ids; per-model output as running totals since the process started."""
    return {"created_at": at_, "result": {"uuid": uuid, advisor_ledger.advisor_webevents.CATCH: dict(
        session_id=SID, timestamp=at_, usage=dict(output_tokens=total), result="the final answer text",
        modelUsage={m: dict(outputTokens=n, costUSD=1.0) for m, n in cumulative.items()})}}


def _answer(i, model="model-omega"):
    from tests.test_advisor_webevents import assistant
    event = assistant(f"a{i}", {"type": "text", "text": f"Answer {i}."}, msg_id=f"msg_{i}", at=at(2 * i + 1))
    event["assistant"][advisor_ledger.advisor_webevents.CATCH]["message"]["model"] = model
    return event


def _old_session():
    """Turn 1: prompt u0, answers 0-1 (omega). Turn 2: prompt u2, answers 2-3 (omega) and 4 (sigma). Then the process restarts:
    turn 3: prompt u5, answer 5. The events say 40 output tokens each, a streaming snapshot."""
    events = [user("u0", "Translate the first sentence into plain English", at=at(0)), _answer(0), _answer(1),
              _old_result("r1", at(4), {"model-omega": 1000}, 1000),
              user("u2", "Translate the second sentence into plain English", at=at(4) .replace(":00Z", ":30Z")), _answer(2), _answer(3),
              _answer(4, "model-sigma"), _old_result("r2", at(10), {"model-omega": 1600, "model-sigma": 300}, 900),
              user("u5", "Translate the third sentence into plain English", at=at(10).replace(":00Z", ":30Z")), _answer(5),
              _old_result("r3", at(12), {"model-omega": 250}, 250)]
    return events


def test_running_totals_give_each_turn_its_output_per_model_when_read_directly(tmp_path):
    calls, stats = advisor_sources.read([_write_page(tmp_path, _page(_old_session(), False, "u0"))])
    out = {c.call_id.rsplit(":", 1)[-1]: (c.output_tokens, c.tokens_estimated) for c in calls}
    assert out == {"msg_0": (500, True), "msg_1": (500, True), "msg_2": (300, True), "msg_3": (300, True),
                   "msg_4": (300, True), "msg_5": (250, True)}
    assert stats["estimated"] == 6


def test_running_totals_are_applied_by_the_ledger_across_chunks_paged_newest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_ledger, "CHUNK", 2)
    events = _old_session()
    pages = [_page(events[9:], True, "u5"), _page(events[5:9], True, "a2"), _page(events[3:5], True, "r1"), _page(events[:3], False, "u0")]
    for page in pages:
        advisor_ledger.take_page(json.dumps(page), SID, tmp_path / "L")
    rows = [json.loads(line) for line in (tmp_path / "L" / "ledger.jsonl").read_text().splitlines()]
    assert sorted(r["output"] for r in rows) == [40] * 6   # the ledger keeps the snapshot ...
    calls, _ = advisor_sources.read([tmp_path / "L"])
    assert sorted(c.output_tokens for c in calls) == [250, 300, 300, 300, 500, 500]   # ... and corrects it when read
    assert sum(c.output_tokens for c in calls) == 1000 + 600 + 300 + 250
    text = "".join(p.read_text() for p in (tmp_path / "L").iterdir() if p.is_file())
    assert "final answer" not in text and "Translate" not in text


def test_itemized_requests_keep_their_exact_count_and_are_not_shared_again(tmp_path):
    events = _turns(0, 2)
    result = _result("r1", ["msg_0", "msg_1"], [700, 800], at(30))
    result["result"][advisor_ledger.advisor_webevents.CATCH]["model_usage_since_last_result"] = {"model-omega": {"outputTokens": 1500}}
    result["result"][advisor_ledger.advisor_webevents.CATCH]["session_id"] = SID
    calls, stats = advisor_sources.read([_write_page(tmp_path, _page(events + [result], False, "e0"))])
    assert sorted((c.output_tokens, c.tokens_estimated) for c in calls) == [(700, False), (800, False)]


def test_result_events_with_a_container_session_id_still_correct_their_session(tmp_path, monkeypatch):
    """Seen on real pages: result events carry the container's own session id, like assistant events."""
    monkeypatch.setattr(advisor_ledger, "CHUNK", 2)
    events = _old_session()
    for e in events:
        if "result" in e:
            e["result"][advisor_ledger.advisor_webevents.CATCH]["session_id"] = "a48aed6c-0000-4000-8000-000000000009"
    for page in [_page(events[9:], True, "u5"), _page(events[5:9], True, "a2"), _page(events[3:5], True, "r1"), _page(events[:3], False, "u0")]:
        advisor_ledger.take_page(json.dumps(page), SID, tmp_path / "L")
    calls, _ = advisor_sources.read([tmp_path / "L"])
    assert sorted(c.output_tokens for c in calls) == [250, 300, 300, 300, 500, 500]


def test_requests_whose_turn_was_not_read_are_named_as_a_lower_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_ledger, "CHUNK", 1)
    events = _old_session()
    advisor_ledger.take_page(json.dumps(_page(events[:3], False, "u0")), SID, tmp_path / "L")   # the turn's result never read
    calls, stats = advisor_sources.read([tmp_path / "L"])
    assert [c.output_tokens for c in calls] == [40, 40] and all(c.signals["snapshot"] for c in calls)
    r = advisor.build(calls * 10, dict(stats, _sessions=stats["_sessions"] * 10, requests=20), dict(metered=True), dict(GPU, manual=True), hw.MODELS)
    assert any("20 requests from cloud session pages keep the output count" in x for x in r["limitations"])


def test_a_folder_of_sessions_imports_in_one_command_newest_page_first_and_leaves_no_text(tmp_path, capsys):
    folder = tmp_path / "pages"
    for sid, start in (("sess-one", 0), ("sess-two", 20)):
        events = _turns(start, 6)
        newest, older = _page(events[6:], True, "e6"), _page(events[:6], False, "e0")
        (folder / sid).mkdir(parents=True)
        (folder / sid / "a.json").write_text(json.dumps(older))     # names say nothing about the order
        (folder / sid / "b.json").write_text(json.dumps(newest))
    ledger = tmp_path / "L"
    assert cli.main(["ledger", "import", str(folder), "--ledger", str(ledger), "--delete"]) == 0
    out = capsys.readouterr().out
    assert "Sessions imported: 2; read to their first event: 2; with older pages still to save: 0" in out
    assert "Requests added: 12" in out and not any(folder.iterdir())
    assert not any("Translate" in p.read_text() for p in ledger.iterdir() if p.is_file())
    calls, _ = advisor_sources.read([ledger])
    assert len(calls) == 12


def test_an_import_with_older_pages_missing_says_which_page_to_save_next(tmp_path, capsys):
    folder = tmp_path / "pages" / "sess-one"
    folder.mkdir(parents=True)
    (folder / "newest.json").write_text(json.dumps(_page(_turns(0, 6)[6:], True, "e6")))
    assert cli.main(["ledger", "import", str(folder.parent), "--ledger", str(tmp_path / "L")]) == 0
    out = capsys.readouterr().out
    assert "with older pages still to save: 1" in out and "sess-one: older events remain; for them, save the page before event e6" in out


def test_a_sampled_session_is_added_at_the_end_of_an_import_not_held_back(tmp_path):
    """Saving only the newest pages of a long session (fewer than a chunk) still adds them: the import ends there."""
    events = _turns(0, 30)
    pages = tmp_path / "pages" / SID
    pages.mkdir(parents=True)
    for n, (lo, hi) in enumerate(((40, 60), (20, 40), (0, 20)), 1):
        (pages / f"{n}.json").write_text(json.dumps(_page(events[lo:hi], has_more=True, first_id=f"e{lo}")))
    result = advisor_ledger.import_folder(tmp_path / "pages", tmp_path / "L", delete=True)
    assert result[SID]["added"] >= 29 and not result[SID]["done"]
    state = json.loads((tmp_path / "L" / "cursors.json").read_text())
    assert state[SID]["older_remaining"] is True
    held = list((tmp_path / "L.pages" / SID).glob("page-*.json"))
    assert len(held) == 1   # only the oldest page stays, as context for an older one
    assert not list((tmp_path / "pages").rglob("*.json"))   # --delete removed the saved pages, which hold text
