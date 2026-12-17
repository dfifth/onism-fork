"""Pulling sessions from a source into a folder: what is written, what is never written, and what stops the run.

The source is a local HTTP server or a small program; no real service is contacted.
"""

import json
import os
import stat
import sys
from urllib.parse import parse_qs, urlsplit

import pytest

import fakeserver
import sessions_data as data
from onism import cli, collect, ingest
from onism.errors import CollectError, ConfigError, IntegrityError


def session_records(n=3, start=0):
    return [data.session_object(sid=f"cloud-{start + i}") for i in range(n)]


def http_source(base, **change):
    block = {"name": "svc", "type": "http_json", "url": base + "/sessions", "method": "GET", "headers": {"Authorization": "Bearer ${ENV:ONISM_SOURCE_KEY}"},
             "records_path": "items", "pagination": {"type": "none"}, "timeout_seconds": 5}
    block.update(change)
    return {"sources": [block]}


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("ONISM_SOURCE_KEY", "source-key-value")


def pulled(folder, name="svc"):
    return sorted((folder / name).glob("*.jsonl"))


def test_a_pull_writes_the_records_as_they_came_and_the_key_stays_out_of_the_folder(tmp_path):
    with fakeserver.serve(lambda path, headers, body: (200, {"items": session_records(3)})) as (base, seen):
        done = collect.collect_all(http_source(base), tmp_path)
    assert seen[0]["headers"]["authorization"] == "Bearer source-key-value"
    assert done[0]["records"] == 3 and done[0]["status"] == "written"
    [file] = pulled(tmp_path)
    assert [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] == json.loads(json.dumps(session_records(3)))
    assert stat.S_IMODE(file.stat().st_mode) == 0o444
    manifest = (tmp_path / ".collect" / "svc.jsonl").read_text(encoding="utf-8")
    line = json.loads(manifest)
    assert line["from"] == "localhost/sessions" and line["sha256"].startswith(file.stem) and line["status"] == "written"
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "source-key-value" not in path.read_text(encoding="utf-8"), path           # the key is read, used and never written


def test_pulling_again_writes_nothing_new_and_a_changed_answer_is_a_second_file(tmp_path):
    answer = {"items": session_records(2)}
    with fakeserver.serve(lambda *a: (200, answer)) as (base, _):
        first = collect.collect_all(http_source(base), tmp_path)
        again = collect.collect_all(http_source(base), tmp_path)
        answer["items"] = session_records(3)
        grown = collect.collect_all(http_source(base), tmp_path)
    assert [first[0]["status"], again[0]["status"], grown[0]["status"]] == ["written", "unchanged", "written"]
    assert len(pulled(tmp_path)) == 2 and first[0]["sha256"] == again[0]["sha256"] != grown[0]["sha256"]
    assert len((tmp_path / ".collect" / "svc.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_a_cursor_is_followed_to_the_last_page(tmp_path):
    pages = {None: ({"items": session_records(2, 0), "next": "p2"}), "p2": ({"items": session_records(2, 2), "next": "p3"}), "p3": ({"items": session_records(1, 4), "next": None})}

    def respond(path, headers, body):
        cursor = parse_qs(urlsplit(path).query).get("after", [None])[0]
        return 200, pages[cursor]

    source = http_source("", pagination={"type": "cursor", "cursor_param": "after", "next_cursor_path": "next", "max_pages": 5}, params={"state": "done"})
    with fakeserver.serve(respond) as (base, seen):
        source["sources"][0]["url"] = base + "/sessions"
        done = collect.collect_all(source, tmp_path)
    assert done[0]["records"] == 5
    assert [parse_qs(urlsplit(s["path"]).query) for s in seen] == [{"state": ["done"]}, {"state": ["done"], "after": ["p2"]}, {"state": ["done"], "after": ["p3"]}]


def test_pages_are_followed_until_one_comes_back_empty(tmp_path):
    def respond(path, headers, body):
        page = int(parse_qs(urlsplit(path).query)["page"][0])
        return 200, {"items": session_records(2, page * 2) if page <= 2 else []}

    source = http_source("", pagination={"type": "page", "page_param": "page", "first_page": 1, "max_pages": 6})
    with fakeserver.serve(respond) as (base, seen):
        source["sources"][0]["url"] = base + "/sessions"
        done = collect.collect_all(source, tmp_path)
    assert done[0]["records"] == 4 and len(seen) == 3


@pytest.mark.parametrize("pagination", [
    {"type": "cursor", "cursor_param": "after", "next_cursor_path": "next", "max_pages": 2},
    {"type": "page", "page_param": "page", "first_page": 1, "max_pages": 2},
])
def test_more_pages_than_the_limit_stop_the_run_and_nothing_is_written(tmp_path, pagination):
    with fakeserver.serve(lambda *a: (200, {"items": session_records(1), "next": "more"})) as (base, _):
        source = http_source(base, pagination=pagination)
        with pytest.raises(CollectError, match=r"more pages after max_pages=2"):
            collect.collect_all(source, tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_a_missing_key_stops_the_run_before_anything_is_sent(tmp_path, monkeypatch):
    monkeypatch.delenv("ONISM_SOURCE_KEY")
    with fakeserver.serve(lambda *a: (200, {"items": session_records(1)})) as (base, seen):
        with pytest.raises(ConfigError, match="ONISM_SOURCE_KEY is not set"):
            collect.collect_all(http_source(base), tmp_path)
    assert seen == []


def test_a_redirect_is_not_followed_because_the_key_would_go_with_it(tmp_path):
    with fakeserver.serve(lambda *a: (200, {"items": session_records(1)})) as (elsewhere, other_seen):
        with fakeserver.serve(lambda *a: (302, {"location": elsewhere + "/stolen"})) as (base, _):
            with pytest.raises(CollectError, match="HTTP 302 .*does not follow redirects"):
                collect.collect_all(http_source(base), tmp_path)
    assert other_seen == []


def test_a_server_error_is_retried_and_a_client_error_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "_sleep", lambda s: None)
    answers = iter([(503, {}), (429, {}), (200, {"items": session_records(1)})])
    with fakeserver.serve(lambda *a: next(answers)) as (base, seen):
        done = collect.collect_all(http_source(base, max_retries=3, retry_wait_seconds=1), tmp_path)
    assert done[0]["records"] == 1 and len(seen) == 3
    with fakeserver.serve(lambda *a: (404, {})) as (base, seen):
        with pytest.raises(CollectError, match="HTTP 404"):
            collect.collect_all(http_source(base, max_retries=3, retry_wait_seconds=1, name="other"), tmp_path)
    assert len(seen) == 1


@pytest.mark.parametrize(
    "payload,fragment",
    [
        ({"items": []}, "returned no records"),
        ({"things": [1]}, "no list of records at 'items'"),
        ({"items": ["text"]}, "record 1 is not a JSON object"),
        ({"items": {"a": 1}}, "no list of records at 'items'"),
    ],
)
def test_an_answer_that_holds_no_usable_records_stops_the_run(tmp_path, payload, fragment):
    with fakeserver.serve(lambda *a: (200, payload)) as (base, _):
        with pytest.raises(CollectError, match=fragment):
            collect.collect_all(http_source(base), tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_a_post_source_sends_its_body(tmp_path):
    with fakeserver.serve(lambda *a: (200, {"items": session_records(1)})) as (base, seen):
        collect.collect_all(http_source(base, method="POST", body={"since": "2026-11-01"}), tmp_path)
    assert seen[0]["body"] == {"since": "2026-11-01"}


def test_the_answer_may_be_the_list_itself(tmp_path):
    with fakeserver.serve(lambda *a: (200, session_records(2))) as (base, _):
        done = collect.collect_all(http_source(base, records_path="$"), tmp_path)
    assert done[0]["records"] == 2


# ---- command sources ------------------------------------------------------------------------------------------------------


def command(code, **change):
    block = {"name": "tool", "type": "command", "argv": [sys.executable, "-c", code], "format": "json", "records_path": "$", "timeout_seconds": 20}
    block.update(change)
    return {"sources": [block]}


def test_a_command_source_prints_json_or_json_lines(tmp_path):
    sessions = json.dumps(session_records(2))
    done = collect.collect_all(command(f"print({sessions!r})"), tmp_path)
    assert done[0]["records"] == 2
    lines = "\\n".join(json.dumps(r) for r in session_records(3))
    done = collect.collect_all(command(f"print('{lines}')", name="lines", format="jsonl"), tmp_path)
    assert done[0]["records"] == 3


@pytest.mark.parametrize(
    "code,fragment",
    [
        ("raise SystemExit(3)", "exited with status 3"),
        ("print('not json')", "not valid json"),
        ("print('[]')", "returned no records"),
        ("import time; time.sleep(30)", "timed out"),
    ],
)
def test_a_command_that_fails_or_prints_nothing_usable_stops_the_run(tmp_path, code, fragment):
    source = command(code, timeout_seconds=1)
    with pytest.raises(CollectError, match=fragment):
        collect.collect_all(source, tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_a_command_that_is_not_there_stops_the_run(tmp_path):
    source = {"sources": [{"name": "tool", "type": "command", "argv": [str(tmp_path / "missing-program")], "format": "json", "records_path": "$", "timeout_seconds": 5}]}
    with pytest.raises(CollectError, match="could not be started"):
        collect.collect_all(source, tmp_path)


# ---- several sources, and the folder -----------------------------------------------------------------------------


def test_every_source_is_fetched_before_any_is_written(tmp_path):
    settings = {"sources": [command("print('[{\"a\": 1}]')", name="first")["sources"][0], command("raise SystemExit(1)", name="second")["sources"][0]]}
    with pytest.raises(CollectError, match="second"):
        collect.collect_all(settings, tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_only_the_named_sources_are_pulled_and_an_unknown_name_is_an_error(tmp_path):
    settings = {"sources": [command("print('[{\"a\": 1}]')", name="first")["sources"][0], command("print('[{\"b\": 2}]')", name="second")["sources"][0]]}
    assert [d["source"] for d in collect.collect_all(settings, tmp_path, only=["second"])] == ["second"]
    assert not (tmp_path / "first").exists()
    with pytest.raises(ConfigError, match="no source named third"):
        collect.collect_all(settings, tmp_path, only=["third"])


def test_a_file_where_the_source_folder_should_be_is_refused(tmp_path):
    (tmp_path / "tool").write_text("x", encoding="utf-8")
    with pytest.raises(CollectError, match="exists and is not a folder"):
        collect.collect_all(command("print('[{\"a\": 1}]')"), tmp_path)


def test_a_file_that_differs_from_its_own_hash_is_an_integrity_error(tmp_path):
    settings = command("print('[{\"a\": 1}]')")
    done = collect.collect_all(settings, tmp_path)
    [file] = pulled(tmp_path, "tool")
    os.chmod(file, 0o644)
    file.write_text("changed\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="differs"):
        collect.collect_all(settings, tmp_path)
    assert done[0]["status"] == "written"


def test_pulled_sessions_and_local_ones_in_one_folder_are_read_together(tmp_path):
    local = tmp_path / "local.jsonl"
    local.write_text("".join(json.dumps(r) + "\n" for r in data.events()), encoding="utf-8")
    sessions = json.dumps(session_records(2))
    collect.collect_all(command(f"print({sessions!r})", name="cloud"), tmp_path)
    result = ingest.read_log([tmp_path], data.settings())
    assert result.shapes == {"session_events": 1, "session_object": 1}
    assert sorted(c.call_id for c in result.calls) == sorted(["s1:msg-1", "s1:msg-side", "s1:msg-2", "cloud-0:c1", "cloud-0:c2", "cloud-1:c1", "cloud-1:c2"])


