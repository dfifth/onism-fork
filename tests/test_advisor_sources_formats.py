"""One test group per supported history format. Fixtures under examples/advisor/sources are synthetic and small."""
import json
import shutil
import sqlite3
import types
import zipfile
from pathlib import Path

import pytest

from onism import advisor_sources
from onism.advisor_sources import AGENT_HOME, discover, read

FIX = Path(__file__).resolve().parent.parent / "examples/advisor/sources"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("CODEX_HOME", "XDG_DATA_HOME", advisor_sources.AGENT_ENV):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def put(home, fixture, target):
    shutil.copytree(FIX / fixture, home / target, dirs_exist_ok=True)
    return home / target


def jl(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_agent_project_sessions_usage_sidechains_and_replays(home):
    put(home, "agent-project", AGENT_HOME)
    found = discover(["code"])["code"]
    assert len(found) == 3  # two sessions and one subagent transcript; the .meta.json sidecar is not a candidate
    sidecar = home / AGENT_HOME / "projects/-work-app/6f1c2d3e-0000-4000-8000-000000000001/subagents/agent-a1b2c3d.meta.json"
    assert sidecar.is_file()
    calls, stats = read(found + [sidecar])
    assert len(calls) == 3 and stats["estimated"] == 0
    streamed = next(c for c in calls if c.output.startswith("Looking"))
    # Streamed blocks of one response share a message id: counted once, with the final output count.
    assert (streamed.input_tokens, streamed.cached_tokens, streamed.cache_write_tokens, streamed.output_tokens) == (153, 100, 50, 40)
    assert stats["duplicates"] == 2 and stats["synthetic_responses"] == 2
    cov = stats["coverage"]
    assert cov["analyzed"] == {"code": 3}
    assert cov["branches"]["sidechain_requests"] == 1
    assert cov["deduplicated"]["replayed_across_sessions"] == 2
    assert [e["code"] for e in cov["excluded"]] == ["synthetic_responses"]
    assert cov["skipped_sidecars"] == 1 and cov["adapter_evidence"] == {"session-events": "implementation"}


def test_agent_config_directory_override(home, monkeypatch):
    custom = home / "elsewhere"
    shutil.copytree(FIX / "agent-project/projects", custom / "projects")
    monkeypatch.setenv(advisor_sources.AGENT_ENV, str(custom))
    assert len(discover(["code"])["code"]) == 3


def test_codex_active_and_archived_copies(home):
    put(home, "codex", ".codex")
    found = discover(["codex"])["codex"]
    assert len(found) == 2
    calls, stats = read(found)
    c, = calls
    assert (c.model, c.input_tokens, c.cached_tokens, c.output_tokens) == ("model-gamma", 420, 300, 25)
    assert stats["duplicates"] == 1 and stats["adapters"] == {"codex": 1}


def test_chatgpt_branches_hidden_and_code_nodes():
    calls, stats = read([FIX / "chatgpt"])
    assert {c.output for c in calls} >= {"Recursion is a function calling itself.",
                                          "A function that solves a problem by solving smaller copies of it."}
    assert any(c.output.startswith("def f(n)") for c in calls)
    assert not any("Thinking about code" in str(c.messages) for c in calls)
    assert all(c.model == "model-delta" for c in calls)  # recorded per message, or the conversation default
    assert stats["coverage"]["branches"] == {"branch_points": 1, "alternate_branches": 1}
    assert stats["coverage"]["ambiguity"]["hidden_messages"] == 2


def test_chatgpt_duplicate_exports_count_once(tmp_path):
    shutil.copytree(FIX / "chatgpt", tmp_path / "a")
    shutil.copytree(FIX / "chatgpt", tmp_path / "b")
    one, _ = read([FIX / "chatgpt"])
    calls, stats = read([tmp_path / "a", tmp_path / "b"])
    assert len(calls) == len(one) and stats["duplicates"] == len(one)


def test_conversation_export_branches_and_account_hint(tmp_path):
    calls, stats = read([FIX / "conversation-export"])
    assert [c.output for c in calls] == ["Day one: old town.", "Day one: the harbour.", "Lunch at the market."]
    assert "Day one: the harbour." in str(calls[2].messages) and "old town" not in str(calls[2].messages)
    assert stats["adapters"] == {"conversation-export": 3}
    assert stats["coverage"]["branches"]["branch_points"] == 1
    # A second export under another account is reported as possibly a different account.
    other = json.loads((FIX / "conversation-export/conversations.json").read_text())
    other[0]["account"]["uuid"] = "acct-0002"
    other[0]["uuid"] = "c-0002"
    (tmp_path / "x.json").write_text(json.dumps(other))
    shutil.copy(FIX / "conversation-export/conversations.json", tmp_path / "y.json")
    assert read([tmp_path])[1]["coverage"]["ambiguity"]["multiple_accounts_possible"] is True


def test_takeout_activity_in_zip_and_plain(tmp_path):
    name = "Takeout/My Activity/Gemini Apps/MyActivity.json"
    source = FIX / "gemini-takeout" / name
    with zipfile.ZipFile(tmp_path / "takeout.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, source.read_text())
        z.writestr("Takeout/My Activity/Search/MyActivity.json", "[]")
        z.writestr("Takeout/../My Activity/Gemini Apps/MyActivity.json", "[]")
    for target in ([tmp_path / "takeout.zip"], [FIX / "gemini-takeout"]):
        calls, stats = read(target)
        assert [c.output for c in calls] == ["The capital of France is Paris.", "Madrid."]
        assert "<b>" not in str(calls[0].messages)
        assert stats["incomplete_sessions"] == 1
        amb = stats["coverage"]["ambiguity"]
        assert amb["takeout_without_response"] == 1 and amb["takeout_non_prompt_entries"] == 1
        assert stats["coverage"]["adapter_evidence"] == {"takeout-gemini": "inferred"}


def test_opencode_json_tree_with_parts():
    calls, stats = read([FIX / "opencode"])
    c, = calls
    assert (c.model, c.input_tokens, c.cached_tokens, c.cache_write_tokens, c.output_tokens) == ("model-zeta", 1420, 500, 20, 50)
    assert c.prompt == "Fix the lint error" and c.output == "Removed the unused import."
    assert "private reasoning" not in str(c.messages) + c.output
    assert stats["adapters"] == {"opencode-storage": 1} and stats["excluded"] == 0


def make_opencode_db(path, v1=True):
    con = sqlite3.connect(path)
    if v1:
        con.executescript("create table session(id text, time_created int); create table message(id text, session_id text, time_created int, data text);"
                          "create table part(id text, message_id text, session_id text, time_created int, data text);"
                          "create table credential(id text, secret text);")
        con.execute("insert into credential values ('c', 'must-never-be-read')")
        con.execute("insert into session values ('ses_9', 1)")
        con.execute("insert into message values ('msg_u', 'ses_9', 1, ?)", (json.dumps(dict(role="user", time=dict(created=1750000000000))),))
        con.execute("insert into message values ('msg_a', 'ses_9', 2, ?)", (json.dumps(dict(
            role="assistant", modelID="model-zeta", time=dict(created=1750000001000),
            tokens=dict(input=100, output=20, reasoning=0, cache=dict(read=10, write=0)))),))
        con.execute("insert into part values ('p1', 'msg_u', 'ses_9', 1, ?)", (json.dumps(dict(type="text", text="List files")),))
        con.execute("insert into part values ('p2', 'msg_a', 'ses_9', 2, ?)", (json.dumps(dict(type="text", text="Two files.")),))
        con.execute("insert into part values ('p3', 'msg_a', 'ses_9', 3, 'not json')")
    else:
        con.executescript("create table session_v2(id text); create table session_message(id text);")
    con.commit()
    con.close()


def test_opencode_sqlite_store_read_only(home):
    folder = home / ".local/share/opencode"
    folder.mkdir(parents=True)
    make_opencode_db(folder / "opencode.db")
    assert discover(["opencode"]) == {"opencode": [folder / "opencode.db"]}
    calls, stats = read([folder / "opencode.db"])
    c, = calls
    assert (c.prompt, c.output, c.input_tokens, c.cached_tokens) == ("List files", "Two files.", 110, 10)
    assert stats["adapters"] == {"opencode-db": 1} and stats["malformed"] == 1  # the broken part only


def test_opencode_new_generation_database_is_reported_not_guessed(tmp_path):
    make_opencode_db(tmp_path / "opencode.db", v1=False)
    calls, stats = read([tmp_path])
    assert not calls and stats["unsupported_database"] == 1
    assert stats["coverage"]["excluded"][0]["code"] == "unsupported_database"


def test_vscode_chat_sessions_json_and_append_log(home):
    put(home, "copilot-chat", ".config/Code/User")
    found = discover(["copilot-chat"])["copilot-chat"]
    assert len(found) == 2
    calls, stats = read(found)
    assert {c.output for c in calls} == {"Renamed it to load_rows.", "It waits and retries."}
    assert {c.model for c in calls} == {"model-eta", "model-theta"}  # the append log's model update was applied
    assert stats["adapters"] == {"copilot-chat": 2}
    assert stats["coverage"]["sources_found"] == {"copilot-chat": 2}


def test_vscode_paths_follow_platform(home, monkeypatch):
    monkeypatch.setattr(advisor_sources.sys, "platform", "darwin")
    mac = advisor_sources._roots()["copilot-chat"][0][0]
    assert mac == home / "Library/Application Support/Code/User/workspaceStorage"
    monkeypatch.setattr(advisor_sources.sys, "platform", "linux")
    # A stand-in for the os module, so that only this module sees a Windows layout and path classes stay native.
    monkeypatch.setattr(advisor_sources, "os", types.SimpleNamespace(
        name="nt", getenv=lambda key, default=None: str(home / "Roaming") if key == "APPDATA" else None))
    assert advisor_sources._roots()["roo"][0][0] == home / "Roaming/Code/User/globalStorage/rooveterinaryinc.roo-cline/tasks"


def test_continue_dev_data_conversations_and_token_metadata(home):
    put(home, "continue", ".continue")
    found = discover(["continue"])["continue"]
    assert {p.name for p in found} == {"chatInteraction.jsonl", "tokensGenerated.jsonl"}
    calls, stats = read(found)
    assert [c.output for c in calls] == ["Done: renamed.", "Added."]
    assert [(m["input_tokens"], m["output_tokens"]) for m in stats["_metadata"]] == [(151, 36), (170, 12)]
    assert stats["coverage"]["metadata_only"] == {"continue": 2}


@pytest.mark.parametrize("app, expected_in", [("cline", 2100), ("roo", 1200)])
def test_task_folders_attach_request_usage(app, expected_in, home):
    calls, stats = read([put(home, app, "scan/" + app)])
    c, = calls
    # Cline reports input without cache tokens; Roo Code reports the whole prompt. Both give the same cache reads.
    assert (c.model, c.input_tokens, c.cached_tokens, c.output_tokens, c.tokens_estimated) == ("model-kappa", expected_in, 900, 80, False)
    assert stats["coverage"]["sources_found"] == {app: 1} and stats["coverage"]["skipped_sidecars"] == 1


def test_task_usage_ignored_when_requests_and_answers_do_not_align(tmp_path):
    task = tmp_path / "tasks/1"
    shutil.copytree(FIX / "cline/tasks/1742000000000", task)
    ui = json.loads((task / "ui_messages.json").read_text())
    ui.append(ui[0])
    (task / "ui_messages.json").write_text(json.dumps(ui))
    calls, stats = read([task])
    assert calls[0].tokens_estimated and stats["coverage"]["ambiguity"]["usage_unmatched_requests"] == 1
    (task / "ui_messages.json").write_text("{")
    assert read([task])[0][0].tokens_estimated


def test_aider_history_and_analytics_log():
    calls, stats = read([FIX / "aider"])
    assert [(c.model, c.input_tokens, c.output_tokens) for c in calls] == [("model-lambda", 1200, 80), ("model-lambda", 1500, 60)]
    assert "print(\"goodbye\")" in calls[0].output
    assert stats["incomplete_sessions"] == 1  # a session that only ran commands has no answer
    assert [(m["adapter"], m["usd"]) for m in stats["_metadata"]] == [("aider-analytics", 0.0123)]
    assert stats["coverage"]["ambiguity"]["approximate_timestamps"] == 1
    with pytest.raises(Exception):
        discover(["aider"])  # project-local files are supplied by the user, never searched for


def test_lmstudio_selected_version_and_generation_stats(home):
    put(home, "lmstudio", ".lmstudio")
    found = discover(["lmstudio"])["lmstudio"]
    calls, stats = read(found)
    c, = calls
    assert (c.model, c.output, c.input_tokens, c.output_tokens) == ("org/model-nu", "Paris.", 24, 14)
    assert stats["coverage"]["branches"] == {"alternate_branches": 1}


def test_mlflow_trace_chat_span_usage_and_errors(tmp_path):
    calls, stats = read([FIX / "mlflow"])
    c, = calls
    assert (c.model, c.prompt, c.output, c.input_tokens, c.output_tokens) == ("model-xi", "Say hello", "Hello!", 11, 3)
    trace = json.loads((FIX / "mlflow/trace.json").read_text())
    trace["data"]["spans"][1]["status"] = dict(code="STATUS_CODE_ERROR")
    (tmp_path / "t.json").write_text(json.dumps(trace))
    calls, stats = read([tmp_path])
    assert not calls and stats["failed_requests"] == 1


def test_ollama_server_log_is_metadata_only(home):
    client = "127.0" + ".0.1"
    lines = [f'[GIN] 2025/07/01 - 10:00:0{n} | {status} |    2.5s |       {client} | POST     "{path}"'
             for n, status, path in ((1, 200, "/api/chat"), (2, 200, "/api/generate"), (3, 500, "/api/chat"),
                                     (4, 200, "/api/tags"), (5, 200, "/api/chat"))]
    lines.insert(2, 'time=2025-07-01T10:00:02.000Z level=INFO source=sched.go msg="loaded runners" count=1')
    work = home / "work"
    work.mkdir()
    (work / "server.log").write_text("\n".join(lines) + "\n")
    (work / "unrelated.log").write_text("hello\n")
    logs = home / ".ollama/logs"
    logs.mkdir(parents=True)
    shutil.copy(work / "server.log", logs / "server.log")
    assert discover(["ollama"]) == {"ollama": [logs / "server.log"]}
    calls, stats = read([work])
    assert not calls and stats["metadata_records"] == 3 and stats["failed_requests"] == 1
    assert all(m["adapter"] == "ollama-log" and m["model"] == "(unknown)" for m in stats["_metadata"])
    assert client not in json.dumps(stats["_metadata"])
    assert stats["coverage"]["metadata_only"] == {"ollama": 3}


def test_api_log_and_app_session_overlap(tmp_path):
    app = {"type": "assistant", "uuid": "a", "parentUuid": "u", "sessionId": "s", "message": dict(
        id="msg_overlap0001", role="assistant", model="m", content=[dict(type="text", text="Answer text")],
        usage=dict(input_tokens=10, output_tokens=4))}
    user = {"type": "user", "uuid": "u", "parentUuid": None, "sessionId": "s", "message": dict(role="user", content="Question text")}
    jl(tmp_path / "app/s.jsonl", user, app)
    # The same provider response in an API log: the shared ID lets it be dropped.
    jl(tmp_path / "api/exact.jsonl", dict(id="msg_overlap0001", model="m", messages=[dict(role="user", content="Question text")],
                                           output="Answer text", usage=dict(prompt_tokens=10, completion_tokens=4)))
    # A log without IDs repeating the same exchange cannot be proven the same request.
    jl(tmp_path / "api/anon.jsonl", dict(model="m2", messages=[dict(role="user", content="Question text")], output="Answer text"))
    calls, stats = read([tmp_path])
    assert len(calls) == 2 and stats["duplicates"] == 1
    cov = stats["coverage"]
    assert cov["ambiguity"]["possible_api_log_overlap"] == 1
    assert cov["deduplicated"]["replayed_across_sessions"] == 1


@pytest.mark.parametrize("name, body", [
    ("conversations.json", "[{"),
    ("a.conversation.json", json.dumps({"messages": [{"versions": "x"}]})),
    ("chatSessions/c.json", json.dumps({"requests": [None], "sessionId": "x"})),
    ("chatSessions/d.jsonl", '{"kind":1,"k":[],"v":1}\n{"kind":0,"v":{}}\n'),
    ("t.json", json.dumps({"data": {"spans": [{"attributes": {"mlflow.spanType": "\"CHAT_MODEL\"", "mlflow.spanInputs": "{"}}]}})),
    ("MyActivity.json", json.dumps([{"header": "Gemini Apps", "title": 5, "time": "x"}])),
    (".aider.chat.history.md", "\x00\xff garbage\n#### no header\n"),
    ("opencode.db", "not a database"),
    ("server.log", "\xff[GIN] broken\n"),
    ("tokens.jsonl", '{"eventName":"tokensGenerated","promptTokens":"x"}\n{"event":"message_send","properties":[],"user_id":1,"time":2}\n'),
])
def test_malformed_input_is_counted_not_fatal(tmp_path, name, body):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", errors="replace")
    calls, stats = read([tmp_path])
    assert not calls and stats["files"] >= 1


def test_linked_history_is_never_followed(tmp_path):
    shutil.copytree(FIX / "lmstudio", tmp_path / "real")
    (tmp_path / "scan").mkdir()
    (tmp_path / "scan/linked").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "scan/file.conversation.json").symlink_to(next((tmp_path / "real").rglob("*.json")))
    assert not read([tmp_path / "scan"])[0]
