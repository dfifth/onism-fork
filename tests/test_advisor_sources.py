import json
from pathlib import Path
import zipfile

import pytest

from onism.advisor_sources import discover, read
from onism.errors import ConfigError


def write(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_discovery_only_selected_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    path = write(tmp_path / ".codex/sessions/log.jsonl",
                 dict(type="session_meta", payload=dict(id="one")),
                 dict(type="turn_context", payload=dict(model="alpha")),
                 dict(type="response_item", payload=dict(type="message", role="user",
                                                         content=[dict(type="input_text", text="Hello")])),
                 dict(type="event_msg", payload=dict(type="agent_message", message="duplicate")),
                 dict(type="response_item", payload=dict(type="message", role="assistant",
                                                         content=[dict(type="output_text", text="Hi")])),
                 dict(type="event_msg", payload=dict(type="token_count", info=dict(
                     last_token_usage=dict(input_tokens=42, cached_input_tokens=20, output_tokens=3)))))
    write(tmp_path / ".codex/other.jsonl", {})
    write(tmp_path / ".cursor/projects/test/agent-transcripts/log.jsonl", {})
    assert discover(["codex"]) == {"codex": [path]}
    assert set(discover([])) == {"codex", "cursor"}
    with pytest.raises(ConfigError):
        discover(["../../"])
    calls, stats = read([path])
    assert stats["_sessions"] == ["one"]
    c, = calls
    assert (c.model, c.prompt, c.output) == ("alpha", "Hello", "Hi")
    assert (c.input_tokens, c.cached_tokens, c.output_tokens) == (42, 20, 3)


def test_overlapping_branched_exports_and_no_zip_extraction(tmp_path):
    def node(role, text, parent=None):
        return dict(parent=parent, message=dict(author=dict(role=role), content=dict(parts=[text]),
                                                metadata=dict(model_slug="beta")))
    mapping = {"u": node("user", "One"), "a": node("assistant", "First", "u")}
    obj = dict(id="thread", mapping=mapping)
    with zipfile.ZipFile(tmp_path / "export.zip", "w") as archive:
        archive.writestr("conversations.json", json.dumps([obj]))
        archive.writestr("../escaped.json", "no")
    mapping["b"] = node("assistant", "Second", "u")
    mapping["v"] = node("user", "Two", "a")
    mapping["c"] = node("assistant", "Third", "v")
    (tmp_path / "conversations.json").write_text(json.dumps([obj]))
    calls, stats = read([tmp_path])
    assert stats["sessions"] == 1 and stats["duplicates"] == 1 and stats["estimated"] == 3
    assert {c.output for c in calls} == {"First", "Second", "Third"}
    assert "Second" not in str(next(c.messages for c in calls if c.output == "Third"))
    assert not (tmp_path.parent / "escaped.json").exists()


def test_repeated_calls_secrets_and_incomplete(tmp_path):
    row = dict(model="x", prompt="Hello", output="Hello")
    path = write(tmp_path / "logs/calls.jsonl", row, row, dict(row, id="a"), dict(row, id="a"),
                 dict(row, output="ghp_" + "b" * 36))
    with path.open("a") as out:
        out.write("{")
    calls, stats = read([path.parent, path])
    # The credential-like output is masked, so the call is analyzed without its text.
    assert stats["malformed"] == stats["duplicates"] == stats["masked_requests"] == 1 and "credentials" not in stats
    assert stats["excluded"] == 1 and len(calls) == 4
    assert [c.output for c in calls if c.masked] == ["[credential-like text masked]"]


def test_ignore_links(tmp_path):
    path = write(tmp_path / "other.jsonl", dict(prompt="Hello", output="Hi"))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/link.jsonl").symlink_to(path)
    assert not read([tmp_path / "logs"])[0]


def test_examples_mix_with_cache():
    calls, stats = read(["examples/sessions/inbox", "examples/sessions/cloud-export.json"])
    assert stats["sessions"] == 72 and stats["masked_requests"] == 1 and "credentials" not in stats
    assert len(calls) == 186 and stats["estimated"] == 0
    assert any(c.cache_write_tokens and c.cached_tokens for c in calls)


def test_other_conversations_and_langfuse(tmp_path):
    path = write(tmp_path / "mix.jsonl",
                 dict(uuid="a", chat_messages=[dict(sender="human", text="Hello"),
                                              dict(sender="assistant", text="Hi")]),
                 dict(id="b", messages=[dict(type="user", content=[dict(text="Question")]),
                                        dict(type="gemini", content="Answer")]),
                 dict(sessionId="c", history=[dict(message=dict(role="user", content="Ask")),
                                              dict(message=dict(role="assistant", content="Reply"))]),
                 dict(id="d", model="delta", input=[dict(role="user", content="Say hello")],
                      output="Hello", usageDetails=dict(input=12, output=1)))
    calls, stats = read([path])
    assert stats["sessions"] == 4 and stats["estimated"] == 3
    assert {c.prompt for c in calls} == {"Hello", "Question", "Ask", "Say hello"}


def test_missing_values_and_giant_files(tmp_path, monkeypatch):
    from onism import advisor_sources
    write(tmp_path / "good.jsonl", dict(prompt="Hello", output="World"))
    write(tmp_path / "bad.jsonl", dict(prompt="X" * 1000, output="World"))
    monkeypatch.setattr(advisor_sources, "MAX_FILE", 100)
    calls, stats = read([tmp_path])
    assert calls[0].model == "unknown" and calls[0].tokens_estimated
    assert stats["oversized_files"] == 1


def test_segmented_export_ignores_nested_members_and_recovers(tmp_path):
    def segment(uid):
        return json.dumps([dict(id=uid, mapping={
            "u": dict(message=dict(author=dict(role="user"), content=dict(parts=["Ask"]))),
            "a": dict(parent="u", message=dict(author=dict(role="assistant"), content=dict(parts=["Reply"]))),
        })])

    with zipfile.ZipFile(tmp_path / "export.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("conversations-000.json", segment("one"))
        z.writestr("conversations-001.json", "{")
        z.writestr("conversations-002.json", segment("two"))
        z.writestr("conversations_003.json", segment("two"))
        z.writestr("../conversations.json", segment("three"))
    calls, stats = read([tmp_path])
    assert len(calls) == stats["sessions"] == 2
    assert stats["adapters"] == {"chatgpt": 2}
    assert stats["duplicates"] == stats["malformed"] == 1


def test_gemini_journal_updates_and_rewinds(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = write(tmp_path / ".gemini" / "tmp" / "project/chats/session-test.jsonl",
                 dict(sessionId="journal"),
                 dict(id="1", type="user", content=[dict(text="Question")]),
                 dict(id="2", type="gemini", content="Old"),
                 {"$rewindTo": "2"},
                 dict(id="3", type="gemini", content="Incomplete"),
                 dict(id="3", type="gemini", content="Draft", tokens=dict(input=100, cached=30, output=7)),
                 {"$patch": dict(id="3", content="Final")})
    assert discover(["gemini"]) == {"gemini": [path]}
    calls, stats = read([path])
    c, = calls
    assert stats["adapters"] == {"gemini": 1}
    assert (c.output, c.input_tokens, c.cached_tokens, c.output_tokens) == ("Final", 100, 30, 7)


def test_paired_ollama_and_responses_exports(tmp_path):
    paired = dict(id="answer", request=dict(prompt="Explain", model="local"),
                  response=dict(response="A", eval_count=8, prompt_eval_count=32, total_duration=500_000_000))
    path = write(tmp_path / "logs.jsonl", paired, paired,
                 dict(input="Hello", model="other", retry_count=1, latency_ms=300,
                      output=[dict(type="message", content=[dict(type="output_text", text="Hi")])],
                      usage=dict(input_tokens=50, output_tokens=2, input_tokens_details=dict(cached_tokens=20))),
                 dict(id="failed", status_code=500, error="Credentials"),
                 dict(id="failed", status_code=500, error="Credentials"))
    calls, stats = read([path])
    assert stats["duplicates"] == 2 and stats["excluded"] == 1
    assert stats["observations"] == dict(latency_ms_median=400, latency_samples=2,
                                         retry_samples=1, retries=1, failures=1)
    assert stats["adapters"] == {"ollama": 1, "responses": 1}
    assert calls[0].output_tokens == 8
    assert calls[1].cached_tokens == 20
    assert "Credentials" not in str(stats)


def test_opencode_export(tmp_path):
    data = dict(info=dict(id="conversation"), messages=[
        dict(info=dict(role="user", id="u"), parts=[dict(type="text", text="Fix")]),
        dict(info=dict(role="assistant", id="a", modelID="model", time=dict(created=1234000),
                       tokens=dict(input=30, output=10, cache=dict(read=20, write=2))),
             parts=[dict(type="reasoning", text="private"), dict(type="text", text="Done")])])
    c, stats = read([write(tmp_path / "export.json", data)])
    assert stats["adapters"] == {"opencode": 1}
    assert (c[0].timestamp, c[0].input_tokens, c[0].output) == (1234, 52, "Done")


def test_request_id_overlap_and_partial_sessions(tmp_path):
    record = dict(prompt="Hello", model="m", output="World")
    write(tmp_path / "part.jsonl", dict(record, request_id="same"))
    write(tmp_path / "next.jsonl", dict(record, id="same", usage=dict(prompt_tokens=5, completion_tokens=1)),
          dict(record, id="another"), dict(messages=[dict(role="user", content="Unfinished")]))
    calls, stats = read([tmp_path])
    assert len(calls) == 2 and stats["duplicates"] == 1
    assert stats["incomplete_sessions"] == 1
    assert next(c for c in calls if c.call_id == "same").input_tokens == 5


def test_size_limits_are_named_in_the_answer(tmp_path, monkeypatch, capsys):
    """A history made only of files over the per-file limit says so, instead of reading as an empty history."""
    from onism import advisor_sources, cli
    (tmp_path / "big.json").write_text(json.dumps([dict(prompt="X" * 1000, output="World")]))
    monkeypatch.setattr(advisor_sources, "MAX_FILE", 100)
    assert cli.main(["analyze", str(tmp_path), "--monthly", "0", "--non-interactive"]) == 0
    out = capsys.readouterr().out
    assert "per-file limit was not read" in out and "big.json > big.jsonl" in out


def test_a_spent_total_budget_is_not_called_an_oversized_file(tmp_path, monkeypatch):
    from onism import advisor_sources
    write(tmp_path / "a.jsonl", dict(prompt="Hello " * 20, output="World"))
    write(tmp_path / "b.jsonl", dict(prompt="Bye " * 30, output="World"))
    size = (tmp_path / "a.jsonl").stat().st_size
    monkeypatch.setattr(advisor_sources, "MAX_TOTAL", size * 5 // 2)   # reading charges about twice a file's size: room for one
    calls, stats = read([tmp_path])
    assert len(calls) == 1 and not stats.get("oversized_files") and stats["limit_reached"] == 1



def test_a_json_lines_file_over_the_per_file_limit_is_read_a_line_at_a_time(tmp_path, monkeypatch):
    """The same calls and counts as a small file, so a session spread over the file's lines stays whole."""
    from onism import advisor_sources
    import dataclasses
    rows = [dict(id=str(i), model="m", prompt=f"Question {i} " + "x" * 50, output="ok") for i in range(30)]
    write(tmp_path / "big.jsonl", *rows)
    whole = read([tmp_path])
    monkeypatch.setattr(advisor_sources, "STREAM_ABOVE", 100)
    streamed = read([tmp_path])
    assert len(streamed[0]) == 30 and [dataclasses.asdict(c) for c in streamed[0]] == [dataclasses.asdict(c) for c in whole[0]]
    assert streamed[1] == whole[1]


def test_a_streamed_file_still_keeps_the_line_and_total_limits(tmp_path, monkeypatch):
    from onism import advisor_sources
    write(tmp_path / "a.jsonl", *[dict(id=str(i), prompt=f"Q {i}", output="ok") for i in range(50)])
    monkeypatch.setattr(advisor_sources, "STREAM_ABOVE", 10)
    monkeypatch.setattr(advisor_sources, "MAX_FILE", 40)   # every line is longer than this
    calls, stats = read([tmp_path])
    assert not calls and stats["oversized_files"] == 1
    monkeypatch.setattr(advisor_sources, "MAX_FILE", 32 << 20)
    size = (tmp_path / "a.jsonl").stat().st_size
    from collections import Counter
    counts = Counter()
    grown = advisor_sources._streamed_lines(tmp_path / "a.jsonl", size // 2, counts)   # the file grew past what was checked
    assert grown is not None and 0 < len(grown[0]) < 50 and grown[1] <= size // 2 and counts["limit_reached"] == 1
