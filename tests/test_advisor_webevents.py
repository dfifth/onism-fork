"""Saved event pages of a cloud coding-agent session: shapes, de-duplication, notices, page merges and aggregate usage."""
import json

from onism import advisor_report, advisor_sources
from onism.advisor_webevents import CATCH

SID = "11111111-2222-4333-8444-555555555555"
USAGE = dict(input_tokens=3, output_tokens=40, cache_creation_input_tokens=50, cache_read_input_tokens=100,
             cache_creation=dict(ephemeral_1h_input_tokens=0, ephemeral_5m_input_tokens=50), service_tier="standard", speed="standard")


def event(kind, uuid, message, at="2026-12-01T10:00:00Z", **extra):
    inner = dict(message=message, session_id=SID, timestamp=at, **extra)
    return {"created_at": at, kind: {"uuid": uuid, CATCH: inner}}


def user(uuid, content, **extra):
    return event("user", uuid, dict(role="user", content=content), **extra)


def assistant(uuid, block, msg_id="msg_1", **extra):
    return event("assistant", uuid, dict(id=msg_id, model="model-omega", role="assistant", content=[block], stop_reason="tool_use", usage=USAGE),
                 request_id="req_1", **extra)


def page(events, has_more=False):
    return {"ccr": dict(data=events, has_more=has_more, first_id=events[0][next(k for k in events[0] if k in ("user", "assistant", "system"))]["uuid"],
                        last_id="x")}


def at(n):
    return f"2026-12-01T10:{n:02d}:00Z"


def stream():
    return [
        user("u1", "Please sort the list in the invented module", at=at(10)),
        assistant("a1", {"type": "thinking", "thinking": "plan"}, at=at(11)),
        assistant("a2", {"type": "text", "text": "Reading the file."}, at=at(12)),
        assistant("a3", {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "m.py"}}, at=at(13)),
        user("u2", [dict(type="tool_result", tool_use_id="t1", content="def f(): pass", is_error=False)], tool_use_result={}, at=at(14)),
        assistant("a4", {"type": "text", "text": "Done."}, msg_id="msg_2", at=at(15)),
    ]


def read(tmp_path, *docs, lines=False):
    for i, doc in enumerate(docs):
        path = tmp_path / f"p{i}.{'jsonl' if lines else 'json'}"
        path.write_text("".join(json.dumps(e) + "\n" for e in doc) if lines else json.dumps(doc))
    return advisor_sources.read([tmp_path])


def test_page_is_read_with_model_usage_once_per_message(tmp_path):
    calls, stats = read(tmp_path, page(stream()))
    assert len(calls) == 2 and stats["estimated"] == 0
    first = calls[0]
    assert first.model == "model-omega" and (first.output_tokens, first.cached_tokens, first.cache_write_tokens) == (40, 100, 50)
    assert first.input_tokens == 153  # 3 new + 100 cache read + 50 cache write, counted once for three events of one message
    assert stats["adapters"] == {"session-events-web": 2}
    assert stats["duplicates"] >= 0 and stats["coverage"]["real_data_validation"] == {"code-web-export": "small real sample"}


def test_other_shapes_read_the_same(tmp_path):
    base = read(tmp_path, page(stream()))[0]
    for sub, doc, lines in (("a", dict(data=stream()), False), ("b", stream(), True)):
        folder = tmp_path / sub
        folder.mkdir()
        calls, _ = read(folder, doc, lines=lines)
        assert [(c.model, c.input_tokens, c.output_tokens) for c in calls] == [(c.model, c.input_tokens, c.output_tokens) for c in base]


def test_event_uuid_deduplication_and_page_merge(tmp_path):
    events = stream()
    # Newest page first on disk is fine; the second page overlaps the first by two events and adds an older one.
    older = [user("u0", "An earlier invented request", at=at(1)), assistant("a0", {"type": "text", "text": "Earlier answer."}, msg_id="msg_0", at=at(2))]
    calls, stats = read(tmp_path, page(events[2:], has_more=True), page(older + events[:4]))
    assert len(calls) == 3
    assert {c.call_id.split(":")[-1] for c in calls} == {"msg_0", "msg_1", "msg_2"}  # each message once, split ones joined
    single, _ = read(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, page(older + events))
    assert len(single) == 3


def test_notices_replays_and_catchall_events_are_not_requests(tmp_path):
    events = stream()
    noise = [
        user("n1", "[SYSTEM NOTIFICATION - NOT USER INPUT] a background task finished", at=at(16)),
        user("n2", "<system-reminder>invented reminder</system-reminder>", at=at(17)),
        user("n3", "task finished", origin=dict(kind="task-notification", producer="harness"), at=at(18)),
        user("n4", "a replayed prompt", isReplay=True, at=at(19)),
        event("system", "s1", dict(role="system", content="init"), at=at(9)),
        {"created_at": at(20), CATCH: dict(type="prompt_suggestion")},
    ]
    clean, _ = read(tmp_path, page(events))
    folder = tmp_path / "noisy"
    folder.mkdir()
    calls, stats = read(folder, page(events + noise))
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(c.input_tokens, c.output_tokens) for c in clean]
    prompts = " ".join(t for c in calls for _, t in c.messages) + " ".join(c.prompt for c in calls)
    assert "SYSTEM NOTIFICATION" not in prompts and "invented reminder" not in prompts and "replayed prompt" not in prompts


def test_session_usage_block_is_aggregate_metadata_only(tmp_path):
    doc = dict(id="session_x", created_at="2026-12-01T10:00:00Z", updated_at="2026-12-01T11:00:00Z", session_context=dict(model="model-omega"),
               external_metadata=dict(usage=dict(input_tokens=1000, output_tokens=200, cache_read_tokens=5000, cache_write_tokens=300, cost_usd=1.5)))
    calls, stats = read(tmp_path, doc)
    assert calls == [] and stats["metadata_records"] == 1
    meta = stats["_metadata"][0]
    assert meta["kind"] == "aggregate_usage" and meta["usd"] is None and meta["requests"] is None
    assert (meta["input_tokens"], meta["output_tokens"], meta["cached_tokens"], meta["model"]) == (1000, 200, 5000, "model-omega")


def test_two_messages_issued_together_are_both_requests_with_the_same_context(tmp_path):
    """Real pages show parallel tool calls as two assistant messages in a row (own message ids and usage), then the results.
    The pages carry no parent links, so the second one used to be dropped as 'follows an assistant turn'."""
    events = [
        user("u1", "Please sort the list in the invented module", at=at(10)),
        assistant("a1", {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "m.py"}}, msg_id="msg_1", at=at(11)),
        assistant("a2", {"type": "tool_use", "id": "t2", "name": "Read", "input": {"path": "n.py"}}, msg_id="msg_2", at=at(12)),
        user("u2", [dict(type="tool_result", tool_use_id="t1", content="def f(): pass", is_error=False)], tool_use_result={}, at=at(13)),
        user("u3", [dict(type="tool_result", tool_use_id="t2", content="def g(): pass", is_error=False)], tool_use_result={}, at=at(14)),
        assistant("a3", {"type": "text", "text": "Done."}, msg_id="msg_3", at=at(15)),
    ]
    calls, stats = read(tmp_path, page(events))
    assert [c.call_id.split(":", 1)[1] for c in calls] == ["msg_1", "msg_2", "msg_3"]
    assert sum(c.output_tokens for c in calls) == 120 and not stats.get("unsupported")


def test_assistant_events_with_a_container_session_id_are_joined_to_the_server_session(tmp_path):
    """Seen on real pages: user events carry the server's session id, assistant events the container's own id, and each
    assistant event names the user message it answers. Without joining them no answer has a prompt."""
    local = "a48aed6c-0000-4000-8000-000000000001"
    first = user("u1", "Please sort the list in the invented module", at=at(10))
    answer = assistant("a1", {"type": "text", "text": "Sorted."}, at=at(11))
    answer["assistant"][CATCH].update(session_id=local, user_message_uuid="u1", user_message_uuids=["u1"])
    tail = assistant("a2", {"type": "text", "text": "Anything else?"}, msg_id="msg_2", at=at(12))
    tail["assistant"][CATCH]["session_id"] = local
    second = user("u2", "Now reverse it", at=at(13))
    reply = assistant("a3", {"type": "text", "text": "Reversed."}, msg_id="msg_3", at=at(14))
    reply["assistant"][CATCH].update(session_id=local, user_message_uuid="u2")
    calls, stats = read(tmp_path, page([first, answer, tail, second, reply]))
    assert len(calls) == 3 and stats["sessions"] == 1
