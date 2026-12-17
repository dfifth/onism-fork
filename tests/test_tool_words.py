"""A session format whose tool calls are blocks of another type and whose tool results are messages of their own role.

The records are invented; they have the structure of a public set of real agent sessions (a message wrapped in an event, a
`toolCall` block, a `toolResult` message, usage with `cacheRead` and `cacheWrite`) and none of its content.
"""

import json

import pytest

import sessions_data as data
from onism import cli, ingest, sessions
from onism.errors import ConfigError, LogFormatError


def usage(inp, out, read=0, write=0):
    return {"input": inp, "output": out, "cacheRead": read, "cacheWrite": write, "totalTokens": inp + out + read + write, "cost": {"input": 0.0, "output": 0.0, "total": 0.0}}


def event(kind, rid, parent, message, stamp):
    return {"type": kind, "id": rid, "parentId": parent, "timestamp": stamp, "message": message}


def pi_like(sid="p1"):
    """user, assistant (reasoning, text and a tool call), tool result, assistant (text), user, a failed request, a reasoning-only reply."""
    t = "2026-11-02T10:0%d:00Z"
    return [
        {"type": "session", "version": 3, "id": sid, "timestamp": t % 0, "cwd": "/work"},
        event("message", "e1", None, {"role": "user", "content": [{"type": "text", "text": "Fix the failing test in parser.py"}], "timestamp": 1}, t % 1),
        event("message", "e2", "e1", {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "I should look at the file first"}, {"type": "text", "text": "Let me read it."},
            {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": "parser.py"}}],
            "usage": usage(120, 30, 400, 50), "stopReason": "toolUse", "model": "model-a", "timestamp": 2}, t % 2),
        event("message", "e3", "e2", {"role": "toolResult", "toolCallId": "c1", "toolName": "read", "isError": False,
                                      "content": [{"type": "text", "text": "def parse(x):\n    return x + 1"}], "timestamp": 3}, t % 3),
        event("message", "e4", "e3", {"role": "assistant", "content": [{"type": "text", "text": "The function adds one; the test expects two."}],
                                      "usage": usage(10, 12, 600, 20), "stopReason": "stop", "model": "model-a", "timestamp": 4}, t % 4),
        event("message", "e5", "e4", {"role": "user", "content": [{"type": "text", "text": "Then change it to add two"}], "timestamp": 5}, t % 5),
        event("message", "e6", "e5", {"role": "assistant", "content": [{"type": "text", "text": "Let me"}], "usage": usage(0, 0), "stopReason": "error", "errorMessage": "overloaded", "model": "model-a", "timestamp": 6}, t % 6),
        event("message", "e7", "e5", {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}], "usage": usage(8, 9, 700, 0), "stopReason": "stop", "model": "model-a", "timestamp": 7}, t % 7),
        event("message", "e8", "e5", {"role": "assistant", "content": [{"type": "text", "text": "Done: it now adds two."}],
                                      "usage": usage(8, 14, 700, 0), "stopReason": "stop", "model": "model-a", "timestamp": 8}, t % 8),
    ]


USAGE = {"input": ["usage.input"], "cached": ["usage.cacheRead"], "cache_write": ["usage.cacheWrite"], "output": ["usage.output"]}


def settings(**session):
    s = data.settings(usage=USAGE, timestamp_path="timestamp", id_path="id", parent_path="parentId", non_text="placeholder", **session)
    return s


def folder_with(tmp_path, records, name="in"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return folder


TOOLS = {"tool_call_types": ["toolCall"], "tool_result_roles": ["toolResult"]}


def test_tool_calls_and_results_in_this_format_are_read_as_the_lines_a_model_would_see(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings(**TOOLS))
    assert [c.call_id for c in read.calls] == ["p.jsonl:2", "p.jsonl:4", "p.jsonl:8"]
    first, second, third = read.calls
    assert first.output == 'Let me read it.\n[tool call] read {"path":"parser.py"}' and first.workflow == "agent-tool"
    assert second.messages[-1] == ("user", "[tool result] def parse(x):\n    return x + 1") and second.workflow == "agent-text"
    assert [role for role, _ in second.messages] == ["system", "user", "assistant", "user"]
    assert (first.input_tokens, first.cached_tokens, first.cache_write_tokens, first.output_tokens) == (570, 400, 50, 30)
    assert (third.input_tokens, third.cached_tokens, third.cache_write_tokens, third.output_tokens) == (708, 700, 0, 14)


def test_a_failed_request_and_a_reply_of_reasoning_only_are_left_out_and_say_why(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings(**TOOLS))
    assert read.excluded == {"the usage counts no input tokens (a request that failed or was aborted)": 1, "turn without visible output (reasoning only)": 1}
    assert len(read.calls) == 3


def test_without_the_two_settings_the_same_file_loses_its_tool_calls_and_the_results_that_follow(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings())
    assert len(read.calls) == 1
    assert read.excluded["the answer holds a part that is not text (toolCall)"] == 1
    assert read.excluded["this turn follows an assistant turn, not a user turn"] == 1


RESULT = 3     # index of the tool result among the records of pi_like()
CALLER = 2     # index of the assistant message that makes the tool call


def test_an_image_in_a_tool_result_is_a_placeholder_when_the_settings_say_so(tmp_path):
    records = pi_like()
    records[RESULT]["message"]["content"] = [{"type": "text", "text": "screenshot taken"}, {"type": "image", "data": "x", "mimeType": "image/png"}]
    read = ingest.read_log([folder_with(tmp_path, records)], settings(**TOOLS))
    answered = next(c for c in read.calls if "adds one" in c.output)
    assert answered.messages[-1] == ("user", "[tool result] screenshot taken\n[image omitted]")
    assert read.replaced == {"image": 1}


def test_an_image_in_a_tool_result_stops_the_turns_after_it_when_the_settings_do_not_allow_a_placeholder(tmp_path):
    records = pi_like()
    records[RESULT]["message"]["content"] = [{"type": "text", "text": "screenshot taken"}, {"type": "image", "data": "x", "mimeType": "image/png"}]
    strict = data.settings(usage=USAGE, timestamp_path="timestamp", id_path="id", parent_path="parentId", non_text="unsupported", **TOOLS)
    read = ingest.read_log([folder_with(tmp_path, records)], strict)
    assert not any("adds one" in c.output for c in read.calls)
    assert any("image" in reason for reason in read.excluded)


def test_a_tool_result_message_is_a_user_turn_the_reply_after_it_answers(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings(**TOOLS))
    answered = next(c for c in read.calls if "adds one" in c.output)
    assert [r for r, _ in answered.messages][-2:] == ["assistant", "user"] and answered.messages[-1][1].startswith("[tool result]")


@pytest.mark.parametrize("key,value,fragment", [
    ("tool_call_types", [], "non-empty list of different"),
    ("tool_call_types", "toolCall", "non-empty list of different"),
    ("tool_call_types", ["toolCall", "toolCall"], "different"),
    ("tool_call_types", [""], "non-empty"),
    ("tool_call_types", [1], "non-empty"),
    ("tool_call_types", ["text"], "a block type onism already reads"),
    ("tool_call_types", ["tool_result"], "a block type onism already reads"),
    ("tool_result_roles", ["user"], "a role onism already reads"),
    ("tool_result_roles", ["assistant"], "a role onism already reads"),
    ("tool_result_roles", ["system"], "a role onism already reads"),
    ("tool_result_roles", [], "non-empty list of different"),
])
def test_the_two_settings_refuse_what_cannot_work(key, value, fragment):
    s = settings()
    s["log"]["session"][key] = value
    with pytest.raises(ConfigError, match=fragment):
        sessions.load_session(s)


def test_the_two_settings_load_as_tuples_and_default_to_the_one_format_onism_knew():
    plain = sessions.load_session(settings())
    assert plain.tool_call_types == ("tool_use",) and plain.tool_result_roles == ()
    given = sessions.load_session(settings(**TOOLS))
    assert given.tool_call_types == ("toolCall",) and given.tool_result_roles == ("toolResult",)


@pytest.mark.parametrize("name,broken", [
    ("nameless", {"type": "toolCall", "id": "c1", "arguments": {}}),
    ("empty-name", {"type": "toolCall", "id": "c1", "name": "", "arguments": {}}),
    ("text-arguments", {"type": "toolCall", "id": "c1", "name": "read", "arguments": "path"}),
])
def test_a_tool_call_without_a_name_or_with_arguments_that_are_not_an_object_stops_the_read(tmp_path, name, broken):
    records = pi_like()
    records[CALLER]["message"]["content"][2] = broken
    with pytest.raises(LogFormatError, match="needs a name and an input object"):
        ingest.read_log([folder_with(tmp_path, records, name)], settings(**TOOLS))






def test_only_a_message_that_names_the_call_it_answers_is_proposed_as_a_tool_result_role(tmp_path):
    records = pi_like()
    records.append(event("message", "e9", "e8", {"role": "note", "content": [{"type": "text", "text": "a side note"}], "timestamp": 9}, "2026-11-02T10:09:00Z"))
    records.append(event("message", "e10", "e9", {"role": "bashExecution", "command": "ls", "output": "x", "content": []}, "2026-11-02T10:10:00Z"))
    types, roles = sessions.propose_tool_words([folder_with(tmp_path, records)])
    assert roles == ["toolResult"] and types == ["toolCall"]


def test_a_block_is_proposed_as_a_tool_call_only_when_it_has_a_name_and_arguments_and_sits_in_an_assistant_message(tmp_path):
    records = pi_like()
    records[CALLER]["message"]["content"].append({"type": "widget", "name": "w", "arguments": {}})
    records[CALLER]["message"]["content"].append({"type": "gadget", "arguments": {}})                 # no name
    records[CALLER]["message"]["content"].append({"type": "gizmo", "name": "g"})                      # no arguments
    records[RESULT]["message"]["content"].append({"type": "sprocket", "name": "s", "arguments": {}})  # in a tool result, not an assistant message
    types, _ = sessions.propose_tool_words([folder_with(tmp_path, records)])
    assert types == ["toolCall", "widget"]




@pytest.mark.parametrize("spelling", ["toolCallId", "tool_call_id", "tool_use_id", "toolUseId", "TOOL_CALL_ID"])
def test_a_tool_result_role_is_found_whatever_the_case_and_underscores_of_the_key_that_names_the_call(tmp_path, spelling):
    records = pi_like()
    message = records[RESULT]["message"]
    message[spelling] = message.pop("toolCallId")
    _, roles = sessions.propose_tool_words([folder_with(tmp_path, records)])
    assert roles == ["toolResult"]


def test_a_message_of_a_role_onism_already_reads_is_never_proposed_as_a_tool_result_role(tmp_path):
    records = pi_like()
    records[1]["message"]["toolCallId"] = "c1"          # a user message that happens to carry such a key
    records[CALLER]["message"]["tool_use_id"] = "c1"    # and an assistant message
    records[RESULT]["message"]["toolCallId"] = "c1"
    _, roles = sessions.propose_tool_words([folder_with(tmp_path, records)])
    assert roles == ["toolResult"]


def test_a_block_of_a_type_onism_already_reads_is_not_proposed_as_a_tool_call_type(tmp_path):
    records = pi_like()
    records[CALLER]["message"]["content"] += [{"type": "tool_use", "id": "u1", "name": "bash", "input": {"cmd": "ls"}},
                                              {"type": "text", "name": "t", "arguments": {}}, {"type": "tool_result", "name": "r", "input": {}}]
    types, _ = sessions.propose_tool_words([folder_with(tmp_path, records)])
    assert types == ["toolCall"]


def test_a_tool_call_block_in_a_user_message_is_not_a_tool_call(tmp_path):
    records = pi_like()
    records[1]["message"]["content"].append({"type": "toolCall", "id": "c9", "name": "read", "arguments": {"path": "x"}})
    read = ingest.read_log([folder_with(tmp_path, records)], settings(**TOOLS))
    assert read.replaced == {"toolCall": 1}
    assert all("[tool call] read {\"path\":\"x\"}" not in text for call in read.calls for _, text in call.messages)


def test_a_message_that_counts_one_input_token_is_read_and_one_that_counts_none_is_not(tmp_path):
    records = pi_like()
    records[CALLER]["message"]["usage"] = usage(1, 30)
    read = ingest.read_log([folder_with(tmp_path, records)], settings(**TOOLS))
    assert [c.input_tokens for c in read.calls] == [1, 630, 708]


# ---- reasoning blocks in the prompts of later calls ---------------------------------------------------------------------------


def test_reasoning_is_left_out_of_the_prompts_unless_the_settings_say_to_include_it(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings(**TOOLS))
    assert all("[reasoning]" not in text for call in read.calls for _, text in call.messages)
    assert all("[reasoning]" not in call.output for call in read.calls)


def test_included_reasoning_sits_before_the_text_of_its_turn_in_later_prompts_and_never_in_the_answer(tmp_path):
    read = ingest.read_log([folder_with(tmp_path, pi_like())], settings(reasoning="include", **TOOLS))
    first, second, third = read.calls
    assert first.output == 'Let me read it.\n[tool call] read {"path":"parser.py"}'         # the answered turn keeps its reasoning to itself
    assert first.messages == tuple(m for m in first.messages if "[reasoning]" not in m[1])
    assert second.messages[2] == ("assistant", '[reasoning] I should look at the file first\nLet me read it.\n[tool call] read {"path":"parser.py"}')
    assert third.messages[-2] == ("assistant", "The function adds one; the test expects two.")      # no reasoning in that turn, none shown


def test_a_turn_of_reasoning_only_is_part_of_the_history_when_reasoning_is_included_and_still_not_an_answer(tmp_path):
    records = pi_like()
    # the reply that has reasoning only (e7) comes before the one that is answered (e8) in the same thread
    read = ingest.read_log([folder_with(tmp_path, records)], settings(reasoning="include", **TOOLS))
    assert read.excluded["turn without visible output (reasoning only)"] == 1
    assert len(read.calls) == 3


def test_included_reasoning_is_scanned_for_credentials_like_the_rest_of_the_prompt(tmp_path):
    records = pi_like()
    key = "ghp_" + "Q7zK2mX9vB4tLc8Wp3Hn5Ry6Td1Fs0AaGjUe"
    records[CALLER]["message"]["content"][0]["thinking"] = "the token is " + key
    kept = ingest.read_log([folder_with(tmp_path, records, "a")], settings(reasoning="omit", **TOOLS))
    gone = ingest.read_log([folder_with(tmp_path, records, "b")], settings(reasoning="include", **TOOLS))
    assert len(kept.calls) == 3 and [c.call_id for c in gone.calls] == ["p.jsonl:2"]      # the call that makes the reasoning keeps it to itself
    assert sum(n for reason, n in gone.excluded.items() if "credential" in reason) == 2


def test_the_reasoning_setting_takes_two_words_and_nothing_else():
    assert sessions.load_session(settings()).reasoning == "omit"
    assert sessions.load_session(settings(reasoning="include")).reasoning == "include"
    with pytest.raises(ConfigError, match="reasoning must be one of omit, include"):
        sessions.load_session(settings(reasoning="yes"))


def test_a_redacted_reasoning_block_adds_nothing_to_later_prompts_even_if_it_carries_a_text_key(tmp_path):
    records = pi_like()
    records[CALLER]["message"]["content"][0] = {"type": "redacted_thinking", "thinking": "text that should never be shown", "data": "xyz"}
    read = ingest.read_log([folder_with(tmp_path, records)], settings(reasoning="include", **TOOLS))
    assert all("never be shown" not in text and "[reasoning]" not in text for call in read.calls for _, text in call.messages)
