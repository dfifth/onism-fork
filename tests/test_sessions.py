"""A folder of logs in any mix of shapes is read by itself, coding sessions included; what cannot be read is named."""

import copy
import json

import pytest

import sessions_data as data
from onism import grade, ingest
from onism.errors import ConfigError, LogFormatError, ReplayError


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def read(tmp_path, records=None, settings=None, name="s.jsonl"):
    write_jsonl(tmp_path / name, data.events() if records is None else records)
    return ingest.read_log([tmp_path / name], settings or data.settings())


def by_id(read_result):
    return {c.call_id: c for c in read_result.calls}


# ---- one transcript, as calls ----------------------------------------------------------------------------------------


def test_every_assistant_message_is_one_call_with_the_conversation_before_it_as_text(tmp_path):
    result = by_id(read(tmp_path))
    assert list(result) == ["s1:msg-1", "s1:msg-side", "s1:msg-2"]
    first, side, last = result["s1:msg-1"], result["s1:msg-side"], result["s1:msg-2"]
    instruction = data.settings()["log"]["session"]["replay_instruction"]
    assert first.messages == (("system", instruction), ("user", "Fix the failing test in parser.py"))
    assert first.output == 'Let me read the file.\n[tool call] Read {"path":"parser.py"}'          # three records, one message; the reasoning is left out
    assert last.messages == (
        ("system", instruction), ("user", "Fix the failing test in parser.py"),
        ("assistant", 'Let me read the file.\n[tool call] Read {"path":"parser.py"}'), ("user", "[tool result] def parse(): return 1"),
    )
    assert last.output == "The test expects 2. I changed it." and last.prompt == "[tool result] def parse(): return 1"
    assert side.output == "There are 120 lines."


def test_a_side_thread_does_not_enter_the_main_thread_when_the_settings_name_the_parent_links(tmp_path):
    result = by_id(read(tmp_path))
    assert "Count the lines" not in json.dumps(result["s1:msg-2"].messages) and "120 lines" not in json.dumps(result["s1:msg-2"].messages)
    assert "Count the lines" in json.dumps(result["s1:msg-side"].messages) and "Let me read the file" in json.dumps(result["s1:msg-side"].messages)
    plain = data.settings()
    del plain["log"]["session"]["id_path"], plain["log"]["session"]["parent_path"]
    in_file_order = by_id(read(tmp_path, settings=plain))
    assert "Count the lines" in json.dumps(in_file_order["s1:msg-2"].messages)             # without the links, file order is all there is


def test_tokens_come_from_the_usage_of_the_message_and_the_cached_part_is_kept_apart(tmp_path):
    result = by_id(read(tmp_path))
    first, last = result["s1:msg-1"], result["s1:msg-2"]
    assert (first.input_tokens, first.cached_tokens, first.output_tokens) == (3 + 200 + 1000, 1000, 60)
    assert (last.input_tokens, last.cached_tokens, last.output_tokens) == (4 + 1300, 1300, 30)
    assert not first.tokens_estimated and first.timestamp == 1793613600.0


def test_the_workflow_follows_the_choice_in_the_settings(tmp_path):
    names = lambda how: {c.call_id: c.workflow for c in read(tmp_path, settings=data.settings(workflow_by=how)).calls}  # noqa: E731
    assert names("tool_or_text") == {"s1:msg-1": "agent-tool", "s1:msg-side": "agent-text", "s1:msg-2": "agent-text"}
    assert names("first_tool") == {"s1:msg-1": "tool-Read", "s1:msg-side": "agent-text", "s1:msg-2": "agent-text"}
    assert set(names("single").values()) == {"agent-step"}


def test_a_prompt_over_the_limit_is_left_out_and_one_at_the_limit_is_not(tmp_path):
    biggest = 2 + 1400                                                            # the side thread's message: 1402 input tokens with its cached part
    kept = read(tmp_path, settings=data.settings(max_prompt_tokens=biggest))
    assert len(by_id(kept)) == 3 and kept.excluded == {}
    cut = read(tmp_path, settings=data.settings(max_prompt_tokens=biggest - 1))
    assert "s1:msg-side" not in by_id(cut) and cut.excluded == {"prompt above log.session.max_prompt_tokens": 1}


def test_without_usage_tokens_are_estimated_from_the_text_and_marked(tmp_path):
    result = read(tmp_path, settings=data.settings(usage={"chars_per_token": 4}))
    call = by_id(result)["s1:msg-1"]
    size = sum(len(t) for _, t in call.messages) + len(call.messages) - 1
    assert call.input_tokens == -(-size // 4) and call.output_tokens == -(-len(call.output) // 4) and call.tokens_estimated and call.cached_tokens == 0
    assert result.tokens_estimated == 3


def test_a_message_without_usage_is_counted_as_left_out_not_guessed(tmp_path):
    records = data.events()
    for r in records:
        if r["uuid"] == "a2-0":
            del r["message"]["usage"]
    result = read(tmp_path, records)
    assert "s1:msg-2" not in by_id(result) and result.excluded == {"message without usage": 1}
    with pytest.raises(LogFormatError, match="message without usage"):
        read(tmp_path, records, settings={**data.settings(), "log": {**data.settings()["log"], "on_unsupported": "stop"}})


def test_records_of_one_message_that_disagree_about_usage_stop_the_run(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "a1-2")["message"]["usage"]["output_tokens"] = 61
    with pytest.raises(LogFormatError, match="report different usage"):
        read(tmp_path, records)


def test_an_image_in_a_tool_result_leaves_out_every_call_that_carries_it(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "u2")["message"]["content"] = [data.tool_result([{"type": "image", "source": "x"}])]
    result = read(tmp_path, records)
    assert list(by_id(result)) == ["s1:msg-1", "s1:msg-side"]
    assert result.excluded == {"non-text part in a tool result (image)": 1}


def test_a_turn_with_only_reasoning_has_no_output_to_grade(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "a2-0")["message"]["content"] = [data.thinking()]
    assert read(tmp_path, records).excluded == {"turn without visible output (reasoning only)": 1}


def test_a_call_needs_a_model(tmp_path):
    records = data.events()
    for r in records:
        r.get("message", {}).pop("model", None)
    with pytest.raises(LogFormatError, match="no model"):
        read(tmp_path, records)


# ---- recognising shapes ----------------------------------------------------------------------------------------------


def test_each_file_is_read_in_the_shape_it_has_and_the_report_says_which(tmp_path):
    write_jsonl(tmp_path / "local.jsonl", data.events())
    (tmp_path / "cloud.json").write_text(json.dumps([data.session_object()]), encoding="utf-8")
    write_jsonl(tmp_path / "plain.jsonl", data.native(3))
    result = ingest.read_log([tmp_path], data.settings())
    assert result.shapes == {"native": 1, "session_object": 1, "session_events": 1}
    assert {s["name"]: (s["shape"], s["calls"]) for s in result.sources} == {"cloud.json": ("session_object", 2), "local.jsonl": ("session_events", 3), "plain.jsonl": ("native", 3)}
    call = by_id(result)["cloud-1:c2"]
    assert call.messages[:2] == (("system", data.settings()["log"]["session"]["replay_instruction"]), ("system", "You are a careful assistant."))
    assert call.output == "Done: x is now count." and call.model == "reference-model" and call.workflow == "agent-text"
    assert by_id(result)["cloud-1:c1"].output == 'Renaming.\n[tool call] Edit {"new":"count","old":"x"}'  # arguments in a canonical order


def test_a_log_mapping_is_used_for_the_files_it_reads_and_the_others_keep_their_shape(tmp_path):
    from test_ingest import BLOCKS_STYLE, blocks_style

    settings = data.settings()
    settings["log"]["mapping"] = BLOCKS_STYLE
    write_jsonl(tmp_path / "gateway.jsonl", [blocks_style(i) for i in range(2)])
    write_jsonl(tmp_path / "local.jsonl", data.events())
    result = ingest.read_log([tmp_path], settings)
    assert result.shapes == {"mapped": 1, "session_events": 1} and len(result.calls) == 5


def test_a_file_in_no_known_shape_stops_the_run_and_names_the_file(tmp_path):
    write_jsonl(tmp_path / "odd.jsonl", [{"hello": "world", "n": 1}])
    with pytest.raises(LogFormatError, match=r"odd\.jsonl: no shape onism knows"):
        ingest.read_log([tmp_path], data.settings())


def test_an_empty_file_is_noted_and_a_folder_with_no_calls_is_an_error(tmp_path):
    (tmp_path / "blank.jsonl").write_text("", encoding="utf-8")
    write_jsonl(tmp_path / "plain.jsonl", data.native(2))
    assert ingest.read_log([tmp_path], data.settings()).shapes == {"empty": 1, "native": 1}
    (tmp_path / "plain.jsonl").unlink()
    with pytest.raises(LogFormatError, match="hold no calls"):
        ingest.read_log([tmp_path], data.settings())


def test_folders_that_start_with_a_dot_are_not_read(tmp_path):
    (tmp_path / ".collect").mkdir()
    write_jsonl(tmp_path / ".collect" / "note.jsonl", [{"not": "a log"}])
    write_jsonl(tmp_path / "plain.jsonl", data.native(2))
    assert [s["name"] for s in ingest.read_log([tmp_path], data.settings()).sources] == ["plain.jsonl"]


# ---- the same session in two places ----------------------------------------------------------------------------------


def test_the_same_session_read_twice_is_counted_once_when_the_settings_say_so_and_stops_the_run_otherwise(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", data.events())
    write_jsonl(tmp_path / "b.jsonl", data.events())
    once = ingest.read_log([tmp_path], data.settings())
    assert len(once.calls) == 3 and once.excluded == {"duplicate of a call read earlier (same id)": 3}
    stop = data.settings()
    stop["log"]["on_duplicate"] = "stop"
    with pytest.raises(LogFormatError, match="duplicate id 's1:msg-1'"):
        ingest.read_log([tmp_path], stop)


# ---- credentials ----------------------------------------------------------------------------------------------------


def key():
    return "sk" + "-" + "a1B2c3D4" * 4


def test_a_call_that_carries_a_credential_is_left_out_stopped_on_or_allowed_as_the_settings_say(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "u2")["message"]["content"] = [data.tool_result(f"API_TOKEN={key()}")]
    left_out = read(tmp_path, records)
    assert list(by_id(left_out)) == ["s1:msg-1", "s1:msg-side"] and left_out.excluded == {"possible credential (api key)": 1}
    stop = data.settings()
    stop["log"]["on_secrets"] = "stop"
    with pytest.raises(LogFormatError, match=r"credential \(api key\)"):
        read(tmp_path, records, settings=stop)
    allow = data.settings()
    allow["log"]["on_secrets"] = "allow"
    assert len(read(tmp_path, records, settings=allow).calls) == 3


def test_a_credential_in_the_first_turn_marks_every_call_after_it(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "u1")["message"]["content"] = f"use password: {'x9' * 12} please"
    with pytest.raises(LogFormatError, match=r"hold no calls \(3 were left out: \{'possible credential \(named secret\)': 3\}\)"):
        read(tmp_path, records)


def test_a_credential_in_a_tool_result_marks_that_call_and_the_ones_after_it_but_not_the_ones_before(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "u2")["message"]["content"] = [data.tool_result(f"token: {key()}")]
    assert sorted(by_id(read(tmp_path, records))) == ["s1:msg-1", "s1:msg-side"]


COMMON_SHAPES = [
    ("-----" + "BEGIN RSA PRIV" + "ATE KEY-----\nMIIE", "private key"),
    ("AK" + "IA" + "ABCDEFGHIJKLMNOP", "cloud access key id"),
    ("gh" + "p_" + "a" * 36, "code host token"),
    ("xo" + "xb-" + "1234567890-abcdef", "chat token"),
    ("Bear" + "er " + "abcdefghij0123456789abcdefgh", "bearer token"),
    ('api_key = "q7Zk' + 'R2mX9vB4tLc8Wp3Hn"', "named secret"),
]


# the ids are the kinds: a test id is written into reports and must not carry a value shaped like a credential
@pytest.mark.parametrize("text,kind", COMMON_SHAPES, ids=[kind for _, kind in COMMON_SHAPES])
def test_the_scan_knows_the_common_shapes(text, kind):
    from onism.sensitive import find_secrets

    assert kind in find_secrets(text)


@pytest.mark.parametrize("text", ["the token budget is large", "password reset flow", "sk-short", "api_key = None", "def parse(): return 1"])
def test_the_scan_leaves_ordinary_text_alone(text):
    from onism.sensitive import find_secrets

    assert find_secrets(text) == []


# ---- the settings -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change,fragment",
    [
        (lambda s: s["log"].pop("on_secrets"), "log.on_secrets"),
        (lambda s: s["log"].update(on_secrets="maybe"), "log.on_secrets must be one of"),
        (lambda s: s["log"].pop("on_duplicate"), "log.on_duplicate"),
        (lambda s: s["log"].update(detect="manual"), "log.detect must be 'auto'"),
        (lambda s: s["log"].update(typo=1), "unknown keys"),
        (lambda s: s["log"]["session"].pop("usage"), "log.session.usage"),
        (lambda s: s["log"]["session"].pop("max_prompt_tokens"), "log.session.max_prompt_tokens"),
        (lambda s: s["log"]["session"].update(max_prompt_tokens=0), "must be >= 1"),
        (lambda s: s["log"]["session"].update(workflow_by="by_mood"), "log.session.workflow_by must be one of"),
        (lambda s: s["log"]["session"].update(replay_instruction="  "), "replay_instruction is empty"),
        (lambda s: s["log"]["session"].update(replay_instruction=None), "not filled in"),
        (lambda s: s["log"]["session"].pop("parent_path"), "go together"),
        (lambda s: s["log"]["session"].update(usage={"input": ["usage.input_tokens"]}), "log.session.usage must be"),
        (lambda s: s["log"]["session"].update(usage={"chars_per_token": 0}), "must be > 0"),
        (lambda s: s["log"]["session"].update(extra=1), "unknown keys"),
    ],
)
def test_settings_that_cannot_work_are_refused_with_the_key_named(tmp_path, change, fragment):
    settings = copy.deepcopy(data.settings())
    change(settings)
    write_jsonl(tmp_path / "s.jsonl", data.events())
    with pytest.raises(ConfigError, match=fragment):
        ingest.read_log([tmp_path / "s.jsonl"], settings)


def test_a_folder_of_plain_calls_needs_no_session_block(tmp_path):
    settings = data.settings()
    del settings["log"]["session"]
    write_jsonl(tmp_path / "plain.jsonl", data.native(2))
    assert len(ingest.read_log([tmp_path], settings).calls) == 2
    write_jsonl(tmp_path / "local.jsonl", data.events())
    with pytest.raises(ConfigError, match="log.session"):
        ingest.read_log([tmp_path], settings)


# ---- the tool_calls grader -----------------------------------------------------------------------------------------------


def call_line(name, **arguments):
    return f"[tool call] {name} {json.dumps(arguments, sort_keys=True, separators=(',', ':'))}"


def test_tool_calls_are_compared_by_name_or_by_name_and_arguments_and_prose_is_ignored():
    names = {"type": "tool_calls", "compare": "names"}
    full = {"type": "tool_calls", "compare": "names_and_arguments"}
    reference = "Reading it.\n" + call_line("Read", path="a.py")
    assert grade.grade(names, "Let me look.\n" + call_line("Read", path="b.py"), reference)
    assert not grade.grade(full, "Let me look.\n" + call_line("Read", path="b.py"), reference)
    assert grade.grade(full, "Different words.\n" + call_line("Read", path="a.py"), reference)
    assert not grade.grade(names, call_line("Grep", pattern="x"), reference)
    assert not grade.grade(names, "No tool needed.", reference)
    assert not grade.grade(full, reference + "\n" + call_line("Grep", pattern="x"), reference)           # an extra call is a difference


def test_the_order_of_parallel_tool_calls_does_not_matter_but_the_calls_do():
    full = {"type": "tool_calls", "compare": "names_and_arguments"}
    one, two = call_line("Read", path="a.py"), call_line("Read", path="b.py")
    assert grade.grade(full, two + "\n" + one, one + "\n" + two)
    assert not grade.grade(full, one + "\n" + one, one + "\n" + two)
    assert not grade.grade({"type": "tool_calls", "compare": "names"}, one, one + "\n" + two)


def test_a_boolean_argument_is_not_the_number_one():
    full = {"type": "tool_calls", "compare": "names_and_arguments"}
    assert not grade.grade(full, call_line("Run", flag=1), call_line("Run", flag=True))


def test_a_reference_without_a_tool_call_cannot_be_graded_this_way():
    with pytest.raises(ReplayError, match="no tool call"):
        grade.grade({"type": "tool_calls", "compare": "names"}, call_line("Read", path="a"), "Just text.")


@pytest.mark.parametrize("spec", [{"type": "tool_calls"}, {"type": "tool_calls", "compare": "sort_of"}, {"type": "tool_calls", "compare": "names", "extra": 1}])
def test_the_tool_calls_grader_needs_a_valid_compare(spec):
    with pytest.raises(ConfigError):
        grade.normalize_spec(spec)


# ---- turns that follow a turn of the same kind, and ids when a file names none ------------------------------------------


def test_an_assistant_turn_straight_after_another_is_left_out_because_a_replay_would_drop_the_first(tmp_path):
    records = [
        data.event("s1", "u1", None, "user", "Hello"),
        data.event("s1", "a1", "u1", "assistant", [data.text("First.")], "msg-1"),
        data.event("s1", "a2", "a1", "assistant", [data.text("Second, with no user turn between.")], "msg-2"),
    ]
    result = read(tmp_path, records)
    assert list(by_id(result)) == ["s1:msg-1"]
    assert result.excluded == {"this turn follows an assistant turn, not a user turn": 1}


def test_two_files_of_one_name_in_different_folders_are_not_one_session(tmp_path):
    settings = data.settings()
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        records = data.events()
        for r in records:
            del r["sessionId"]
        write_jsonl(tmp_path / folder / "same-name.jsonl", records)
    result = ingest.read_log([tmp_path], settings)
    assert len(result.calls) == 6 and result.excluded == {}
    assert sorted({c.call_id.split(":")[0] for c in result.calls}) == ["a/same-name.jsonl", "b/same-name.jsonl"]


def test_a_session_object_without_an_id_is_named_after_its_file_and_position(tmp_path):
    record = data.session_object()
    del record["id"]
    (tmp_path / "x.json").write_text(json.dumps([record, record]), encoding="utf-8")
    result = ingest.read_log([tmp_path / "x.json"], data.settings())
    assert [c.call_id for c in result.calls] == ["x.json#1:c1", "x.json#1:c2", "x.json#2:c1", "x.json#2:c2"]


def test_a_block_of_a_kind_onism_does_not_know_leaves_the_call_out_by_name(tmp_path):
    records = data.events()
    next(r for r in records if r["uuid"] == "a2-0")["message"]["content"] = [data.text("Done."), {"type": "server_tool_result", "data": "x"}]
    result = read(tmp_path, records)
    assert "s1:msg-2" not in by_id(result) and result.excluded == {"content block (server_tool_result)": 1}
    with pytest.raises(LogFormatError, match=r"content block \(server_tool_result\)"):
        read(tmp_path, records, settings={**data.settings(), "log": {**data.settings()["log"], "on_unsupported": "stop"}})


def test_a_turn_with_two_tool_calls_is_named_after_the_first_and_both_lines_are_in_its_answer(tmp_path):
    records = data.events()
    node = next(r for r in records if r["uuid"] == "a1-2")
    node["message"]["content"] = [data.tool_use("Read", path="a.py")]
    records.insert(records.index(node) + 1, data.event("s1", "a1-3", "a1-2", "assistant", [data.tool_use("Grep", pattern="x")], "msg-1", use=data.usage(3, 1000, 200, 60)))
    result = by_id(read(tmp_path, records, settings=data.settings(workflow_by="first_tool")))
    assert result["s1:msg-1"].workflow == "tool-Read"
    assert result["s1:msg-1"].output.splitlines()[-2:] == ['[tool call] Read {"path":"a.py"}', '[tool call] Grep {"pattern":"x"}']


def test_two_user_messages_in_a_row_are_one_message_in_the_prompt(tmp_path):
    records = [
        data.event("s1", "u1", None, "user", "Fix the failing test."),
        data.event("s1", "u2", "u1", "user", [data.text("Also keep the change small.")]),
        data.event("s1", "a1", "u2", "assistant", [data.text("On it.")], "msg-1"),
    ]
    call = by_id(read(tmp_path, records))["s1:msg-1"]
    assert call.messages[1:] == (("user", "Fix the failing test.\n\nAlso keep the change small."),)
    assert call.prompt == "Fix the failing test.\n\nAlso keep the change small."


def test_a_reply_with_fewer_tool_calls_than_the_reference_fails_even_when_the_ones_it_has_match():
    full = {"type": "tool_calls", "compare": "names_and_arguments"}
    one, two = call_line("Read", path="a.py"), call_line("Read", path="b.py")
    assert not grade.grade(full, one, one + "\n" + two)
    assert not grade.grade(full, "No tool.", one)


def test_an_assistant_message_with_no_user_message_before_it_is_left_out_by_name(tmp_path):
    records = [
        data.event("s1", "a0", None, "assistant", [data.text("Resumed.")], "msg-0"),
        data.event("s1", "u1", "a0", "user", "Now fix it"),
        data.event("s1", "a1", "u1", "assistant", [data.text("Fixed.")], "msg-1"),
    ]
    result = read(tmp_path, records)
    assert list(by_id(result)) == ["s1:msg-1"] and result.excluded == {"no user message before this turn": 1}


def test_cached_tokens_in_a_mapped_log_may_equal_the_input_but_not_exceed_it(tmp_path):
    mapping = {"messages": "messages", "output": "output", "input_tokens": "usage.prompt_tokens", "output_tokens": "usage.completion_tokens",
               "model": "model", "id": "id", "cached_tokens": "usage.cached"}
    settings = {"log": {"on_unsupported": "stop", "on_incomplete_last_record": "stop", "mapping": mapping}}
    rows = data.native(2)
    rows[0]["usage"]["cached"] = 20
    rows[1]["usage"]["cached"] = 20
    write_jsonl(tmp_path / "c.jsonl", rows)
    assert [c.cached_tokens for c in ingest.read_log([tmp_path / "c.jsonl"], settings).calls] == [20, 20]
    rows[1]["usage"]["cached"] = 21
    write_jsonl(tmp_path / "c.jsonl", rows)
    with pytest.raises(LogFormatError, match=r"cached_tokens \(21\) is more than input_tokens \(20\)"):
        ingest.read_log([tmp_path / "c.jsonl"], settings)


# ---- a folder that mixes periods -------------------------------------------------------------------------------------


def stamped(workflow, days):
    from onism.logs import Call

    return [Call(call_id=f"{workflow}{d}", model="m", system="", prompt="p", messages=(("user", "p"),), output="o", input_tokens=1, output_tokens=1,
                 timestamp=1793613600.0 + d * 86400, workflow=workflow, accepted=None, tokens_estimated=False) for d in days]






