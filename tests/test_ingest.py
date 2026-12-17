"""Reading logs of other shapes: mappings, many files, CSV, gzip, and what is left out or refused."""

import gzip
import json

import pytest

from onism import cli, ingest, logs
from onism.errors import ConfigError, LogFormatError


def settings_with(mapping, **log):
    return {"log": {"on_unsupported": "stop", "on_incomplete_last_record": "stop", "mapping": mapping, **log}}


BLOCKS_STYLE = {
    "system": "system",
    "messages": "messages",
    "output": "content.0.text",
    "model": "model",
    "input_tokens": "usage.input_tokens",
    "output_tokens": "usage.output_tokens",
    "id": "id",
    "workflow": "metadata.feature",
    "timestamp": "created_at",
}


def blocks_style(i=0, **over):
    record = {
        "id": f"msg-{i}",
        "model": "model-a",
        "system": "Classify the ticket.",
        "messages": [{"role": "user", "content": [{"type": "text", "text": f"Ticket {i}: refund please"}]}],
        "content": [{"type": "text", "text": "billing"}],
        "usage": {"input_tokens": 40, "output_tokens": 2},
        "metadata": {"feature": "triage"},
        "created_at": "2026-11-02T10:00:00Z",
    }
    record.update(over)
    return record


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_a_log_with_a_top_level_system_string_and_content_blocks_is_read_through_its_mapping(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1)])
    call = ingest.read_log([path], settings_with(BLOCKS_STYLE)).calls[0]
    assert call.system == "Classify the ticket." and call.prompt == "Ticket 1: refund please"
    assert call.messages == (("system", "Classify the ticket."), ("user", "Ticket 1: refund please"))
    assert (call.output, call.input_tokens, call.output_tokens, call.workflow, call.call_id) == ("billing", 40, 2, "triage", "msg-1")
    assert call.timestamp == 1793613600.0


def test_the_same_log_is_refused_by_the_native_shape(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1)])
    with pytest.raises(LogFormatError, match="a.jsonl line 1: no output \\(looked at output, choices.0.message.content\\)"):
        ingest.read_log([path], None)


def test_the_first_present_path_wins_and_a_null_falls_through(tmp_path):
    mapping = {**BLOCKS_STYLE, "output": ["answer", "content.0.text"]}
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1, answer=None), blocks_style(2, answer="bug")])
    calls = ingest.read_log([path], settings_with(mapping)).calls
    assert [c.output for c in calls] == ["billing", "bug"]
    swapped = {**BLOCKS_STYLE, "output": ["content.0.text", "answer"]}
    assert [c.output for c in ingest.read_log([path], settings_with(swapped)).calls] == ["billing", "billing"]


def test_a_negative_index_counts_from_the_end():
    assert ingest.get_path({"a": [1, 2, 3]}, "a.-1") == (True, 3)
    assert ingest.get_path({"a": [1, 2, 3]}, "a.3") == (False, None)
    assert ingest.get_path({"a": [1, 2, 3]}, "a.x") == (False, None)
    assert ingest.get_path({"a": {"0": "k"}}, "a.0") == (True, "k")


def test_role_aliases_and_custom_message_keys_read_other_conversation_shapes(tmp_path):
    record = {
        "contents": [{"who": "human", "parts": [{"text": "hello there"}]}, {"who": "ai", "parts": [{"text": "hi"}]},
                     {"who": "human", "parts": [{"text": "second question"}]}],
        "reply": "an answer", "model": "m", "tin": 9, "tout": 3,
    }
    mapping = {"messages": "contents", "message_role": "who", "message_content": "parts", "output": "reply", "model": "model",
               "input_tokens": "tin", "output_tokens": "tout"}
    path = write_jsonl(tmp_path / "g.jsonl", [record])
    settings = settings_with(mapping, role_aliases={"human": "user", "ai": "assistant"})
    call = ingest.read_log([path], settings).calls[0]
    assert call.messages == (("user", "hello there"), ("assistant", "hi"), ("user", "second question"))
    assert call.prompt == "second question"
    with pytest.raises(LogFormatError, match="unknown role 'human'.*log.role_aliases"):
        ingest.read_log([path], settings_with(mapping))


def test_a_prompt_and_completion_log_reads_as_one_user_message(tmp_path):
    mapping = {"prompt": "input", "system": {"const": "You label tickets."}, "output": "completion", "model": {"const": "gpt-x"},
               "input_tokens": "n_in", "output_tokens": "n_out", "workflow": "task"}
    path = write_jsonl(tmp_path / "p.jsonl", [{"input": "Ticket 4", "completion": "bug", "n_in": 7, "n_out": 1, "task": "triage"}])
    call = ingest.read_log([path], settings_with(mapping)).calls[0]
    assert call.messages == (("system", "You label tickets."), ("user", "Ticket 4"))
    assert call.model == "gpt-x" and call.call_id == "p.jsonl:1"


def test_token_counts_can_be_estimated_from_text_and_the_call_says_so(tmp_path):
    mapping = {**BLOCKS_STYLE, "input_tokens": {"chars_per_token": 4}, "output_tokens": {"chars_per_token": 4}}
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1)])
    read = ingest.read_log([path], settings_with(mapping))
    call = read.calls[0]
    text = "Classify the ticket.\nTicket 1: refund please"
    assert call.input_tokens == -(-len(text) // 4) and call.output_tokens == 2 and call.tokens_estimated
    assert read.tokens_estimated == 1
    plain = ingest.read_log([path], settings_with(BLOCKS_STYLE)).calls[0]
    assert plain.tokens_estimated is False


def test_a_rating_becomes_accepted_rejected_or_unknown(tmp_path):
    mapping = {**BLOCKS_STYLE, "accepted": {"path": "feedback.thumb", "accept": ["up"], "reject": ["down"]}}
    records = [blocks_style(1, feedback={"thumb": "up"}), blocks_style(2, feedback={"thumb": "down"}),
               blocks_style(3, feedback={"thumb": "meh"}), blocks_style(4)]
    calls = ingest.read_log([write_jsonl(tmp_path / "a.jsonl", records)], settings_with(mapping)).calls
    assert [c.accepted for c in calls] == [True, False, None, None]
    with pytest.raises(ConfigError, match="both accepted and rejected"):
        ingest.load_mapping(settings_with({**BLOCKS_STYLE, "accepted": {"path": "x", "accept": [1], "reject": [1]}}))


def test_milliseconds_are_converted_only_when_the_settings_say_so(tmp_path):
    mapping = {**BLOCKS_STYLE, "timestamp": "ms"}
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1, ms=1793613600000)])
    assert ingest.read_log([path], settings_with(mapping, timestamp_unit="milliseconds")).calls[0].timestamp == 1793613600.0
    assert ingest.read_log([path], settings_with(mapping)).calls[0].timestamp == 1793613600000.0


def test_many_files_a_folder_a_pattern_and_gzip_are_one_log(tmp_path):
    folder = tmp_path / "logs"
    (folder / "sub").mkdir(parents=True)
    write_jsonl(folder / "one.jsonl", [blocks_style(1)])
    with gzip.open(folder / "sub" / "two.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(blocks_style(2)) + "\n")
    (folder / "sub" / "three.json").write_text(json.dumps([blocks_style(3), blocks_style(4)]), encoding="utf-8")
    (folder / "notes.txt").write_text("not a log", encoding="utf-8")
    settings = settings_with(BLOCKS_STYLE)
    read = ingest.read_log([folder], settings)
    assert sorted(c.call_id for c in read.calls) == ["msg-1", "msg-2", "msg-3", "msg-4"]
    assert {s["name"]: s["records"] for s in read.sources} == {"one.jsonl": 1, "sub/three.json": 2, "sub/two.jsonl.gz": 1}
    by_pattern = ingest.read_log([str(folder / "**" / "*.jsonl*")], settings)
    assert sorted(c.call_id for c in by_pattern.calls) == ["msg-1", "msg-2"]


def test_a_json_file_with_the_records_under_a_key_needs_records_path(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps({"meta": {}, "data": [blocks_style(1), blocks_style(2)]}), encoding="utf-8")
    assert len(ingest.read_log([path], settings_with(BLOCKS_STYLE, records_path="data")).calls) == 2
    with pytest.raises(LogFormatError, match="usage|messages|input_tokens"):
        ingest.read_log([path], settings_with(BLOCKS_STYLE))  # a lone object is taken as one record, and it is not one
    with pytest.raises(LogFormatError, match="records_path 'nope'"):
        ingest.read_log([path], settings_with(BLOCKS_STYLE, records_path="nope"))


def test_a_csv_export_is_read_with_text_cells_and_empty_cells_as_absent(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text(
        "id,prompt_text,reply,tin,tout,model,ok\n"
        'r1,"Ticket 1, urgent",bug,12,1,m,true\n'
        "r2,Ticket 2,billing,13,2,m,\n",
        encoding="utf-8",
    )
    mapping = {"prompt": "prompt_text", "output": "reply", "input_tokens": "tin", "output_tokens": "tout", "model": "model", "id": "id", "accepted": "ok"}
    calls = ingest.read_log([path], settings_with(mapping)).calls
    assert [(c.call_id, c.prompt, c.input_tokens, c.accepted) for c in calls] == [("r1", "Ticket 1, urgent", 12, True), ("r2", "Ticket 2", 13, None)]
    path.write_text("id,prompt_text,reply,tin,tout,model\nr1,x,y,twelve,1,m\n", encoding="utf-8")
    with pytest.raises(LogFormatError, match="input_tokens must be a non-negative integer"):
        ingest.read_log([path], settings_with(mapping))


def test_tool_calls_and_images_stop_the_run_or_are_left_out_and_counted(tmp_path):
    tool_call = {**blocks_style(2), "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "t"}]}]}
    image = {**blocks_style(3), "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}
    tool_message = {**blocks_style(4), "messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "{}"}]}
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1), tool_call, image, tool_message, blocks_style(5)])
    with pytest.raises(LogFormatError, match="a.jsonl line 2: tool call.*log.on_unsupported"):
        ingest.read_log([path], settings_with(BLOCKS_STYLE))
    read = ingest.read_log([path], {"log": {"on_unsupported": "exclude", "on_incomplete_last_record": "stop", "mapping": BLOCKS_STYLE}})
    assert [c.call_id for c in read.calls] == ["msg-1", "msg-5"]
    assert read.excluded == {"tool call": 1, "non-text content part (image_url)": 1, "tool message": 1}
    assert read.n_records == 5 and read.n_excluded == 3


def test_excluding_never_hides_a_malformed_record(tmp_path):
    broken = blocks_style(2)
    del broken["usage"]
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1), broken])
    with pytest.raises(LogFormatError, match="a.jsonl line 2: no input_tokens"):
        ingest.read_log([path], {"log": {"on_unsupported": "exclude", "on_incomplete_last_record": "stop", "mapping": BLOCKS_STYLE}})


def test_a_call_with_no_text_output_is_unsupported_not_an_empty_answer(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1), blocks_style(2, content=[{"type": "tool_use", "name": "f"}])])
    mapping = {**BLOCKS_STYLE, "output": "content"}
    read = ingest.read_log([path], {"log": {"on_unsupported": "exclude", "on_incomplete_last_record": "stop", "mapping": mapping}})
    assert len(read.calls) == 1 and read.excluded == {"non-text content part (tool_use)": 1}


def test_duplicate_ids_across_files_and_the_same_file_twice_are_refused(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(a, [blocks_style(1)])
    write_jsonl(b, [blocks_style(1)])
    with pytest.raises(LogFormatError, match="duplicate id 'msg-1' \\(first at a.jsonl line 1\\)"):
        ingest.read_log([a, b], settings_with(BLOCKS_STYLE))
    with pytest.raises(LogFormatError, match="given twice"):
        ingest.read_log([a, a], settings_with(BLOCKS_STYLE))


def test_calls_without_an_id_get_one_that_names_their_file_and_line(tmp_path):
    mapping = {k: v for k, v in BLOCKS_STYLE.items() if k != "id"}
    a = write_jsonl(tmp_path / "a.jsonl", [blocks_style(1)])
    b = write_jsonl(tmp_path / "b.jsonl", [blocks_style(1)])
    assert [c.call_id for c in ingest.read_log([a, b], settings_with(mapping)).calls] == ["a.jsonl:1", "b.jsonl:1"]


@pytest.mark.parametrize(
    "block,fragment",
    [
        ({"on_unsupported": "stop"}, "log.mapping"),
        ({"on_unsupported": "skip", "mapping": BLOCKS_STYLE}, "'stop' or 'exclude'"),
        ({"mapping": BLOCKS_STYLE}, "log.on_unsupported"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "outptu": "x"}}, "unknown keys \\['outptu'\\]"),
        ({"on_unsupported": "stop", "mapping": {k: v for k, v in BLOCKS_STYLE.items() if k != "model"}}, "lacks 'model'"),
        ({"on_unsupported": "stop", "mapping": {k: v for k, v in BLOCKS_STYLE.items() if k != "messages"}}, "exactly one of 'messages'"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "prompt": "p"}}, "exactly one of 'messages'"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "model": "a..b"}}, "not a path"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "model": {"chars_per_token": 4}}}, "token fields|apply|applies"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "input_tokens": {"chars_per_token": 0}}}, "> 0"),
        ({"on_unsupported": "stop", "mapping": {**BLOCKS_STYLE, "output": {"const": "x"}}}, "path or a list of paths"),
        ({"on_unsupported": "stop", "mapping": BLOCKS_STYLE, "timestamp_unit": "days"}, "timestamp_unit"),
        ({"on_unsupported": "stop", "mapping": BLOCKS_STYLE, "role_aliases": {"x": "robot"}}, "role_aliases"),
        ({"on_unsupported": "stop", "mapping": "openai"}, "native"),
    ],
)
def test_a_mapping_that_cannot_work_is_refused_before_any_record_is_read(block, fragment):
    with pytest.raises(ConfigError, match=fragment):
        ingest.load_mapping({"log": {"on_incomplete_last_record": "stop", **block}})


def test_no_log_block_means_the_native_shape_and_the_word_native_means_the_same():
    assert ingest.load_mapping({}).native
    assert ingest.load_mapping({"log": {"on_unsupported": "exclude", "on_incomplete_last_record": "stop", "mapping": "native"}}).fields == ingest.NATIVE.fields


def test_unsupported_file_types_missing_paths_and_empty_folders_stop_with_a_reason(tmp_path):
    (tmp_path / "x.txt").write_text("{}", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(LogFormatError, match="cannot tell the format"):
        ingest.read_log([tmp_path / "x.txt"], None)
    with pytest.raises(LogFormatError, match="log not found"):
        ingest.read_log([tmp_path / "nope.jsonl"], None)
    with pytest.raises(LogFormatError, match="holds no"):
        ingest.read_log([empty], None)
    with pytest.raises(LogFormatError, match="matches no log file"):
        ingest.read_log([str(tmp_path / "*.jsonl")], None)
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(LogFormatError, match="not valid UTF-8"):
        ingest.read_log([bad], None)


def test_the_native_shape_still_reads_through_the_single_line_helper():
    raw = {"id": "a", "model": "m", "messages": [{"role": "user", "content": "q"}], "output": "o",
           "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    assert logs.parse_line(json.dumps(raw), 5).call_id == "a"
    del raw["id"]
    assert logs.parse_line(json.dumps(raw), 5).call_id == "line5"


# ---- looking at a log -------------------------------------------------------------------------------------------


def test_the_inventory_lists_paths_with_types_and_the_suggestions_find_the_usual_names(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(i) for i in range(3)])
    inv = ingest.inventory([path], 10)
    assert inv["records"] == 3
    assert inv["paths"]["usage.input_tokens"]["present"] == 3 and "int" in inv["paths"]["usage.input_tokens"]["types"]
    suggestions = ingest.suggest_mapping(inv)
    assert suggestions["input_tokens"] == ["usage.input_tokens"] and suggestions["output_tokens"] == ["usage.output_tokens"]
    assert suggestions["output"] == ["content.0.text"] and suggestions["model"] == ["model"] and suggestions["messages"] == ["messages"]
    assert suggestions["workflow"] == ["metadata.feature"] and suggestions["timestamp"] == ["created_at"]


def test_a_suggestion_needs_the_right_type_not_just_the_name(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [{"model": 5, "usage": {"prompt_tokens": "12"}, "output": ["x"], "messages": "text"}])
    suggestions = ingest.suggest_mapping(ingest.inventory([path], 5))
    assert suggestions["model"] == [] and suggestions["input_tokens"] == [] and suggestions["output"] == [] and suggestions["messages"] == []


def test_the_suggested_draft_reads_the_log_it_was_made_from(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [blocks_style(i) for i in range(3)])
    draft = ingest.mapping_from_suggestions(ingest.suggest_mapping(ingest.inventory([path], 10)))
    read = ingest.read_log([path], settings_with({k: v for k, v in draft.items() if v is not None}))
    assert len(read.calls) == 3 and read.calls[0].output == "billing"  # the system string is not guessed: it is not in the draft
    assert read.calls[0].system == ""








# ---- through the commands ---------------------------------------------------------------------------------------




def test_a_timestamp_is_read_in_the_zone_it_names_and_in_utc_when_it_names_none():
    def stamp(text):
        record = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "output": "ok", "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "timestamp": text}
        return ingest.build_call(record, "x", ingest.NATIVE, "x:1").timestamp

    z = stamp("2026-11-02T10:00:00Z")
    assert z == stamp("2026-11-02T10:00:00+00:00") == stamp("2026-11-02T10:00:00")
    assert z == 1793613600.0                                                         # 2026-11-02 10:00 UTC, computed with the datetime module, not with onism
    assert stamp("2026-11-02T11:00:00+01:00") == z and stamp("2026-11-02T10:00:00-05:00") == z + 5 * 3600
