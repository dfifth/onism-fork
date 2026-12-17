"""Keys that hold dots, and a request or a reply that a log stored as JSON text: both are what stores of traces write."""

import json

import pytest

from onism import ingest, sessions
from onism.errors import ConfigError, LogFormatError


def settings_with(mapping, **log):
    return {"log": {"on_unsupported": "stop", "on_incomplete_last_record": "stop", "mapping": mapping, **log}}


# ---- keys that hold dots -----------------------------------------------------------------------------------------


def test_a_key_that_holds_dots_is_found_by_writing_its_dots():
    record = {"attributes": {"gen_ai.request.model": "m1", "gen_ai.usage": {"input": 7}}, "items": [{"a.b": 1}]}
    assert ingest.get_path(record, "attributes.gen_ai.request.model") == (True, "m1")
    assert ingest.get_path(record, "attributes.gen_ai.usage.input") == (True, 7)
    assert ingest.get_path(record, "items.0.a.b") == (True, 1)


def test_a_key_written_alone_wins_over_a_longer_key_that_starts_with_it():
    record = {"a": {"b": "nested"}, "a.b": "flat"}
    assert ingest.get_path(record, "a.b") == (True, "nested")
    assert ingest.get_path({"a.b": "flat", "a.b.c": "longer"}, "a.b.c") == (True, "longer")      # "a.b" is a text with nothing inside it, so the longer key is tried


def test_the_shortest_key_that_matches_is_taken_before_a_longer_one():
    record = {"x": 0, "x.y": {"z": "short"}, "x.y.z": "long"}
    assert ingest.get_path(record, "x.y.z") == (True, "short")


def test_a_path_that_is_not_there_is_not_found_whatever_dots_the_keys_hold():
    record = {"attributes": {"gen_ai.request.model": "m1"}}
    assert ingest.get_path(record, "attributes.gen_ai.request") == (False, None)
    assert ingest.get_path(record, "attributes.gen_ai.request.model.more") == (False, None)
    assert ingest.get_path(record, "nope.gen_ai") == (False, None)
    assert ingest.get_path({"a": [1, 2]}, "a.5") == (False, None) and ingest.get_path({"a": [1, 2]}, "a.x") == (False, None)


def test_the_paths_of_a_log_without_dotted_keys_read_as_they_always_did():
    record = {"usage": {"prompt_tokens": 3}, "choices": [{"message": {"content": "hi"}}]}
    assert ingest.get_path(record, "usage.prompt_tokens") == (True, 3)
    assert ingest.get_path(record, "choices.0.message.content") == (True, "hi") and ingest.get_path(record, "choices.-1.message.content") == (True, "hi")


# ---- JSON text ---------------------------------------------------------------------------------------------------


def trace(i=0, **over):
    request = {"model": "model-a", "messages": [{"role": "system", "content": "Classify."}, {"role": "user", "content": f"Ticket {i}: refund please"}], "max_tokens": 200}
    response = {"choices": [{"message": {"role": "assistant", "content": "billing"}}], "usage": {"prompt_tokens": 40, "completion_tokens": 2}}
    record = {"trace_id": f"tr-{i}", "request": json.dumps(request), "response": json.dumps(response), "when_ms": 1797122805421 + i}
    record.update(over)
    return record


TRACE_MAPPING = {"id": "trace_id", "model": "request.model", "messages": "request.messages", "output": "response.choices.0.message.content",
                 "input_tokens": "response.usage.prompt_tokens", "output_tokens": "response.usage.completion_tokens", "timestamp": "when_ms"}


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_text_that_holds_json_is_read_as_the_json_it_holds(tmp_path):
    path = write(tmp_path / "t.jsonl", [trace(0), trace(1)])
    calls = ingest.read_log([path], settings_with(TRACE_MAPPING, json_strings=["request", "response"], timestamp_unit="milliseconds")).calls
    assert [c.call_id for c in calls] == ["tr-0", "tr-1"]
    assert calls[0].messages == (("system", "Classify."), ("user", "Ticket 0: refund please")) and calls[0].output == "billing"
    assert (calls[0].model, calls[0].input_tokens, calls[0].output_tokens) == ("model-a", 40, 2)


def test_without_the_setting_the_same_log_cannot_be_read(tmp_path):
    path = write(tmp_path / "t.jsonl", [trace(0)])
    with pytest.raises(LogFormatError, match="no messages list"):
        ingest.read_log([path], settings_with(TRACE_MAPPING, timestamp_unit="milliseconds"))


def test_text_that_is_not_json_stops_the_run_and_names_the_path_and_the_line(tmp_path):
    path = write(tmp_path / "t.jsonl", [trace(0), trace(1, request="{not json")])
    with pytest.raises(LogFormatError, match=r"t\.jsonl line 2: the text at 'request' is not JSON"):
        ingest.read_log([path], settings_with(TRACE_MAPPING, json_strings=["request", "response"], timestamp_unit="milliseconds"))


def test_a_record_that_lacks_a_listed_path_or_holds_something_else_there_is_left_as_it_is():
    record = {"request": {"model": "m"}, "other": 1}
    assert ingest.expand_json_strings(record, ["response", "request", "other"], "w") == record


def test_the_record_itself_is_not_changed():
    record = trace(0)
    before = json.dumps(record)
    expanded = ingest.expand_json_strings(record, ["request"], "w")
    assert json.dumps(record) == before and isinstance(expanded["request"], dict) and isinstance(expanded["response"], str)


def test_json_inside_json_is_read_when_the_outer_path_is_listed_first():
    inner = json.dumps({"deep": [1, 2]})
    record = {"outer": json.dumps({"inner": inner})}
    both = ingest.expand_json_strings(record, ["outer", "outer.inner"], "w")
    assert both["outer"]["inner"] == {"deep": [1, 2]}
    only_outer = ingest.expand_json_strings(record, ["outer"], "w")
    assert only_outer["outer"]["inner"] == inner


def test_a_json_text_inside_a_key_that_holds_dots_is_read(tmp_path):
    record = {"trace_metadata": {"mlflow.traceInputs": json.dumps({"model": "m", "messages": [{"role": "user", "content": "q"}]})}}
    expanded = ingest.expand_json_strings(record, ["trace_metadata.mlflow.traceInputs"], "w")
    assert ingest.get_path(expanded, "trace_metadata.mlflow.traceInputs.messages.0.content") == (True, "q")


@pytest.mark.parametrize("value", ["request", ["request", "request"], ["request", 3], ["", "x"], ["a..b"], {"request": 1}])
def test_the_setting_must_be_a_list_of_different_paths(value):
    with pytest.raises(ConfigError):
        ingest.load_mapping(settings_with(TRACE_MAPPING, json_strings=value))


def test_the_folder_reader_of_auto_accepts_the_setting_and_reads_the_same_calls(tmp_path):
    write(tmp_path / "t.jsonl", [trace(i) for i in range(3)])
    import sessions_data as sess
    settings = sess.settings()
    settings["log"].update({"json_strings": ["request", "response"], "mapping": TRACE_MAPPING, "timestamp_unit": "milliseconds"})
    read = sessions.read_auto([str(tmp_path)], settings)
    assert [c.call_id for c in read.calls] == ["tr-0", "tr-1", "tr-2"] and read.shapes == {"mapped": 1}
