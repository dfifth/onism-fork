"""A log file that is still being written: its last line may be half there.

Only a last line that has no line end and is not valid JSON counts as still being written. Anything else that is not valid
JSON is a bad record and stops the run, whatever the setting says.
"""

import gzip
import json
import subprocess
import sys

import pytest

import sessions_data as data
from onism import cli, ingest
from onism.errors import ConfigError, LogFormatError


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for name in ("ONISM_API_KEY", "ONISM_JUDGE_KEY"):
        monkeypatch.setenv(name, "example-value")


def native_settings(on_incomplete):
    return {"log": {"on_unsupported": "stop", "on_incomplete_last_record": on_incomplete, "mapping": "native"}}


def lines_of(rows):
    return [json.dumps(row) + "\n" for row in rows]


def write(path, text):
    path.write_text(text, encoding="utf-8", newline="")
    return path


# ---- what counts as unfinished ----------------------------------------------------------------------------------------


def test_a_last_line_that_is_still_being_written_is_left_out_and_named_when_the_setting_says_exclude(tmp_path):
    lines = lines_of(data.native(5))
    path = write(tmp_path / "live.jsonl", "".join(lines[:4]) + lines[4][:30])
    read = ingest.read_log([path], native_settings("exclude"))
    assert [c.call_id for c in read.calls] == ["n0", "n1", "n2", "n3"]
    assert read.incomplete == ("live.jsonl",) and read.n_records == 4


def test_the_same_line_stops_the_run_with_its_number_when_the_setting_says_stop(tmp_path):
    lines = lines_of(data.native(5))
    path = write(tmp_path / "live.jsonl", "".join(lines[:4]) + lines[4][:30])
    with pytest.raises(LogFormatError, match=r"live.jsonl line 5: not valid JSON"):
        ingest.read_log([path], native_settings("stop"))


def test_a_log_without_a_log_block_stops_at_it_too(tmp_path):
    lines = lines_of(data.native(3))
    path = write(tmp_path / "live.jsonl", "".join(lines[:2]) + lines[2][:20])
    with pytest.raises(LogFormatError, match="line 3: not valid JSON"):
        ingest.read_log([path], None)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_a_bad_last_line_that_ends_in_a_line_end_is_a_bad_record_not_one_in_progress(tmp_path, ending):
    lines = lines_of(data.native(3))
    path = write(tmp_path / "x.jsonl", "".join(lines[:2]) + lines[2][:20] + ending)
    with pytest.raises(LogFormatError, match="line 3: not valid JSON"):
        ingest.read_log([path], native_settings("exclude"))


def test_a_bad_line_in_the_middle_is_a_bad_record_even_when_a_good_line_follows(tmp_path):
    lines = lines_of(data.native(3))
    path = write(tmp_path / "x.jsonl", lines[0] + lines[1][:20] + "\n" + lines[2])
    with pytest.raises(LogFormatError, match="line 2: not valid JSON"):
        ingest.read_log([path], native_settings("exclude"))


def test_a_complete_last_line_without_a_line_end_is_read_and_is_not_reported(tmp_path):
    lines = lines_of(data.native(3))
    path = write(tmp_path / "x.jsonl", "".join(lines[:2]) + lines[2].rstrip("\n"))
    read = ingest.read_log([path], native_settings("exclude"))
    assert len(read.calls) == 3 and read.incomplete == ()


def test_only_invalid_json_is_unfinished_a_complete_value_that_is_not_an_object_still_stops(tmp_path):
    lines = lines_of(data.native(2))
    path = write(tmp_path / "x.jsonl", lines[0] + "5")
    with pytest.raises(LogFormatError, match="line 2: expected a JSON object"):
        ingest.read_log([path], native_settings("exclude"))


def test_a_file_that_is_complete_reports_nothing_in_either_setting(tmp_path):
    path = write(tmp_path / "x.jsonl", "".join(lines_of(data.native(3))))
    for setting in ("stop", "exclude"):
        assert ingest.read_log([path], native_settings(setting)).incomplete == ()


def test_a_compressed_file_is_judged_the_same_way(tmp_path):
    lines = lines_of(data.native(3))
    path = tmp_path / "x.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("".join(lines[:2]) + lines[2][:25])
    read = ingest.read_log([path], native_settings("exclude"))
    assert len(read.calls) == 2 and read.incomplete == ("x.jsonl.gz",)


def test_the_blank_line_before_a_half_line_changes_nothing(tmp_path):
    lines = lines_of(data.native(3))
    path = write(tmp_path / "x.jsonl", lines[0] + "\n" + lines[1][:20])
    read = ingest.read_log([path], native_settings("exclude"))
    assert len(read.calls) == 1 and read.incomplete == ("x.jsonl",)


def test_a_json_file_or_a_csv_is_not_given_this_leniency(tmp_path):
    path = write(tmp_path / "x.json", '[{"id": "a"')
    with pytest.raises(LogFormatError, match="not valid JSON"):
        ingest.read_log([path], native_settings("exclude"))


# ---- the setting itself -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,fragment", [(None, "not filled in"), ("maybe", "must be 'stop' or 'exclude'"), (True, "log.on_incomplete_last_record"), ("skip", "'stop' or 'exclude'")])
def test_the_setting_has_no_default_and_takes_two_words(value, fragment):
    block = {"on_unsupported": "stop", "on_incomplete_last_record": value, "mapping": "native"}
    with pytest.raises(ConfigError, match=fragment):
        ingest.load_mapping({"log": block})


def test_a_log_block_without_the_setting_is_refused_with_its_name():
    with pytest.raises(ConfigError, match="log.on_incomplete_last_record"):
        ingest.load_mapping({"log": {"on_unsupported": "stop", "mapping": "native"}})


def test_the_setting_is_known_to_the_sessions_reader_and_missing_it_is_refused():
    settings = data.settings()
    del settings["log"]["on_incomplete_last_record"]
    with pytest.raises(ConfigError, match="log.on_incomplete_last_record"):
        ingest.read_log(["unused"], settings)
    settings["log"]["on_incomplete_last_record"] = "later"
    with pytest.raises(ConfigError, match="'stop' or 'exclude'"):
        ingest.read_log(["unused"], settings)


# ---- a folder of sessions ---------------------------------------------------------------------------------------------


def test_a_session_file_whose_last_event_is_half_there_reads_the_events_before_it(tmp_path):
    events = data.events("s1")
    lines = lines_of(events)
    folder = tmp_path / "in"
    folder.mkdir()
    write(folder / "s.jsonl", "".join(lines) + lines[0][:40])
    complete = write(tmp_path / "complete.jsonl", "".join(lines))
    live = ingest.read_log([folder], data.settings())
    done = ingest.read_log([complete], data.settings())
    assert live.incomplete == ("s.jsonl",) and done.incomplete == ()
    assert [c.output for c in live.calls] == [c.output for c in done.calls] and len(live.calls) >= 1


def test_a_folder_with_one_file_that_is_only_a_half_line_reads_the_others_and_names_that_file(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    write(folder / "a.jsonl", "".join(lines_of(data.native(3))))
    write(folder / "b.jsonl", lines_of(data.native(1, prefix="b"))[0][:25])
    read = ingest.read_log([folder], data.settings())
    assert len(read.calls) == 3 and read.incomplete == ("b.jsonl",)
    assert next(s for s in read.sources if s["name"] == "b.jsonl")["shape"] == "empty"


def test_when_nothing_else_is_there_the_error_says_what_was_left_out(tmp_path):
    only = write(tmp_path / "b.jsonl", lines_of(data.native(1, prefix="b"))[0][:25])
    with pytest.raises(LogFormatError, match=r"b.jsonl hold no calls.*the last line of b.jsonl was still being written"):
        ingest.read_log([only], data.settings())
    with pytest.raises(LogFormatError, match=r"hold no calls.*the last line of b.jsonl was still being written"):
        ingest.read_log([only], {"log": {"on_unsupported": "stop", "on_incomplete_last_record": "exclude", "mapping": "native"}})


# ---- it shows in what the person reads --------------------------------------------------------------------------------


def half_folder(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    rows = [{**row, "timestamp": row["timestamp"] + i * 7200} for i, row in enumerate(data.native(30))]        # two and a half days
    lines = lines_of(rows)
    write(folder / "live.jsonl", "".join(lines[:29]) + lines[29][:30])
    settings = data.settings()
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return folder, path





# ---- the drafts -------------------------------------------------------------------------------------------------------




# ---- a file that grows while onism watches it --------------------------------------------------------------------------

WRITER = r"""
import json, os, sys, time
path, rows_file, control = sys.argv[1:4]
lines = [json.dumps(row) + "\n" for row in json.load(open(rows_file, encoding="utf-8"))]
with open(path, "w", encoding="utf-8", newline="") as handle:
    for line in lines[:10]:
        handle.write(line)
    half = lines[10][: len(lines[10]) // 2]
    handle.write(half)                                   # the 11th record is half written, with no line end
    handle.flush()
    os.fsync(handle.fileno())
    open(os.path.join(control, "half"), "w").close()
    deadline = time.time() + 60
    while not os.path.exists(os.path.join(control, "go")):
        if time.time() > deadline:
            sys.exit(3)
        time.sleep(0.02)
    handle.write(lines[10][len(half):])                  # the rest of the 11th record, then three more
    for line in lines[11:14]:
        handle.write(line)
    handle.flush()
"""


