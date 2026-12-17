"""Read call logs of any structure (stage 1).

Where the calls are
    files, folders (searched recursively) and glob patterns; each may be gzipped. Formats: JSON Lines (.jsonl,
    .ndjson), JSON (.json: an array of records, or one record, or an object holding the records under
    `log.records_path`) and CSV (.csv, one record per row, empty cells count as absent).

What a call looks like
    A record becomes a call through a mapping: for each field onism needs, a path into the record. Paths are
    dot-separated; a number indexes a list (negative counts from the end): `choices.0.message.content`,
    `usage.prompt_tokens`, `messages.-1.content`. Without a `log` block in the settings, the mapping is NATIVE
    below, the OpenAI chat shape. A field may also be given as

        "a.b"                          one path
        ["a.b", "c.d"]                 several; the first that is present and not null is used
        {"const": "gpt-x"}             the same value for every call (a log of a single model, say)
        {"chars_per_token": 4}         token fields only: an estimate from text length, flagged in the report
        {"path": "p", "accept": [1, "up"], "reject": [-1, "down"]}
                                       `accepted` only: a rating or a thumb turned into accepted / rejected / unknown

    `truth` is an optional field for the right answer of a call when it is known apart from the logged output (a label a
    person gave, a recorded outcome). A string is kept, a number, boolean, object or list is written as JSON. It must be a
    path: one fixed value would be the same right answer for every call.

A record that cannot be read stops the run with its file and line. Calls that are readable but outside what a text
replay can handle (tool calls, images, other non-text parts) stop the run too, unless the settings say
`log.on_unsupported: "exclude"`; then they are left out and counted, by reason, in the report.
"""

import copy
import csv
import glob
import gzip
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg
from .errors import ConfigError, LogFormatError
from .logs import Call

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

REQUIRED_FIELDS = ("model", "output", "input_tokens", "output_tokens")
OPTIONAL_FIELDS = ("id", "workflow", "timestamp", "accepted", "system", "cached_tokens", "cache_write_tokens", "truth")
CONVERSATION_FIELDS = ("messages", "prompt")
ALL_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS + CONVERSATION_FIELDS
TOKEN_FIELDS = ("input_tokens", "output_tokens")
ROLES = ("system", "user", "assistant")
SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv")

NATIVE_FIELDS = {
    "messages": ["messages"],
    "output": ["output", "choices.0.message.content"],
    "input_tokens": ["usage.prompt_tokens"],
    "output_tokens": ["usage.completion_tokens"],
    "model": ["model"],
    "id": ["id"],
    "workflow": ["workflow"],
    "timestamp": ["timestamp"],
    "accepted": ["accepted"],
    "truth": ["truth"],
}


class Unsupported(Exception):
    """A record that is readable but that a text replay cannot handle (a tool call, an image, ...)."""


@dataclass(frozen=True)
class Mapping:
    fields: dict
    role_aliases: dict
    on_unsupported: str
    on_incomplete: str      # "stop" | "exclude": what to do with a last line that has no line end and is not valid JSON
    records_path: object
    timestamp_unit: str
    message_role: str
    message_content: str
    native: bool
    json_strings: tuple = ()      # paths of text that holds JSON, which is read as the JSON it holds (log.json_strings)


def _check_path(path, where):
    if not isinstance(path, str) or not path or any(seg == "" for seg in path.split(".")):
        raise ConfigError(f"{where}: {path!r} is not a path (use dot-separated keys and list positions, e.g. 'usage.prompt_tokens')")
    return path


def _paths(value, where):
    if isinstance(value, str):
        return [_check_path(value, where)]
    if isinstance(value, list) and value:
        return [_check_path(p, where) for p in value]
    raise ConfigError(f"{where}: give a path, a non-empty list of paths, or an object")


def _field_spec(name, value, where):
    """Normalise one mapping entry into ("paths", [..]) | ("const", v) | ("chars", c) | ("flag", paths, accept, reject)."""
    if isinstance(value, dict):
        keys = set(value)
        if keys == {"const"}:
            return ("const", value["const"])
        if keys == {"chars_per_token"}:
            if name not in TOKEN_FIELDS:
                raise ConfigError(f"{where}: chars_per_token applies to {', '.join(TOKEN_FIELDS)} only")
            c = value["chars_per_token"]
            if isinstance(c, bool) or not isinstance(c, (int, float)) or c <= 0:
                raise ConfigError(f"{where}.chars_per_token must be a number > 0")
            return ("chars", float(c))
        if name == "accepted" and "path" in keys and keys <= {"path", "accept", "reject"}:
            accept, reject = value.get("accept", []), value.get("reject", [])
            if not isinstance(accept, list) or not isinstance(reject, list) or not (accept or reject):
                raise ConfigError(f"{where}: 'accept' and 'reject' are lists, and at least one must be given")
            if any(a in reject for a in accept):
                raise ConfigError(f"{where}: a value cannot be both accepted and rejected")
            return ("flag", _paths(value["path"], where + ".path"), accept, reject)
        raise ConfigError(f"{where}: unrecognised object {sorted(keys)}")
    return ("paths", _paths(value, where))


def load_mapping(settings):
    """The mapping the settings ask for; NATIVE when they have no `log` block."""
    if settings is None or "log" not in settings:
        return NATIVE
    on_unsupported = cfg.get(settings, "log.on_unsupported", str)
    if on_unsupported not in ("stop", "exclude"):
        raise ConfigError("log.on_unsupported must be 'stop' or 'exclude'")
    on_incomplete = cfg.get(settings, "log.on_incomplete_last_record", str)
    if on_incomplete not in ("stop", "exclude"):
        raise ConfigError("log.on_incomplete_last_record must be 'stop' or 'exclude'")
    raw = cfg.get(settings, "log.mapping", (dict, str))
    if raw == "native":
        raw = None
        fields = {k: ("paths", list(v)) for k, v in NATIVE_FIELDS.items()}
    elif isinstance(raw, str):
        raise ConfigError("log.mapping must be an object, or the word 'native' for the OpenAI chat shape")
    else:
        unknown = sorted(set(raw) - set(ALL_FIELDS) - {"message_role", "message_content"})
        if unknown:
            raise ConfigError(f"log.mapping has unknown keys {unknown}; known: {', '.join(ALL_FIELDS)}, message_role, message_content")
        for name in ALL_FIELDS:
            if name in raw and raw[name] is None:
                raise ConfigError(f"log.mapping.{name} is not filled in (it is null)")
        fields = {name: _field_spec(name, raw[name], f"log.mapping.{name}") for name in ALL_FIELDS if name in raw}
        for name in REQUIRED_FIELDS:
            if name not in fields:
                raise ConfigError(f"log.mapping lacks '{name}'")
        for name in ("messages", "output"):
            if name in fields and fields[name][0] != "paths":
                raise ConfigError(f"log.mapping.{name} must be a path or a list of paths")
        if "truth" in fields and fields["truth"][0] != "paths":
            raise ConfigError("log.mapping.truth must be a path or a list of paths: a fixed value would be the same right answer for every call")
        if sum(1 for n in CONVERSATION_FIELDS if n in fields) != 1:
            raise ConfigError("log.mapping needs exactly one of 'messages' (a list of role/content) or 'prompt' (one text)")
    aliases = settings["log"].get("role_aliases", {})
    if not isinstance(aliases, dict) or any(not isinstance(k, str) or v not in ROLES for k, v in aliases.items()):
        raise ConfigError(f"log.role_aliases must map role names to one of {', '.join(ROLES)}")
    unit = settings["log"].get("timestamp_unit", "seconds")
    if unit not in ("seconds", "milliseconds"):
        raise ConfigError("log.timestamp_unit must be 'seconds' or 'milliseconds'")
    records_path = settings["log"].get("records_path")
    if records_path is not None:
        _check_path(records_path, "log.records_path")
    json_strings = settings["log"].get("json_strings", [])
    if not isinstance(json_strings, list) or any(not isinstance(p, str) for p in json_strings) or len(set(json_strings)) != len(json_strings):
        raise ConfigError("log.json_strings must be a list of different paths")
    for path in json_strings:
        _check_path(path, "log.json_strings")
    mapping_raw = raw or {}
    return Mapping(
        fields=fields,
        role_aliases=dict(aliases),
        on_unsupported=on_unsupported,
        on_incomplete=on_incomplete,
        records_path=records_path,
        timestamp_unit=unit,
        message_role=_check_path(mapping_raw.get("message_role", "role"), "log.mapping.message_role"),
        message_content=_check_path(mapping_raw.get("message_content", "content"), "log.mapping.message_content"),
        native=False,
        json_strings=tuple(json_strings),
    )


NATIVE = Mapping(
    fields={k: ("paths", list(v)) for k, v in NATIVE_FIELDS.items()},
    role_aliases={},
    on_unsupported="stop",
    on_incomplete="stop",
    records_path=None,
    timestamp_unit="seconds",
    message_role="role",
    message_content="content",
    native=True,
)


def _resolve(obj, path):
    """(container, key, value) of the last step of a dot-separated path, or None. List positions are integers, negative from the end.
    A key may itself hold dots (`mlflow.traceInputs`, `gen_ai.request.model`): at each step the key written alone is tried first, then
    that key joined with the next segments, shortest first, and the first that leads to the whole path is taken. A log whose keys hold
    no dots reads exactly as before."""
    return _step(obj, path.split("."), 0, None, None)


def _step(node, segments, at, container, key):
    if at == len(segments):
        return container, key, node
    if isinstance(node, dict):
        for end in range(at + 1, len(segments) + 1):
            joined = ".".join(segments[at:end])
            if joined in node:
                found = _step(node[joined], segments, end, node, joined)
                if found is not None:
                    return found
        return None
    if isinstance(node, list):
        try:
            index = int(segments[at])
        except ValueError:
            return None
        if not -len(node) <= index < len(node):
            return None
        return _step(node[index], segments, at + 1, node, index)
    return None


def get_path(obj, path):
    """(found, value) for a dot-separated path; list positions are integers, negative from the end; a key may hold dots."""
    found = _resolve(obj, path)
    return (False, None) if found is None else (True, found[2])


def expand_json_strings(record, paths, where):
    """A copy of the record in which the text at each of `paths` (a request or a reply that a log stored as a JSON string) is replaced by
    what it parses to, so that later paths can go inside it. A path the record does not have is skipped; text that is not JSON stops the run."""
    out = copy.deepcopy(record)
    for path in paths:
        found = _resolve(out, path)
        if found is None or not isinstance(found[2], str):
            continue
        try:
            found[0][found[1]] = json.loads(found[2])
        except ValueError as exc:
            raise LogFormatError(f"{where}: the text at '{path}' is not JSON (log.json_strings)") from exc
    return out


def _first(record, paths):
    for path in paths:
        found, value = get_path(record, path)
        if found and value is not None:
            return path, value
    return None, None


# ---- field readers -----------------------------------------------------------------------------------------------


def _text(content, where, what="content"):
    """Text of a message or output: a string, or a list of parts each with a `text`. Anything else is unsupported."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content:
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                raise Unsupported(f"non-text content part ({kind})")
        return "\n".join(parts)
    raise LogFormatError(f"{where}: {what} must be text, or a list of parts that have text")


def _conversation(record, mapping, where):
    messages = []
    fields = mapping.fields
    if "system" in fields:
        _, value = _read_text_field(record, "system", fields["system"], where, required=False)
        if value:
            messages.append(("system", value))
    if "prompt" in fields:
        path, value = _read_text_field(record, "prompt", fields["prompt"], where, required=True)
        messages.append(("user", value))
        return messages
    path, raw = _first(record, fields["messages"][1])
    if raw is None:
        raise LogFormatError(f"{where}: no messages list (looked at {', '.join(fields['messages'][1])})")
    if not isinstance(raw, list) or not raw:
        raise LogFormatError(f"{where}: '{path}' is not a non-empty list of messages")
    for message in raw:
        if not isinstance(message, dict):
            raise LogFormatError(f"{where}: a message is not an object")
        found, role = get_path(message, mapping.message_role)
        if not found or not isinstance(role, str):
            raise LogFormatError(f"{where}: a message lacks a role (looked at '{mapping.message_role}')")
        role = mapping.role_aliases.get(role, role)
        if role in ("tool", "function"):
            raise Unsupported("tool message")
        if role not in ROLES:
            raise LogFormatError(f"{where}: unknown role {role!r}; map it with log.role_aliases to one of {', '.join(ROLES)}")
        if message.get("tool_calls") or message.get("function_call"):
            raise Unsupported("tool call")
        found, content = get_path(message, mapping.message_content)
        if not found or content is None:
            raise Unsupported("message without text")
        messages.append((role, _text(content, where)))
    return messages


def _read_text_field(record, name, spec, where, required):
    kind = spec[0]
    if kind == "const":
        return name, spec[1]
    if kind != "paths":
        raise ConfigError(f"log.mapping.{name} cannot be a {kind} field")
    path, value = _first(record, spec[1])
    if value is None:
        if required:
            raise LogFormatError(f"{where}: no {name} (looked at {', '.join(spec[1])})")
        return None, None
    return path, _text(value, where, name)


def _int(value, name, where, text_source):
    if text_source and isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LogFormatError(f"{where}: {name} must be a non-negative integer, got {value!r}")
    return value


def _tokens(record, name, spec, text, where, text_source):
    """(count, estimated)"""
    if spec[0] == "chars":
        return max(1, math.ceil(len(text) / spec[1])), True
    if spec[0] == "const":
        return _int(spec[1], name, where, False), False
    path, value = _first(record, spec[1])
    if value is None:
        raise LogFormatError(f"{where}: no {name} (looked at {', '.join(spec[1])}); onism needs token counts to price a workflow")
    return _int(value, name, where, text_source), False


def _timestamp(value, unit, where):
    if isinstance(value, str) and value.strip().replace(".", "", 1).isdigit():
        value = float(value)
    if isinstance(value, bool):
        raise LogFormatError(f"{where}: timestamp must be a number or an ISO-8601 string")
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if unit == "milliseconds" else 1.0)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise LogFormatError(f"{where}: unreadable timestamp {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise LogFormatError(f"{where}: timestamp must be a number or an ISO-8601 string")


_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}


def _accepted(record, spec, where, text_source):
    if spec[0] == "flag":
        _, paths, accept, reject = spec
        path, value = _first(record, paths)
        if value is None:
            return None
        if value in accept:
            return True
        if value in reject:
            return False
        return None
    if spec[0] == "const":
        value = spec[1]
    else:
        path, value = _first(record, spec[1])
    if value is None:
        return None
    if text_source and isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
        return value.strip().lower() in _TRUE
    if not isinstance(value, bool):
        raise LogFormatError(f"{where}: 'accepted' must be true, false or absent")
    return value


def truth_text(value, where):
    """The right answer of one record as text: a string as it is, a number, a boolean, an object or a list written as JSON; None when absent."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float, dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    raise LogFormatError(f"{where}: 'truth' must be text, a number, a boolean, an object or a list")


def build_call(record, where, mapping, default_id, text_source=False):
    """One record to one Call. Raises LogFormatError for a malformed record and Unsupported for a tool call or image."""
    fields = mapping.fields
    if mapping.json_strings:
        record = expand_json_strings(record, mapping.json_strings, where)
    messages = _conversation(record, mapping, where)
    users = [text for role, text in messages if role == "user"]
    if not users:
        raise LogFormatError(f"{where}: no user message")
    system = "\n".join(text for role, text in messages if role == "system")

    _, output = _read_text_field(record, "output", fields["output"], where, required=True)
    if fields["model"][0] == "const":
        model = fields["model"][1]
    else:
        _, model = _first(record, fields["model"][1])
    if not isinstance(model, str) or not model:
        raise LogFormatError(f"{where}: no model (a non-empty string is needed)")

    prompt_text = "\n".join(text for _, text in messages)
    tokens_in, est_in = _tokens(record, "input_tokens", fields["input_tokens"], prompt_text, where, text_source)
    tokens_out, est_out = _tokens(record, "output_tokens", fields["output_tokens"], output, where, text_source)

    workflow = None
    if "workflow" in fields:
        spec = fields["workflow"]
        workflow = spec[1] if spec[0] == "const" else _first(record, spec[1])[1]
    if workflow is not None and (not isinstance(workflow, str) or not workflow):
        raise LogFormatError(f"{where}: 'workflow' must be a non-empty string or absent")

    stamp = None
    if "timestamp" in fields:
        spec = fields["timestamp"]
        raw = spec[1] if spec[0] == "const" else _first(record, spec[1])[1]
        stamp = None if raw is None else _timestamp(raw, mapping.timestamp_unit, where)

    accepted = _accepted(record, fields["accepted"], where, text_source) if "accepted" in fields else None

    cached = 0
    if "cached_tokens" in fields:
        spec = fields["cached_tokens"]
        raw = spec[1] if spec[0] == "const" else _first(record, spec[1])[1]
        cached = 0 if raw is None else _int(raw, "cached_tokens", where, text_source)
        if cached > tokens_in:
            raise LogFormatError(f"{where}: cached_tokens ({cached}) is more than input_tokens ({tokens_in}); input_tokens must count them")

    written = 0
    if "cache_write_tokens" in fields:
        spec = fields["cache_write_tokens"]
        raw = spec[1] if spec[0] == "const" else _first(record, spec[1])[1]
        written = 0 if raw is None else _int(raw, "cache_write_tokens", where, text_source)
        if cached + written > tokens_in:
            raise LogFormatError(f"{where}: cached_tokens ({cached}) and cache_write_tokens ({written}) are more than input_tokens ({tokens_in}); input_tokens must count them")

    truth = truth_text(_first(record, fields["truth"][1])[1], where) if "truth" in fields else None

    call_id = None
    if "id" in fields:
        spec = fields["id"]
        call_id = spec[1] if spec[0] == "const" else _first(record, spec[1])[1]
    if call_id is not None and (isinstance(call_id, (dict, list, bool))):
        raise LogFormatError(f"{where}: 'id' must be a string or a number")
    call_id = str(call_id) if call_id is not None else default_id

    return Call(
        call_id=call_id,
        model=model,
        system=system,
        prompt=users[-1],
        messages=tuple(messages),
        output=output,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        timestamp=stamp,
        workflow=workflow or "",
        accepted=accepted,
        tokens_estimated=est_in or est_out,
        cached_tokens=cached,
        cache_write_tokens=written,
        truth=truth,
    )


# ---- sources -----------------------------------------------------------------------------------------------------


def _kind(path):
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return suffix
    return None


def resolve_sources(paths):
    """[(path, display name)]: each file named, each supported file under each folder, each match of each pattern."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise LogFormatError("no log given")
    found, seen = [], {}
    for given in paths:
        path = Path(given)
        if path.is_dir():
            files = sorted(
                f for f in path.rglob("*")
                if f.is_file() and not any(part.startswith(".") for part in f.relative_to(path).parts) and _kind(f)
            )
            if not files:
                raise LogFormatError(f"{given} holds no {', '.join(SUFFIXES)} files (each may end in .gz)")
            batch = [(f, f.relative_to(path).as_posix()) for f in files]
        elif path.is_file():
            if not _kind(path):
                raise LogFormatError(f"{given}: cannot tell the format; use one of {', '.join(SUFFIXES)} (each may end in .gz)")
            batch = [(path, path.name)]
        elif any(ch in str(given) for ch in "*?["):
            files = sorted(Path(m) for m in glob.glob(str(given), recursive=True) if Path(m).is_file() and _kind(Path(m)))
            if not files:
                raise LogFormatError(f"{given} matches no log file")
            batch = [(f, f.name) for f in files]
        else:
            raise LogFormatError(f"log not found: {given}")
        for file, display in batch:
            key = file.resolve()
            if key in seen:
                raise LogFormatError(f"{display} was given twice (also as {seen[key]}); its calls would be counted twice")
            seen[key] = display
            found.append((file, display))
    return found


def _open(path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, "r", encoding="utf-8", newline="")


def iter_records(path, display, mapping, incomplete):
    """(where, record, from_csv, default id) for every record in one file.

    `incomplete` is a list. A JSON-lines file whose last line has no line end and is not valid JSON is a record that is
    still being written: with log.on_incomplete_last_record = "exclude" it is left out and the file's name is appended to
    `incomplete`; with "stop" it is an error like any other bad line. A line that ends in a line end is never treated so."""
    kind = _kind(path)
    try:
        if kind in (".jsonl", ".ndjson"):
            with _open(path) as handle:
                for number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    where = f"{display} line {number}"
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        if mapping.on_incomplete == "exclude" and not line.endswith(("\n", "\r")):
                            incomplete.append(display)
                            continue
                        raise LogFormatError(f"{where}: not valid JSON ({exc.msg})") from exc
                    if not isinstance(record, dict):
                        raise LogFormatError(f"{where}: expected a JSON object")
                    yield where, record, False, f"{display}:{number}"
        elif kind == ".json":
            with _open(path) as handle:
                try:
                    data = json.load(handle)
                except json.JSONDecodeError as exc:
                    raise LogFormatError(f"{display}: not valid JSON ({exc.msg})") from exc
            if mapping.records_path:
                found, data = get_path(data, mapping.records_path)
                if not found or not isinstance(data, list):
                    raise LogFormatError(f"{display}: log.records_path '{mapping.records_path}' is not a list in this file")
            if isinstance(data, dict):
                data = [data]
            if not isinstance(data, list):
                raise LogFormatError(f"{display}: expected an array of records or one record")
            for index, record in enumerate(data, start=1):
                where = f"{display} record {index}"
                if not isinstance(record, dict):
                    raise LogFormatError(f"{where}: expected a JSON object")
                yield where, record, False, f"{display}:{index}"
        else:
            with _open(path) as handle:
                for number, row in enumerate(csv.DictReader(handle), start=2):
                    record = {k: v for k, v in row.items() if k is not None and v not in (None, "")}
                    yield f"{display} line {number}", record, True, f"{display}:{number}"
    except UnicodeDecodeError as exc:
        raise LogFormatError(f"{display}: not valid UTF-8 text") from exc
    except (OSError, EOFError, csv.Error) as exc:
        raise LogFormatError(f"{display}: could not be read ({type(exc).__name__}: {exc})") from exc


@dataclass(frozen=True)
class LogRead:
    calls: list
    excluded: dict          # reason -> number of calls left out (only with log.on_unsupported = "exclude")
    n_records: int
    sources: list           # [{"name": ..., "records": ..., "shape": ... (auto detection only), "calls": ...}]
    shapes: dict = None     # shape -> number of files read in it (auto detection only)
    replaced: dict = None   # kind -> number of non-text parts written into prompts as placeholders (sessions only)
    tool_definitions: object = None  # where the tool definitions shown in every prompt came from, and their hash (sessions only)
    prompt_coverage: object = None   # median over session calls of (replayed prompt chars / 4) / logged input tokens; None for logs of calls
    incomplete: tuple = ()           # files whose last line was still being written and was left out (log.on_incomplete_last_record = "exclude")

    @property
    def n_excluded(self):
        return sum(self.excluded.values())

    @property
    def tokens_estimated(self):
        return sum(1 for c in self.calls if c.tokens_estimated)


def read_log(paths, settings=None):
    if settings is not None and isinstance(settings.get("log"), dict) and settings["log"].get("detect") is not None:
        from . import sessions  # imported here: sessions builds on this module

        return sessions.read_auto(paths, settings)
    mapping = load_mapping(settings)
    calls, excluded, first_seen, per_source, n_records, incomplete = [], Counter(), {}, [], 0, []
    for path, display in resolve_sources(paths):
        count = 0
        for where, record, text_source, default_id in iter_records(path, display, mapping, incomplete):
            count += 1
            n_records += 1
            try:
                call = build_call(record, where, mapping, default_id, text_source)
            except Unsupported as exc:
                if mapping.on_unsupported == "stop":
                    raise LogFormatError(
                        f"{where}: {exc}; onism replays text only. Set log.on_unsupported to 'exclude' to leave such calls out "
                        "(they are then counted in the report)"
                    ) from exc
                excluded[str(exc)] += 1
                continue
            if call.call_id in first_seen:
                raise LogFormatError(
                    f"{where}: duplicate id {call.call_id!r} (first at {first_seen[call.call_id]}); "
                    "give every call a unique id, or name the log files differently"
                )
            first_seen[call.call_id] = where
            calls.append(call)
        per_source.append({"name": display, "records": count})
    if not calls:
        extra = f" ({sum(excluded.values())} records were excluded: {dict(excluded)})" if excluded else ""
        if incomplete:
            extra += f" (the last line of {', '.join(incomplete)} was still being written and was left out)"
        raise LogFormatError(f"{', '.join(s['name'] for s in per_source)} hold no calls{extra}")
    return LogRead(calls=calls, excluded=dict(excluded), n_records=n_records, sources=per_source, incomplete=tuple(incomplete))


# ---- looking at a log before writing a mapping ------------------------------------------------------------------


def _walk(node, prefix, out, depth=0):
    if depth > 6:
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _walk(value, f"{prefix}.{key}" if prefix else str(key), out, depth + 1)
    elif isinstance(node, list):
        out.setdefault(prefix, {"types": Counter(), "example": None, "present": 0})
        out[prefix]["types"]["list"] += 1
        out[prefix]["present"] += 1
        out[prefix]["example"] = out[prefix]["example"] or f"[{len(node)} items]"
        for index, value in enumerate(node[:2]):
            _walk(value, f"{prefix}.{index}", out, depth + 1)
    else:
        entry = out.setdefault(prefix, {"types": Counter(), "example": None, "present": 0})
        entry["types"][type(node).__name__] += 1
        entry["present"] += 1
        if entry["example"] is None:
            entry["example"] = repr(node) if not isinstance(node, str) else json.dumps(node[:60] + ("..." if len(node) > 60 else ""))


def inventory(paths, limit):
    """What the records look like: for every path, how often it is present, its types and one example."""
    seen, records, formats = {}, 0, Counter()
    for path, display in resolve_sources(paths):
        formats[_kind(path)] += 1
        taken = 0
        for where, record, _, _ in iter_records(path, display, NATIVE, []):
            _walk(record, "", seen)
            records += 1
            taken += 1
            if taken >= limit:
                break
    return {"records": records, "formats": dict(formats), "paths": seen}


HINTS = {
    "messages": ["messages", "input.messages", "inputs.messages", "request.messages", "body.messages"],
    "prompt": ["prompt", "input", "question", "query", "inputs.prompt", "inputs.input"],
    "output": ["output", "completion", "response", "answer", "choices.0.message.content", "content.0.text", "outputs.output", "result", "text"],
    "input_tokens": ["usage.prompt_tokens", "usage.input_tokens", "prompt_tokens", "input_tokens", "tokens_in", "token_usage.prompt_tokens", "usage_metadata.prompt_token_count"],
    "output_tokens": ["usage.completion_tokens", "usage.output_tokens", "completion_tokens", "output_tokens", "tokens_out", "token_usage.completion_tokens", "usage_metadata.candidates_token_count"],
    "model": ["model", "model_name", "model_id", "response.model", "llm.model"],
    "id": ["id", "request_id", "trace_id", "uuid", "run_id"],
    "workflow": ["workflow", "task", "feature", "metadata.workflow", "metadata.feature", "metadata.task", "tags.0"],
    "timestamp": ["timestamp", "created", "created_at", "time", "start_time", "date", "ts"],
    "accepted": ["accepted", "approved", "feedback.accepted"],
}
_WANT_TYPES = {
    "messages": ("list",), "prompt": ("str",), "output": ("str",), "input_tokens": ("int",), "output_tokens": ("int",),
    "model": ("str",), "id": ("str", "int"), "workflow": ("str",), "timestamp": ("str", "int", "float"), "accepted": ("bool",),
}


def suggest_mapping(inv):
    """For each field, the paths present in the records whose name is a usual one and whose type fits. A guess from
    names only: the caller must show the user how the records parse before trusting it."""
    present = inv["paths"]
    suggestions = {}
    for field, names in HINTS.items():
        hits = [p for p in names if p in present and set(present[p]["types"]) & set(_WANT_TYPES[field])]
        suggestions[field] = hits
    return suggestions


def mapping_from_suggestions(suggestions):
    """A draft `log` block: the top suggestion for each field, None where nothing fit."""
    mapping = {}
    for field in ("model", "output", "input_tokens", "output_tokens"):
        mapping[field] = suggestions[field][0] if suggestions[field] else None
    if suggestions["messages"]:
        mapping["messages"] = suggestions["messages"][0]
    else:
        mapping["prompt"] = suggestions["prompt"][0] if suggestions["prompt"] else None
    for field in ("id", "workflow", "timestamp", "accepted"):
        if suggestions[field]:
            mapping[field] = suggestions[field][0]
    return mapping
