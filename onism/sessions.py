"""Read a folder of logs of any mix of shapes by itself, coding-agent sessions included (stage 1).

`log.detect: "auto"` makes onism look at each file and decide how to read it. The shapes, tried in this order:

    session_events   JSON Lines in which each record is one event, and the message events carry
                     `message: {role, content, id?, model?, usage?}`. Records that carry no message (metadata) are
                     counted and skipped. One assistant message may be spread over several records that share
                     `message.id` (one content block each); they are joined.
    mapped / native  one record per call, read through `log.mapping` if the settings have one, else the OpenAI chat
                     shape. A file is read this way when its first record reads this way.
    session_object   one record per whole session: `{id?, model?, messages: [{role, content, id?, model?, usage?}]}`.

A file that fits none of them stops the run and says so, with the paths found in its first record.

How a session becomes calls
    Every assistant message is one call. Its prompt is the conversation before it, as text: user text as written;
    assistant text as written; a tool call as the line `[tool call] NAME {canonical JSON arguments}`; a tool result as
    `[tool result] TEXT`. Its output is the assistant message in the same form. Hidden reasoning blocks are left out and
    counted (a replay cannot reproduce them). The conversation is the chain of parents when the settings name
    `log.session.id_path` and `log.session.parent_path` (so a side branch never leaks into the main thread), else the
    file order. The tool definitions a model was given are not in a transcript: `log.session.tool_definitions` says
    where they are (a file or text), else "none", and they are then part of the first system message of every prompt.
    A part that is not text (an image, a reference to a tool) in a turn the prompt carries makes every later call of
    the session unreplayable, unless `log.session.non_text` is "placeholder": the part is then written into the
    prompt as `[KIND omitted]`, counted, and the model does not see it.

    What this measures is agreement with the logged next step on the same text. It is not whether a session would have
    succeeded with another model.
"""

import hashlib
import json
import math
from statistics import median
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import config as cfg
from . import ingest
from .errors import ConfigError, LogFormatError
from .logs import Call
from . import sensitive

TOOL_CALL = "[tool call] "
TOOL_RESULT = "[tool result] "
REASONING = "[reasoning] "
REASONING_CHOICES = ("omit", "include")
WORKFLOW_BY = ("tool_or_text", "first_tool", "single")
SNIFF = 200  # records looked at to decide a file's shape
LOG_KEYS = {"detect", "on_unsupported", "on_duplicate", "on_secrets", "on_incomplete_last_record", "mapping", "session", "role_aliases", "timestamp_unit", "records_path", "json_strings",
            "secret_patterns", "secret_entropy", "secret_scanner"}
SESSION_KEYS = {"replay_instruction", "workflow_by", "usage", "max_prompt_tokens", "timestamp_path", "id_path", "parent_path", "non_text", "tool_definitions",
                "message_path", "session_id_path", "tool_call_types", "tool_result_roles", "reasoning"}
BLOCK_TYPES_TAKEN = ("text", "thinking", "redacted_thinking", "tool_result")   # a tool call cannot be one of these
ROLES_TAKEN = ("user", "assistant", "system")                                   # a tool result cannot be one of these
NON_TEXT = ("unsupported", "placeholder")
MESSAGE_DEPTH = 4     # how deep inside a record `find_message_paths` looks for a message
MESSAGE_PATHS_MAX = 6  # more distinct places than this is not a pattern


# ---- settings ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AutoOptions:
    on_unsupported: str
    on_duplicate: str
    on_secrets: str
    mapping: object
    explicit_mapping: bool
    unit: str
    message_paths: object = None   # None: an event record is a message when its `message` is one; else the paths (the first that holds a message wins)
    scan: object = sensitive.NO_SCAN   # the credential scan: the built-in patterns and what log.secret_* adds


@dataclass(frozen=True)
class Session:
    instruction: str
    workflow_by: str
    usage: tuple          # ("fields", [input paths], [cached paths], [output paths], [cache write paths]) or ("chars", chars per token)
    max_prompt_tokens: float
    timestamp_path: object
    id_path: object
    parent_path: object
    non_text: str         # "unsupported": a non-text part makes the turn unreplayable; "placeholder": it is written as [KIND omitted]
    tools: object         # None, or (where the definitions came from, their text)
    message_paths: object = None      # as AutoOptions.message_paths
    session_id_paths: object = None   # where an event record says which session it belongs to; None: sessionId or session_id of the record
    tool_call_types: tuple = ("tool_use",)   # the `type` of an assistant content block that is a tool call (the block has a `name` and its `input` or `arguments`)
    tool_result_roles: tuple = ()     # roles whose message is the result of a tool call (its content is shown to the model as a tool result, as a user turn)
    reasoning: str = "omit"           # "include": the text of the reasoning blocks of earlier assistant turns is part of the prompts of later calls; "omit": it is not


def load_auto(settings):
    log = cfg.get(settings, "log", dict)
    if cfg.get(settings, "log.detect", str) != "auto":
        raise ConfigError("log.detect must be 'auto'; leave it out to read every file through one mapping")
    unknown = sorted(set(log) - LOG_KEYS)
    if unknown:
        raise ConfigError(f"log has unknown keys {unknown}; known with log.detect: {', '.join(sorted(LOG_KEYS))}")
    choices = {"on_unsupported": ("stop", "exclude"), "on_duplicate": ("stop", "first"), "on_secrets": ("stop", "exclude", "allow")}
    for key, allowed in choices.items():
        if cfg.get(settings, f"log.{key}", str) not in allowed:
            raise ConfigError(f"log.{key} must be one of {', '.join(allowed)}")
    explicit = "mapping" in log
    mapping = ingest.load_mapping({"log": {**log, "mapping": log["mapping"] if explicit else "native"}})
    session = log.get("session")
    message_paths = _path_list(session["message_path"], "log.session.message_path") if isinstance(session, dict) and "message_path" in session else None
    if log["on_secrets"] == "allow" and {"secret_patterns", "secret_entropy", "secret_scanner"} & set(log):
        raise ConfigError("log.on_secrets is 'allow', so log.secret_patterns, log.secret_entropy and log.secret_scanner would never be used; remove them or choose 'stop' or 'exclude'")
    return AutoOptions(log["on_unsupported"], log["on_duplicate"], log["on_secrets"], mapping, explicit, mapping.timestamp_unit, message_paths, sensitive.load_scan(settings))


def _path_list(value, where):
    """A path, or a non-empty list of paths, as a tuple. A value is looked for at each path in turn."""
    if isinstance(value, str):
        return (ingest._check_path(value, where),)
    if isinstance(value, list) and value:
        return tuple(ingest._check_path(p, where) for p in value)
    raise ConfigError(f"{where} must be a path or a non-empty list of paths")


def load_session(settings):
    base = "log.session"
    block = cfg.get(settings, base, dict)
    unknown = sorted(set(block) - SESSION_KEYS)
    if unknown:
        raise ConfigError(f"{base} has unknown keys {unknown}; known: {', '.join(sorted(SESSION_KEYS))}")
    instruction = cfg.get(settings, f"{base}.replay_instruction", str)
    if not instruction.strip():
        raise ConfigError(f"{base}.replay_instruction is empty; it is the system message every replayed turn starts with")
    workflow_by = cfg.get(settings, f"{base}.workflow_by", str)
    if workflow_by not in WORKFLOW_BY:
        raise ConfigError(f"{base}.workflow_by must be one of {', '.join(WORKFLOW_BY)}")
    raw = cfg.get(settings, f"{base}.usage", dict)
    if set(raw) == {"chars_per_token"}:
        per = cfg.get_number(settings, f"{base}.usage.chars_per_token")
        if per <= 0:
            raise ConfigError(f"{base}.usage.chars_per_token must be > 0")
        usage = ("chars", float(per))
    elif {"input", "output"} <= set(raw) <= {"input", "cached", "output", "cache_write"}:
        lists = []
        for name in ("input", "cached", "output", "cache_write"):
            paths = raw.get(name, [])
            if not isinstance(paths, list) or (name in ("input", "output") and not paths):
                raise ConfigError(f"{base}.usage.{name} must be a list of paths" + ("" if name in ("cached", "cache_write") else " with at least one path"))
            lists.append([ingest._check_path(p, f"{base}.usage.{name}") for p in paths])
        usage = ("fields", *lists)
    else:
        raise ConfigError(
            f"{base}.usage must be {{\"input\": [paths], \"output\": [paths], \"cached\": [paths], \"cache_write\": [paths]}} (cached and cache_write are optional) "
            "or {\"chars_per_token\": n}"
        )
    limit = cfg.get_number(settings, f"{base}.max_prompt_tokens", low=1)
    optional = {key: _path_list(block[key], f"{base}.{key}") for key in ("timestamp_path", "id_path", "parent_path", "message_path", "session_id_path") if key in block}
    if ("id_path" in optional) != ("parent_path" in optional):
        raise ConfigError(f"{base}.id_path and {base}.parent_path go together: the chain of parents needs both")
    non_text = cfg.get(settings, f"{base}.non_text", str)
    if non_text not in NON_TEXT:
        raise ConfigError(f"{base}.non_text must be one of {', '.join(NON_TEXT)}")
    kinds = {key: _words(block[key], f"{base}.{key}") for key in ("tool_call_types", "tool_result_roles") if key in block}
    for taken, key, listing in ((BLOCK_TYPES_TAKEN, "tool_call_types", "a block type onism already reads"), (ROLES_TAKEN, "tool_result_roles", "a role onism already reads")):
        clash = [w for w in kinds.get(key, ()) if w in taken]
        if clash:
            raise ConfigError(f"{base}.{key} names {clash[0]!r}, which is {listing}")
    reasoning = block.get("reasoning", "omit")
    if reasoning not in REASONING_CHOICES:
        raise ConfigError(f"{base}.reasoning must be one of {', '.join(REASONING_CHOICES)}")
    return Session(instruction, workflow_by, usage, limit, optional.get("timestamp_path"), optional.get("id_path"), optional.get("parent_path"),
                   non_text, _tools(settings, f"{base}.tool_definitions"), optional.get("message_path"), optional.get("session_id_path"),
                   kinds.get("tool_call_types", ("tool_use",)), kinds.get("tool_result_roles", ()), reasoning)


def _words(value, where):
    """A non-empty list of different non-empty words, as a tuple."""
    if not isinstance(value, list) or not value or not all(isinstance(w, str) and w.strip() for w in value) or len(set(value)) != len(value):
        raise ConfigError(f"{where} must be a non-empty list of different, non-empty words")
    return tuple(value)


def _tools(settings, where):
    """None for "none", else (where the definitions came from, their text)."""
    value = cfg.get(settings, where, (str, dict))
    if value == "none":
        return None
    if isinstance(value, dict) and len(value) == 1 and "text" in value and isinstance(value["text"], str):
        text, source = value["text"], "inline text"
    elif isinstance(value, dict) and len(value) == 1 and "file" in value and isinstance(value["file"], str) and value["file"]:
        try:
            text = Path(value["file"]).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"{where}: cannot read {value['file']}: {exc.strerror}") from exc
        source = f"file {Path(value['file']).name}"
    else:
        raise ConfigError(f"{where} must be \"none\", {{\"file\": path}} or {{\"text\": ...}}")
    if not text.strip():
        raise ConfigError(f"{where} is empty; use \"none\" when the model was shown no tools")
    return source + f", sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}", text


# ---- recognising a shape ----------------------------------------------------------------------------------------


def _is_message(value, roles=()):
    return isinstance(value, dict) and value.get("role") in ("user", "assistant", *roles) and "content" in value


def event_message(record, paths=None, roles=()):
    """The message an event record carries: the first of `paths` that holds one, else its own `message`. None when it holds none.
    `roles` are the roles of tool results, which count as messages here."""
    for path in paths or ():
        message = _opt(record, (path,))
        if _is_message(message, roles):
            return message
    return record["message"] if _is_message(record.get("message"), roles) else None


def looks_like_events(record, paths=None):
    return event_message(record, paths) is not None


def looks_like_session_object(record):
    messages = record.get("messages")
    return (
        isinstance(messages, list)
        and bool(messages)
        and all(isinstance(m, dict) and "role" in m and "content" in m for m in messages)
        and any(m["role"] == "assistant" for m in messages)
    )


def _sniff(path, display, mapping, incomplete):
    sample, records = [], ingest.iter_records(path, display, mapping, incomplete)
    for item in records:
        sample.append(item)
        if len(sample) >= SNIFF:
            break
    records.close()
    return sample


def _has_output_field(record, mapping):
    spec = mapping.fields["output"]
    return spec[0] == "const" or ingest._first(record, spec[1])[0] is not None


def detect_shape(sample, display, opts):
    """One of session_events, native, mapped, session_object, empty. Raises LogFormatError when none fits."""
    if not sample:
        return "empty"
    if any(looks_like_events(record, opts.message_paths) for _, record, _, _ in sample):
        return "session_events"
    where, record, text_source, default_id = sample[0]
    call_shape = "mapped" if opts.explicit_mapping else "native"
    try:
        ingest.build_call(record, where, opts.mapping, default_id, text_source)
        return call_shape
    except ingest.Unsupported:
        # a call record whose conversation holds something a text replay cannot carry; a session has no output field at all
        if _has_output_field(record, opts.mapping) or not looks_like_session_object(record):
            return call_shape
        problem = "no output field"
    except LogFormatError as exc:
        problem = str(exc)
    if looks_like_session_object(record):
        return "session_object"
    raise LogFormatError(
        f"{display}: no shape onism knows reads this file (session events, one call per record, one session per record). "
        f"Read as a call record: {problem}. Run `onism inspect --logs {display}` to see its fields and a draft mapping"
    )


# ---- sessions to calls ------------------------------------------------------------------------------------------


@dataclass
class _Node:
    where: str
    rid: object
    parent: object
    role: str
    content: object
    msg_id: object
    model: object
    message: dict
    stamp: object


@dataclass
class _Turn:
    role: str
    nodes: list
    msg_id: object
    text: object = None        # rendered once
    rich: object = None        # the same with the text of reasoning blocks, which only the prompts of later calls carry (log.session.reasoning)
    problem: object = None     # the Unsupported reason, when rendering failed
    tools: list = field(default_factory=list)
    hidden: int = 0
    kinds: list = field(default_factory=list)       # what the scan found in `rich`, which is what a later call carries
    own_kinds: list = field(default_factory=list)   # what it found in `text`, which is all that this turn's own call carries
    omitted: list = field(default_factory=list)   # the kinds of the non-text parts written as placeholders
    masked: list = field(default_factory=list)    # the kinds a masking scan replaced in this turn's text (analysis only, never a replay)


def _opt(obj, paths):
    """The value at the first of `paths` (a tuple, or None for no path) where there is one that is not null."""
    for path in paths or ():
        found, value = ingest.get_path(obj, path)
        if found and value is not None:
            return value
    return None


def _node(where, record, message, session, sid_model=None):
    rid, parent = _opt(record, session.id_path), _opt(record, session.parent_path)
    for name, value in (("id", rid), ("parent", parent)):
        if value is not None and (isinstance(value, (dict, list, bool))):
            raise LogFormatError(f"{where}: the {name} at log.session.{name}_path must be a string or a number")
    msg_id = message.get("id")
    model = message.get("model") if isinstance(message.get("model"), str) and message.get("model") else sid_model
    role, content = message["role"], message["content"]
    if role in session.tool_result_roles:
        role, content = "user", [{"type": "tool_result", "content": content}]   # a message of its own role that holds a tool's result: the model reads it as a user turn
    return _Node(where, None if rid is None else str(rid), None if parent is None else str(parent), role, content,
                 None if msg_id is None else str(msg_id), model, message, _opt(record, session.timestamp_path))


def _group(nodes):
    """Turns in file order. Blocks of one assistant message that share an id are joined, wherever they sit."""
    turns, by_id = [], {}
    for node in nodes:
        if node.role == "assistant" and node.msg_id is not None and node.msg_id in by_id:
            by_id[node.msg_id].nodes.append(node)
            continue
        turn = _Turn(node.role, [node], node.msg_id)
        turns.append(turn)
        if node.role == "assistant" and node.msg_id is not None:
            by_id[node.msg_id] = turn
    return turns


def _before(turns, links, session):
    """For each turn, the turns that came before it in its own conversation, oldest first.

    `links` is None for a session object: its `messages` list is the conversation, in order, and has no side threads.
    """
    if links is None or session.parent_path is None:
        return [turns[:i] for i in range(len(turns))]
    owner = {n.rid: i for i, t in enumerate(turns) for n in t.nodes if n.rid is not None}
    parent_turn = []
    for i, turn in enumerate(turns):
        pid, seen, found = turn.nodes[0].parent, set(), None
        while pid is not None and pid not in seen:
            seen.add(pid)
            if pid in owner and owner[pid] != i:
                found = owner[pid]
                break
            pid = links.get(pid)
        parent_turn.append(found)
    chains = []
    for i in range(len(turns)):
        chain, seen, j = [], {i}, parent_turn[i]
        while j is not None and j not in seen:
            seen.add(j)
            chain.append(j)
            j = parent_turn[j]
        chains.append([turns[k] for k in reversed(chain)])
    return chains


def _placeholder(kind):
    return f"[{kind} omitted]"


def _flatten(content, turn, placeholder):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                if not placeholder:
                    raise ingest.Unsupported(f"non-text part in a tool result ({kind})")
                turn.omitted.append(kind)
                parts.append(_placeholder(kind))
        return "\n".join(parts)
    raise LogFormatError("a tool result's content must be text or a list of parts")


def canonical_arguments(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _render(turn, session, scan):
    """The turn as text. Memoised on the turn: what it needs (a reason it cannot be replayed, the tools it calls,
    the credentials it seems to hold) is worked out once however many later calls carry it. With `placeholder`, a part
    that is not text is written as `[KIND omitted]` and its kind is kept in `turn.omitted`."""
    if turn.text is not None or turn.problem is not None:
        return
    placeholder = session.non_text == "placeholder"
    parts, reasoning_at = [], []
    try:
        for node in turn.nodes:
            content = node.content
            if isinstance(content, str):
                parts.append(content)
                continue
            if not isinstance(content, list):
                raise LogFormatError(f"{node.where}: message content must be text or a list of blocks")
            for block in content:
                if not isinstance(block, dict) or not isinstance(block.get("type"), str):
                    raise LogFormatError(f"{node.where}: a content block is not an object with a type")
                kind = block["type"]
                if kind == "text":
                    if not isinstance(block.get("text"), str):
                        raise LogFormatError(f"{node.where}: a text block has no text")
                    parts.append(block["text"])
                elif kind in ("thinking", "redacted_thinking"):
                    turn.hidden += 1
                    if kind == "thinking" and session.reasoning == "include" and isinstance(block.get("thinking"), str) and block["thinking"].strip():
                        reasoning_at.append((len(parts), REASONING + block["thinking"]))
                elif kind in session.tool_call_types and turn.role == "assistant":
                    name = block.get("name")
                    arguments = block["input"] if "input" in block else block.get("arguments", {})
                    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
                        raise LogFormatError(f"{node.where}: a tool call needs a name and an input object")
                    turn.tools.append(name)
                    parts.append(f"{TOOL_CALL}{name} {canonical_arguments(arguments)}")
                elif kind == "tool_result" and turn.role == "user":
                    parts.append(TOOL_RESULT + _flatten(block.get("content"), turn, placeholder))
                elif placeholder:
                    turn.omitted.append(kind)
                    parts.append(_placeholder(kind))
                else:
                    raise ingest.Unsupported(f"content block ({kind})")
    except ingest.Unsupported as exc:
        turn.problem = str(exc)
        return
    turn.text = "\n".join(p for p in parts if p.strip())
    with_reasoning = list(parts)
    for position, text in reversed(reasoning_at):
        with_reasoning.insert(position, text)
    turn.rich = "\n".join(p for p in with_reasoning if p.strip())
    if scan.masking:
        same = turn.rich == turn.text
        turn.rich, turn.masked = scan.mask(turn.rich)
        turn.text = turn.rich if same else scan.mask(turn.text)[0]
    turn.kinds = scan.find(turn.rich)
    turn.own_kinds = turn.kinds if turn.rich == turn.text else scan.find(turn.text)


def _number(value, where, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LogFormatError(f"{where}: usage field '{name}' must be a non-negative integer, got {value!r}")
    return value


def _usage(turn, session, where):
    """(input tokens including cached and written, cached, written to a cache, output) from the usage the message carries, or None when it carries none.
    Every record of one message must say the same."""
    _, input_paths, cached_paths, output_paths, write_paths = session.usage
    seen = set()
    for node in turn.nodes:
        got = {}
        for group, paths in (("input", input_paths), ("cached", cached_paths), ("output", output_paths), ("write", write_paths)):
            values = []
            for path in paths:
                found, value = ingest.get_path(node.message, path)
                if found and value is not None:
                    values.append(_number(value, node.where, path))
            got[group] = sum(values) if values else None
        seen.add((got["input"], got["cached"], got["write"], got["output"]))
    if len(seen) > 1:
        raise LogFormatError(f"{where}: the records of one message report different usage {sorted(map(str, seen))}; onism will not choose")
    fresh, cached, written, out = next(iter(seen))
    if fresh is None and cached is None and written is None or out is None:
        return None
    return (fresh or 0) + (cached or 0) + (written or 0), cached or 0, written or 0, out


def _workflow(turn, how):
    if how == "single":
        return "agent-step"
    if how == "tool_or_text":
        return "agent-tool" if turn.tools else "agent-text"
    return f"tool-{turn.tools[0]}" if turn.tools else "agent-text"


def _merged(rendered):
    out = []
    for role, text in rendered:
        if out and out[-1][0] == role:
            out[-1] = (role, out[-1][1] + "\n\n" + text)
        else:
            out.append((role, text))
    return out


def session_calls(display, sid, nodes, links, session, mapping_unit, extra_system, default_model, replaced, scan):
    """Yield ("call", where, Call, secret kinds) or ("skip", where, reason) for every assistant message of one session.

    `replaced` is a Counter that gets the kind of every non-text part written as a placeholder, once per turn."""
    tools = [] if session.tools is None else [("system", "The assistant had these tools:\n" + session.tools[1])]
    turns = _group(nodes)
    chains = _before(turns, links, session)
    for index, turn in enumerate(turns):
        if turn.role != "assistant":
            continue
        where = f"{display} session {sid} message {turn.msg_id if turn.msg_id is not None else index + 1}"
        for t in (*chains[index], turn):
            _render(t, session, scan)
        try:
            history = chains[index]
            problem = next((t.problem for t in (*history, turn) if t.problem), None)
            if problem:
                raise ingest.Unsupported(problem)
            if not any(t.role == "user" for t in history):
                raise ingest.Unsupported("no user message before this turn")
            if turn.omitted:
                raise ingest.Unsupported(f"the answer holds a part that is not text ({turn.omitted[0]})")
            if not turn.text.strip():
                raise ingest.Unsupported("turn without visible output" + (" (reasoning only)" if turn.hidden else ""))
            model = next((n.model for n in turn.nodes if n.model), None) or default_model
            if not model:
                raise LogFormatError(f"{where}: no model (message.model, or `model` on the session)")
            rendered = _merged([(t.role, t.rich) for t in history if t.rich.strip()])
            messages = tuple([("system", session.instruction)] + tools + [("system", s) for s in extra_system] + rendered)
            users = [text for role, text in rendered if role == "user"]
            if not users:
                raise ingest.Unsupported("no user text before this turn")
            if rendered[-1][0] != "user":
                # a replay drops trailing assistant messages (they would be the answer itself), which here would be a turn of the prompt
                raise ingest.Unsupported("this turn follows an assistant turn, not a user turn")
            if session.usage[0] == "chars":
                size = sum(len(text) for _, text in messages) + len(messages) - 1
                tokens_in, cached, written, tokens_out, estimated = max(1, math.ceil(size / session.usage[1])), 0, 0, max(1, math.ceil(len(turn.text) / session.usage[1])), True
            else:
                found = _usage(turn, session, where)
                if found is None:
                    raise ingest.Unsupported("message without usage")
                (tokens_in, cached, written, tokens_out), estimated = found, False
                if tokens_in == 0:
                    raise ingest.Unsupported("the usage counts no input tokens (a request that failed or was aborted)")
            if tokens_in > session.max_prompt_tokens:
                raise ingest.Unsupported("prompt above log.session.max_prompt_tokens")
            raw_stamp = turn.nodes[0].stamp
            stamp = None if raw_stamp is None else ingest._timestamp(raw_stamp, mapping_unit, where)
            call = Call(
                call_id=f"{sid}:{turn.msg_id if turn.msg_id is not None else index + 1}", model=model, system=session.instruction,
                prompt=users[-1], messages=messages, output=turn.text, input_tokens=tokens_in, output_tokens=tokens_out,
                timestamp=stamp, workflow=_workflow(turn, session.workflow_by), accepted=None, tokens_estimated=estimated,
                cached_tokens=cached, cache_write_tokens=written,
                masked=any(t.masked for t in (*history, turn)),
            )
        except ingest.Unsupported as exc:
            yield "skip", where, str(exc)
            continue
        kinds = []
        for found in (*(t.kinds for t in history), turn.own_kinds):
            kinds += [k for k in found if k not in kinds]
        yield "call", where, call, kinds
    replaced.update(kind for t in turns for kind in t.omitted)


def _events(sample_or_records, display, default_sid, session):
    """{session id: (nodes, links, metadata records)} from the records of one events file."""
    sessions = {}
    for where, record, _, _ in sample_or_records:
        named = _opt(record, session.session_id_paths)
        if named is not None and (isinstance(named, bool) or not isinstance(named, (str, int)) or named == ""):
            raise LogFormatError(f"{where}: the session id at log.session.session_id_path must be a non-empty string or a number")
        sid = str(named) if named is not None else next((record[k] for k in ("sessionId", "session_id") if isinstance(record.get(k), str) and record[k]), default_sid)
        nodes, links, meta = sessions.setdefault(sid, ([], {}, [0]))
        rid = _opt(record, session.id_path)
        if rid is not None:
            links[str(rid)] = None if _opt(record, session.parent_path) is None else str(_opt(record, session.parent_path))
        message = event_message(record, session.message_paths, session.tool_result_roles)
        if message is not None:
            nodes.append(_node(where, record, message, session))
        else:
            meta[0] += 1
    return sessions


def _object(where, record, default_sid, session):
    sid = next((str(record[k]) for k in ("id", "session_id") if isinstance(record.get(k), (str, int)) and not isinstance(record.get(k), bool)), default_sid)
    default_model = record.get("model") if isinstance(record.get("model"), str) else None
    nodes, system = [], []
    for number, message in enumerate(record["messages"], start=1):
        here = f"{where} message {number}"
        if not isinstance(message, dict) or "role" not in message or "content" not in message:
            raise LogFormatError(f"{here}: a message needs a role and content")
        if message["role"] == "system":
            system.append(ingest._text(message["content"], here))
        elif message["role"] in ("user", "assistant"):
            nodes.append(_node(here, message, message, session))
        else:
            raise LogFormatError(f"{here}: unknown role {message['role']!r}")
    return sid, nodes, None, system, default_model


def _coverage(call):
    """How much of the input the logged model read is in the replayed prompt, with 4 characters to a token."""
    return sum(len(text) for _, text in call.messages) / 4 / call.input_tokens


def _find_message(value, prefix=(), depth=0):
    """The dotted path of the first object inside `value` that is a message (objects only, keys in sorted order, at most
    MESSAGE_DEPTH levels down). None when there is none, or when `value` itself is the message."""
    if prefix and _is_message(value):
        return ".".join(prefix)
    if depth >= MESSAGE_DEPTH or not isinstance(value, dict):
        return None
    for key in sorted(k for k in value if isinstance(k, str) and k and "." not in k):
        found = _find_message(value[key], prefix + (key,), depth + 1)
        if found is not None:
            return found
    return None


def find_message_paths(paths):
    """Where the messages are, in files whose records wrap them: the distinct paths found in the first records of every file that
    no known shape reads, sorted. [] when there is none, or more than MESSAGE_PATHS_MAX different ones."""
    probe = AutoOptions("exclude", "first", "exclude", ingest.NATIVE, False, "seconds")
    found = set()
    for path, display in ingest.resolve_sources(paths):
        sample = _sniff(path, display, ingest.NATIVE, [])
        try:
            detect_shape(sample, display, probe)
            continue
        except LogFormatError:
            pass
        found.update(p for p in (_find_message(record) for _, record, _, _ in sample if isinstance(record, dict)) if p is not None)
    return sorted(found) if len(found) <= MESSAGE_PATHS_MAX else []


def describe(paths, message_paths=None):
    """What the files look like when there are no settings yet: ({file: shape}, assistant messages seen, record keys seen).

    A shape is one of the names `detect_shape` gives, or "unknown". Only the first records of each file are looked at.
    `message_paths` (from `find_message_paths`) says where the records of wrapped events hold their message.
    Used by `init` and `inspect`, to say what a folder holds and to draft the `log` block.
    """
    probe = AutoOptions("exclude", "first", "exclude", ingest.NATIVE, False, "seconds", tuple(message_paths) if message_paths else None)
    shapes, assistants, keys = {}, [], Counter()
    for path, display in ingest.resolve_sources(paths):
        sample = _sniff(path, display, ingest.NATIVE, [])
        try:
            shape = detect_shape(sample, display, probe)
        except LogFormatError:
            shape = "unknown"
        shapes[display] = shape
        if shape == "session_events":
            for _, record, _, _ in sample:
                message = event_message(record, probe.message_paths)
                if message is not None:
                    keys.update(record.keys())
                    if message["role"] == "assistant":
                        assistants.append(message)
        elif shape == "session_object":
            for _, record, _, _ in sample:
                for message in record["messages"]:
                    if isinstance(message, dict):
                        keys.update(message.keys())
                        if message.get("role") == "assistant":
                            assistants.append(message)
    return shapes, assistants[:SNIFF], keys


def propose_tool_words(paths, message_paths=None):
    """(block types that look like tool calls, roles that look like tool results), from the first records of each events file.

    A block of an assistant message whose type onism does not read, and that has a `name` and `input` or `arguments`, looks like a
    tool call. A message whose role onism does not read, and that names the call it answers (a key that holds `toolcallid`,
    `tool_call_id` or `tool_use_id` once case and underscores are ignored), looks like a tool result. A guess from names."""
    types, roles = Counter(), Counter()
    wanted = {"toolcallid", "tooluseid"}
    for path, display in ingest.resolve_sources(paths):
        for _, record, _, _ in _sniff(path, display, ingest.NATIVE, []):
            candidates = [record["message"]] if isinstance(record.get("message"), dict) else []
            candidates += [m for m in (_opt(record, (p,)) for p in message_paths or ()) if isinstance(m, dict)]
            for message in candidates:
                role = message.get("role")
                if isinstance(role, str) and role not in ROLES_TAKEN and any(k.lower().replace("_", "") in wanted for k in message):
                    roles[role] += 1
                if role == "assistant" and isinstance(message.get("content"), list):
                    for block in message["content"]:
                        if (isinstance(block, dict) and isinstance(block.get("type"), str) and block["type"] not in BLOCK_TYPES_TAKEN + ("tool_use",)
                                and isinstance(block.get("name"), str) and ("input" in block or "arguments" in block)):
                            types[block["type"]] += 1
    return sorted(types), sorted(roles)


# ---- reading a folder -------------------------------------------------------------------------------------------


def read_auto(paths, settings):
    opts = load_auto(settings)
    session = None
    calls, excluded, first_seen, per_source, shapes, n_records, replaced = [], Counter(), {}, [], Counter(), 0, Counter()
    coverage, incomplete = [], []

    def admit(call, where, kinds):
        if call.call_id in first_seen:
            if opts.on_duplicate == "stop":
                raise LogFormatError(
                    f"{where}: duplicate id {call.call_id!r} (first at {first_seen[call.call_id]}); the same call is in two files. "
                    "Set log.on_duplicate to 'first' to count each id once"
                )
            excluded["duplicate of a call read earlier (same id)"] += 1
            return False
        if kinds and opts.on_secrets != "allow":
            if opts.on_secrets == "stop":
                raise LogFormatError(
                    f"{where}: the text looks like it holds a credential ({kinds[0]}). A replay would send it to the models you named. "
                    "Set log.on_secrets to 'exclude' to leave such calls out, or 'allow' if you have checked"
                )
            excluded[f"possible credential ({kinds[0]})"] += 1
            return False
        first_seen[call.call_id] = where
        calls.append(call)
        return True

    def unsupported(where, reason):
        if opts.on_unsupported == "stop":
            raise LogFormatError(
                f"{where}: {reason}; onism replays text only. Set log.on_unsupported to 'exclude' to leave such calls out "
                "(they are then counted in the report)"
            )
        excluded[reason] += 1

    for path, display in ingest.resolve_sources(paths):
        sniffed = []
        sample = _sniff(path, display, opts.mapping, sniffed)
        shape = detect_shape(sample, display, opts)
        shapes[shape] += 1
        info = {"name": display, "shape": shape, "records": 0, "calls": 0, "metadata_records": 0}
        per_source.append(info)
        before = len(calls)
        if shape == "empty":
            incomplete.extend(sniffed)   # a file with nothing but a line still being written
            continue
        if shape in ("native", "mapped"):
            for where, record, text_source, default_id in ingest.iter_records(path, display, opts.mapping, incomplete):
                info["records"] += 1
                n_records += 1
                try:
                    call = ingest.build_call(record, where, opts.mapping, default_id, text_source)
                except ingest.Unsupported as exc:
                    unsupported(where, str(exc))
                    continue
                kinds = opts.scan.find("\n".join(text for _, text in call.messages) + "\n" + call.output)
                admit(call, where, kinds)
        else:
            if session is None:
                session = load_session(settings)
            groups = []
            records = list(ingest.iter_records(path, display, opts.mapping, incomplete))
            if shape == "session_events":
                for sid, (nodes, links, meta) in _events(records, display, display, session).items():
                    groups.append((sid, nodes, links, [], None))
                    info["metadata_records"] += meta[0]
            else:
                for where, record, _, default_id in records:
                    if not looks_like_session_object(record):
                        raise LogFormatError(f"{where}: this file holds sessions, but this record is not one (a `messages` list with an assistant message)")
                    sid, nodes, links, system, model = _object(where, record, f"{display}#{default_id.rsplit(':', 1)[-1]}", session)
                    groups.append((sid, nodes, links, system, model))
            info["records"] = sum(len(g[1]) for g in groups)
            for sid, nodes, links, system, model in groups:
                for item in session_calls(display, sid, nodes, links, session, opts.unit, system, model, replaced, opts.scan):
                    n_records += 1
                    if item[0] == "skip":
                        unsupported(item[1], item[2])
                    elif admit(item[2], item[1], item[3]) and session.usage[0] != "chars":
                        coverage.append(_coverage(item[2]))
        info["calls"] = len(calls) - before
    if not calls:
        extra = f" ({sum(excluded.values())} were left out: {dict(excluded)})" if excluded else ""
        if incomplete:
            extra += f" (the last line of {', '.join(incomplete)} was still being written and was left out)"
        raise LogFormatError(f"{', '.join(s['name'] for s in per_source)} hold no calls{extra}")
    tools = None if session is None or session.tools is None else session.tools[0]
    return ingest.LogRead(calls=calls, excluded=dict(excluded), n_records=n_records, sources=per_source, shapes=dict(shapes), replaced=dict(replaced), tool_definitions=tools,
                         prompt_coverage=median(coverage) if coverage else None, incomplete=tuple(incomplete))
