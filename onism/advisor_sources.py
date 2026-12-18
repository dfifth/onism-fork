"""Scoped local discovery. No settings, executables or paths come from a transcript."""
import hashlib
import io
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from statistics import median
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from . import advisor_coverage, advisor_ledger, advisor_metadata, advisor_webevents, ingest, sensitive, sessions
from .errors import ConfigError, LogFormatError
from .advisor_formats import (
    _aider_history, _assistant_export_branches, _chat_export, _compact, _conversation_log, _copilot, _count,
    _digest, _envelope, _epoch, _events, _gemini, _gemini_result, _langfuse, _lmstudio, _meta, _mlflow, _native,
    _opencode, _opencode_lines, _otel_attrs, _otel_json, _otel_text, _pi, _replay, _responses, _takeout, _usage)

MAX_FILES = 10000
MAX_FILE = 32 << 20
MAX_TOTAL = 256 << 20
MAX_TURNS = 4000
MAX_LINKS = 20000
MAX_RETAINED = 512 << 20   # bytes of context text and references kept across all session calls
MAX_ROWS = 100_000
MAX_LEDGER_ROWS = 2_000_000   # rows of one ledger file (a ledger row is a few hundred bytes of counts)
MAX_DB_ROWS = 400_000
BAD_ROW = (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError,
           RecursionError, LogFormatError, ingest.Unsupported)
BAD_FILE = BAD_ROW + (OSError, zipfile.BadZipFile, RuntimeError, EOFError, zlib.error, sqlite3.Error)
# The analysis sends no text anywhere, so credential-like text is masked and the rest of the conversation is analyzed.
# What masking cannot locate still leaves the request out. check-quality never replays a request that was masked.
SCAN = sensitive.masking(sensitive.load_scan({"log": {}}))
SESSION = sessions.Session("", "tool_or_text", ("chars", 4), 2_000_000, ("timestamp",),
                           None, None, "placeholder", None, tool_result_roles=("tool",))
SUFFIXES = (".json", ".jsonl", ".ndjson", ".zip", ".csv")
# Companion files of supported histories. They hold no conversation of their own.
SIDECARS = re.compile(r"(?:.*[.]meta[.]json|ui_messages[.]json|task_metadata[.]json|history_item[.]json|_index[.]json|"
                      r"taskHistory[.]json|sessions[.]json|workspace[.]json|journal[.]jsonl)", re.I)
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]{1,160}")
PROVIDER_ID = re.compile(r"(?:msg|resp|chatcmpl|req)[-_][A-Za-z0-9]{8,}")
CHAT_MEMBER = re.compile(r"conversations(?:[-_][0-9]+)?[.]json", re.I)
TAKEOUT_MEMBER = re.compile(r"(?:[^/]+/){1,3}[^/]*Gemini[^/]*/MyActivity[.]json", re.I)
# Names used by the coding agent's own configuration folder are assembled so that this file stays free of them.
AGENT_HOME = "." + "cla" + "ude"
AGENT_ENV = "CLA" + "UDE_CONFIG_DIR"
CLINE_DIR = "saoudrizwan." + "cla" + "ude-dev"
SUBAGENT = "subagent:"   # prefix of the workflow label of a request a subagent made
API_ADAPTERS = ("chat-completions", "responses", "ollama", "native", "langfuse", "mlflow", "otel")


def _safe(path):
    return not any(p.is_symlink() or getattr(p, "is_junction", lambda: False)()
                   for p in (path, *path.parents))


def _wanted(path):
    name = path.name.lower()
    return bool(path.suffix.lower() in SUFFIXES or name == ".aider.chat.history.md"
                or re.fullmatch(r"(?:server(?:-[0-9]+)?|[a-z0-9_.-]*ollama[a-z0-9_.-]*)[.]log", name)
                or re.fullmatch(r"opencode(?:-[a-z0-9_.-]+)?[.]db", name))


def _files(path, depth=0):
    if depth > 16 or not _safe(path):
        return
    if path.is_file():
        if _wanted(path):
            yield path
    elif path.is_dir():
        try:
            for child in sorted(path.iterdir()):
                if child.name not in (".git", "node_modules", ".venv"):
                    yield from _files(child, depth + 1)
        except OSError:
            return


def _flat(root, pattern):
    """Direct children only. Used where a documented folder also holds large unrelated data."""
    if not _safe(root) or not root.is_dir():
        return []
    try:
        return [p for p in sorted(root.iterdir()) if p.is_file() and p.match(pattern) and _safe(p)]
    except OSError:
        return []


def _roots():
    home = Path.home()
    config = home / ".config"
    local = home
    if sys.platform == "darwin":
        config = home / "Library/Application Support"
    elif os.name == "nt":
        config = Path(os.getenv("APPDATA") or home / "AppData/Roaming")
        local = Path(os.getenv("LOCALAPPDATA") or home / "AppData/Local")
    xdg = Path(os.getenv("XDG_DATA_HOME") or home / ".local/share")
    extensions = config / "Code/User/globalStorage"
    code_user = config / "Code/User"
    agent = Path(os.getenv(AGENT_ENV) or home / AGENT_HOME)
    codex = Path(os.getenv("CODEX_HOME") or home / ".codex")
    opencode = xdg / "opencode"
    pi_agent = Path(os.getenv("PI_CODING_AGENT_DIR") or home / ".pi/agent")
    ollama = (local / "Ollama") if os.name == "nt" else home / ".ollama/logs"
    # name: [(root, glob, recursive)]. A glob is matched against the end of each path.
    return {
        "codex": [(codex / "sessions", "*.jsonl", True), (codex / "archived_sessions", "*.jsonl", True)],
        "code": [(agent / "projects", "*.jsonl", True)],
        "pi": [(pi_agent / "sessions", "*.jsonl", True)],
        "cursor": [(home / ".cursor/projects", "*/agent-transcripts/**/*.jsonl", True)],
        "gemini": [(home / ".gemini" / "tmp", "*/chats/session-*.json*", True)],
        "continue": [(home / ".continue/sessions", "*.json", True),
                     (home / ".continue/dev_data", "chatInteraction.jsonl", True),
                     (home / ".continue/dev_data", "tokensGenerated.jsonl", True)],
        "copilot": [(home / ".copilot/session-state", "events.jsonl", True)],
        "copilot-chat": [(code_user / "workspaceStorage", "*/chatSessions/*.json*", True),
                         (code_user / "globalStorage/emptyWindowChatSessions", "*.json*", True)],
        "cline": [(extensions / (CLINE_DIR + "/tasks"), "api_conversation_history.json", True)],
        "roo": [(extensions / "rooveterinaryinc.roo-cline/tasks", "api_conversation_history.json", True)],
        "lmstudio": [(home / ".lmstudio/conversations", "*.conversation.json", True),
                     (home / ".cache/lm-studio/conversations", "*.conversation.json", True)],
        "opencode": [(opencode / "storage/message", "*/msg_*.json", True), (opencode, "opencode*.db", False)],
        "ollama": [(ollama, "server*.log", False)],
    }


def discover(names):
    roots = _roots()
    found = {}
    for name in names or roots:
        if name not in roots:
            raise ConfigError("Choose a local source from " + ", ".join(roots))
        paths = []
        for root, pattern, deep in roots[name]:
            candidates = _files(root) if deep else _flat(root, pattern)
            for path in candidates:
                if (path.match(pattern) or (name == "cursor" and "agent-transcripts" in path.parts
                                            and path.suffix == ".jsonl")) and (
                        name != "continue" or path.name != "sessions.json"):
                    paths.append(path)
                    if len(paths) > MAX_FILES:
                        break
            if len(paths) > MAX_FILES:
                break
        if paths:
            found[name] = paths
    return found


def _documents(path, raw, budget, counts):
    if path.suffix.lower() != ".zip":
        yield raw, 0
        return
    # Match exact root names only. Do not inflate other account data or attachments.
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [m for m in archive.infolist()
                   if CHAT_MEMBER.fullmatch(m.filename)
                   or (TAKEOUT_MEMBER.fullmatch(m.filename) and ".." not in m.filename.split("/"))]
        if not members or len(members) > 1024:
            raise ValueError()
        for member in members:
            if member.file_size > MAX_FILE:
                counts["oversized_members"] += 1
                continue
            if member.file_size > budget:
                counts["limit_reached"] += 1
                return
            budget -= member.file_size
            if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                counts["unsupported"] += 1
                continue
            try:
                with archive.open(member) as f:
                    data = f.read(MAX_FILE + 1)
                if len(data) != member.file_size:
                    raise ValueError()
                yield data, len(data)
            except BAD_FILE:
                counts["malformed"] += 1


SPLICE_TRIES = 8
SPLICE_MAX_LINE = 1 << 20


def _spliced(line):
    """The last complete object of a line where a truncated record runs straight into a whole one.

    Two processes appending to one history file can leave `{"a":1,"type":"m{"a":2,...}`: a cut-off record and then a
    complete one on the same line. The whole record at the end is recovered, the cut-off start is lost (the caller counts
    it as malformed). A bounded number of start positions is tried, from the end of the line backwards."""
    text = line.decode("utf-8", "replace").strip()
    if len(text) > SPLICE_MAX_LINE:
        return None
    starts = [m.start() for m in re.finditer(r'\{"', text) if m.start() > 0]
    for start in reversed(starts[-SPLICE_TRIES:]):
        try:
            value, end = json.JSONDecoder().raw_decode(text, start)
        except (ValueError, RecursionError):
            continue
        if end == len(text) and isinstance(value, dict):
            return value
    return None


LINES = (".jsonl", ".ndjson")
STREAM_ABOVE = MAX_FILE   # bytes: a JSON Lines file larger than this is read a line at a time


def _line_rows(lines, counts):
    rows = []
    for line in lines:
        if len(rows) >= MAX_ROWS:
            counts["oversized_documents"] += 1
            break
        if line.strip():
            try:
                rows.append(json.loads(line))
            except BAD_ROW:
                counts["malformed"] += 1
                rescued = _spliced(line)
                if rescued is not None:
                    rows.append(rescued)
    return rows


def _streamed_lines(path, budget, counts):
    """(rows, bytes read, digest) of a JSON Lines file over the per-file limit, read a line at a time so that the file is never
    held whole; or None when one line is itself over the per-file limit. The file stays one document, so a session spread
    over its lines stays whole. The total budget and the row limit bound it as they bound small files."""
    digest, read, lines = hashlib.sha256(), [0], []

    def each(f):
        while True:
            line = f.readline(MAX_FILE + 1)
            if not line:
                return
            if len(line) > MAX_FILE and not line.endswith(b"\n"):
                raise _TooLong()
            if read[0] + len(line) > budget:   # an app still writing the file can grow it past what was checked
                counts["limit_reached"] += 1
                return
            digest.update(line)
            read[0] += len(line)
            yield line

    try:
        with path.open("rb") as f:
            rows = _line_rows(each(f), counts)
    except _TooLong:
        return None
    return rows, read[0], digest.hexdigest()


class _TooLong(Exception):
    pass


def _records(path, raw, counts):
    if path.suffix.lower() in LINES:
        return _line_rows(io.BytesIO(raw), counts)
    data = json.loads(raw)
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        data = data["data"]
    if isinstance(data, list) and len(data) > MAX_ROWS:
        counts["oversized_documents"] += 1
        return []
    return data if isinstance(data, list) else [data]


# ---- format converters that read files or meet a limit; the pure ones live in advisor_formats.py ------------


def _otel(trace, name, info):
    """Chat spans that carry GenAI messages, from a trace row (`spans`) or an OTLP/JSON export (`resourceSpans`).

    Each span is one request: `gen_ai.input.messages` and `gen_ai.output.messages` hold the text, `gen_ai.usage.*` the
    counts. Spans without messages (metadata only) are not read here; `assess` reads those."""
    spans = []   # (span, attributes of its resource)
    if isinstance(trace.get("resourceSpans"), list):
        for resource in trace["resourceSpans"][:MAX_ROWS]:
            if not isinstance(resource, dict):
                continue
            held = _otel_attrs(resource.get("resource") or {})
            for scope in (resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or [])[:MAX_ROWS]:
                spans.extend((s, held) for s in (scope.get("spans") or [])[:MAX_ROWS] if isinstance(s, dict))
    else:
        spans = [(s, _otel_attrs(dict(attributes=s.get("resource_attributes")))) for s in trace["spans"][:MAX_ROWS]
                 if isinstance(s, dict)]
    for span, resource in spans:
        attrs = _otel_attrs(span)
        sent, received = _otel_json(attrs.get("gen_ai.input.messages")), _otel_json(attrs.get("gen_ai.output.messages"))
        if not isinstance(sent, list) or not isinstance(received, list) or not received:
            continue
        messages = []
        system = _otel_json(attrs.get("gen_ai.system_instructions"))
        if system:
            messages.append(dict(role="system", content=_otel_text(system) if isinstance(system, list) else str(system)))
        for m in sent:
            role = m.get("role") if isinstance(m, dict) else None
            role = "system" if role == "developer" else role
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError()
            text = _otel_text(m.get("parts", m.get("content")))
            if role == "tool":   # the model reads a tool result as input, as in the session adapters
                role, text = "user", sessions.TOOL_RESULT + text
            messages.append(dict(role=role, content=text))
        if not any(m["role"] == "user" for m in messages):
            continue
        output = "\n".join(_otel_text(m.get("parts", m.get("content"))) for m in received if isinstance(m, dict))
        tid = str(span.get("trace_id") or span.get("traceId") or trace.get("session_id") or name)
        model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
        usage = {}
        for key, names in (("input_tokens", ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")),
                           ("output_tokens", ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens")),
                           ("cache_read_input_tokens", ("gen_ai.usage.cache_read.input_tokens",)),
                           ("cache_creation_input_tokens", ("gen_ai.usage.cache_creation.input_tokens",))):
            value = next((attrs[n] for n in names if n in attrs), None)
            if isinstance(value, str) and value.isdigit():
                value = int(value)
            if type(value) is int:
                usage[key] = value
        status = span.get("status")
        code = status.get("code") if isinstance(status, dict) else status
        ids = {}
        for key, field in (("user.id", "user_id"), ("enduser.id", "user_id"), ("organization.id", "organization_id"),
                           ("tenant.id", "organization_id"), ("account.id", "account_id")):
            value = attrs.get(key, resource.get(key))
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                ids.setdefault(field, value)
        row = dict(ids, id=str(attrs.get("gen_ai.response.id") or f"{tid}/{span.get('span_id') or span.get('spanId')}"),
                   session_id=str(trace.get("session_id") or tid), messages=messages, output=output,
                   model=model if isinstance(model, str) and model else "unknown", _adapter="otel",
                   timestamp=_epoch(span.get("start_time", span.get("startTimeUnixNano"))))
        if usage:
            row["usage"] = usage
        if code in (2, "2", "STATUS_CODE_ERROR", "ERROR"):
            row["error"] = "error"
        start = _epoch(span.get("start_time", span.get("startTimeUnixNano")))
        end = _epoch(span.get("end_time", span.get("endTimeUnixNano")))
        if start is not None and end is not None and end >= start:
            row["latency_ms"] = (end - start) * 1000
        yield row


_GIN = re.compile(r"\[GIN\]\s+(\d{4})/(\d\d)/(\d\d) - (\d\d):(\d\d):(\d\d)\s+\|\s+(\d{3})\s+\|\s+([^|]+?)\s+\|"
                  r"[^|]*\|\s+(POST|GET)\s+\"(/[^\"]*)\"")
_INFERENCE = ("/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")


def _ollama_log(raw, digest, counts, failures, info):
    """Request lines from an Ollama server log. Prompts and answers are never in this log, so these are metadata."""
    out = []
    for n, line in enumerate(raw.decode("utf-8", "replace").splitlines()[:MAX_ROWS]):
        m = _GIN.search(line)
        if not m or m.group(9) != "POST" or m.group(10) not in _INFERENCE:
            continue
        status = int(m.group(7))
        if status >= 400:
            failures.add(f"{digest}:{n}")
            counts["failed_requests"] += 1
            continue
        when = datetime(*(int(m.group(i)) for i in range(1, 7)), tzinfo=timezone.utc).timestamp()
        out.append(dict(kind="request_metadata", adapter="ollama-log", workflow=m.group(10), model="(unknown)",
                        requests=1, priced_requests=0, usd=None, currency="USD", input_tokens=None,
                        output_tokens=None, cached_tokens=None, start=when, end=None, rid=f"ollama:{digest[:16]}:{n}"))
    info["approximate_timestamps"] += bool(out)
    return out


_LANGFUSE_TYPES = ("GENERATION", "SPAN", "EVENT", "TOOL", "CHAIN", "AGENT", "RETRIEVER", "EMBEDDING", "EVALUATOR", "GUARDRAIL")


def _normalize(rows, prefix, name, counts, info):
    """Convert the shapes that need more than a field rename. Returns (rows, metadata records)."""
    meta, out = [], []
    dicts = [r for r in rows if isinstance(r, dict)]
    if dicts and len(dicts) == len(rows) and all("header" in r and "title" in r and "time" in r for r in dicts):
        info["new_format_records"] += len(rows)
        return list(_takeout(rows, prefix, info)), meta
    for n, r in enumerate(rows):
        if not isinstance(r, dict):
            out.append(r)
            continue
        before = True  # cleared below for rows that no converter claimed
        try:
            event = r.get("eventName")
            if event is None and name in ("tokensGenerated", "chatInteraction") and "eventName" not in r:
                event = name   # the first versions of the development data name the event only by the file
            if r.get("type") in _LANGFUSE_TYPES and isinstance(r.get("id"), str) and ("traceId" in r or "startTime" in r):
                if r["type"] == "GENERATION":
                    generation = _langfuse(r)
                    if generation["messages"] and generation["output"].strip():
                        out.append(generation)
                    else:
                        # exported without its input or output: request-level metadata, read apart (empty fields dropped)
                        out.append({k: v for k, v in r.items() if k not in ("input", "output") or v not in (None, "", [], {})})
                        before = None
                else:
                    info["non_request_observations"] += 1   # spans, tool and chain steps are not model requests
            elif isinstance(r.get("observations"), list) and any(
                    isinstance(o, dict) and o.get("type") in _LANGFUSE_TYPES for o in r["observations"][:50]):
                nested, nested_meta = _normalize(r["observations"][:MAX_ROWS], prefix, name, counts, info)
                out.extend(nested)
                meta.extend(nested_meta)
            elif event == "chatInteraction" and isinstance(r.get("prompt"), str) and isinstance(r.get("completion"), str):
                who = str(r.get("sessionId") or prefix)
                out.append(dict(id=_digest(who, r.get("timestamp"), r["prompt"][:300]), session_id=who, prompt=r["prompt"],
                                output=r["completion"], model=r.get("modelName") or r.get("modelTitle") or "unknown",
                                timestamp=_epoch(r.get("timestamp")), _adapter="continue-dev-data"))
            elif event == "tokensGenerated":
                tin, tout = _count(r.get("promptTokens")), _count(r.get("generatedTokens"))
                if tin is None and tout is None:
                    raise ValueError()
                meta.append(_meta("continue-dev-data", "continue:" + _digest(r.get("timestamp"), r.get("model"), tin, tout,
                                                                              n if r.get("timestamp") is None else ""),
                                  r.get("model") if isinstance(r.get("model"), str) else None, _epoch(r.get("timestamp")),
                                  tin, tout, workflow="tokensGenerated"))
            elif event in ("autocomplete", "chatFeedback", "toolUsage", "editOutcome", "editInteraction", "quickEdit",
                           "nextEditOutcome", "nextEditWithHistory"):
                continue  # other development-data events carry no chat request
            elif "event" in r and isinstance(r.get("properties"), dict) and "user_id" in r and "time" in r:
                p = r["properties"]
                if r["event"] == "message_send":
                    tin, tout = _count(p.get("prompt_tokens")), _count(p.get("completion_tokens"))
                    cost = p.get("cost")
                    usd = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) and 0 <= cost < 1e6 else None
                    if tin is None and tout is None:
                        raise ValueError()
                    meta.append(_meta("aider-analytics", "aider:" + _digest(r.get("user_id"), r.get("time"), tin, tout),
                                      p.get("main_model") if isinstance(p.get("main_model"), str) else None,
                                      _epoch(r.get("time")), tin, tout, usd, "message_send"))
            elif isinstance(r.get("messages"), list) and r["messages"] and isinstance(r["messages"][0], dict) \
                    and isinstance(r["messages"][0].get("versions"), list):
                out.append(_lmstudio(r, name, info))
            elif isinstance(r.get("requests"), list) and any(
                    k in r for k in ("sessionId", "version", "requesterUsername", "responderUsername")):
                out.append(_copilot(r, name))
            elif isinstance(r.get("data"), dict) and isinstance(r["data"].get("spans"), list):
                out.extend(_mlflow(r, name, info))
            elif isinstance(r.get("spans"), list) and any(
                    isinstance(sp, dict) and "mlflow.spanType" in _otel_attrs(sp) for sp in r["spans"][:20]):
                # The trace file MLflow's own file store writes holds the spans at the top level, without `info`.
                first = next((sp for sp in r["spans"] if isinstance(sp, dict)), {})
                out.extend(_mlflow(dict(info=dict(trace_id=first.get("trace_id") or name), data=r), name, info))
            elif (isinstance(r.get("resourceSpans"), list)
                  or isinstance(r.get("spans"), list) and any(isinstance(sp, dict) and (
                      "gen_ai.input.messages" in _otel_attrs(sp)) for sp in r["spans"][:20])):
                out.extend(_otel(r, name, info))
            elif isinstance(r.get("traces"), list):
                for t in r["traces"][:MAX_ROWS]:
                    out.extend(_mlflow(t, name, info))
            else:
                out.append(r)
                before = None
        except BAD_ROW:
            counts["malformed"] += 1
        if before is not None:
            info["new_format_records"] += 1
    return out, meta


def _cline(path, rows, info):
    """Attach per-request token counts from the task's ui_messages.json. Only when requests and answers align."""
    sibling = path.with_name("ui_messages.json")
    answers = [r for r in rows if isinstance(r, dict) and r.get("role") == "assistant"]
    for r in rows:
        if isinstance(r, dict) and type(r.get("ts")) in (int, float) and "timestamp" not in r:
            r["timestamp"] = r["ts"] / 1000
    if not answers or not _safe(sibling) or not sibling.is_file() or sibling.stat().st_size > MAX_FILE:
        return rows
    try:
        events = json.loads(sibling.read_bytes())
        requests = []
        for e in events:
            if e.get("type") == "say" and e.get("say") == "api_req_started" and isinstance(e.get("text"), str):
                body = json.loads(e["text"])
                # A request that was cut off or is still running has no counts yet. It still holds its place, so the
                # others stay aligned with their answers.
                counted = type(body.get("tokensIn")) is int and type(body.get("tokensOut")) is int
                requests.append((body if counted else None, (e.get("modelInfo") or {}).get("modelId")))
    except BAD_FILE:
        info["usage_unmatched_requests"] += len(answers)
        return rows
    if len(requests) != len(answers):
        info["usage_unmatched_requests"] += len(answers)
        return rows
    # Roo Code names task folders with UUIDs and counts cache tokens inside tokensIn; Cline uses millisecond stamps.
    gross = "rooveterinaryinc.roo-cline" in path.parts or bool(re.fullmatch(r"[0-9a-f]{8}-[0-9a-f-]{27}", path.parent.name))
    for answer, (body, model) in zip(answers, requests):
        if body is None:
            continue
        a, b = _count(body["tokensIn"]), _count(body["tokensOut"])
        r, w = _count(body.get("cacheReads")) or 0, _count(body.get("cacheWrites")) or 0
        if a is None or b is None or a <= 0:
            continue
        answer["usage"] = (dict(prompt_tokens=a, completion_tokens=b, cached_tokens=r, cache_write_tokens=w) if gross else
                           dict(input_tokens=a, output_tokens=b, cache_read_input_tokens=r, cache_creation_input_tokens=w))
        if isinstance(model, str) and model:
            answer["model"] = model
    return rows


def _opencode_db(path, counts, info, spend):
    """Messages and parts from the SQLite store of current OpenCode releases, opened read-only. Other tables are not read."""
    con = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=1.0)
    try:
        con.execute("PRAGMA query_only=1")
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        if not {"session", "message", "part"} <= tables:
            counts["unsupported_database"] += 1
            return
        rows_left = MAX_DB_ROWS
        for (sid,) in con.execute("select id from session order by time_created limit 20000").fetchall():
            parts = defaultdict(list)
            for mid, data in con.execute("select message_id, data from part where session_id=? order by time_created, id limit 20000",
                                         (sid,)):
                rows_left -= 1
                if rows_left < 0 or len(data) > MAX_FILE or spend(len(data)):
                    counts["limit_reached"] += 1
                    return
                try:
                    parts[mid].append(json.loads(data))
                except BAD_ROW:
                    counts["malformed"] += 1
            messages = []
            for mid, data in con.execute("select id, data from message where session_id=? order by time_created, id limit ?",
                                         (sid, MAX_TURNS + 1)):
                rows_left -= 1
                try:
                    info_ = json.loads(data)
                    messages.append(dict(info=dict(info_, id=mid, sessionID=sid), parts=parts.get(mid, [])))
                except BAD_ROW:
                    counts["malformed"] += 1
            if messages:
                yield dict(info=dict(id=sid), messages=messages, _adapter="opencode-db")
    finally:
        con.close()


def _opencode_storage(files, counts, spend):
    """One session from the JSON tree older OpenCode releases wrote: message files with parts in a sibling tree."""
    sid = files[0].parent.name
    storage = files[0].parents[2]
    messages = []
    for f in files[:MAX_TURNS + 1]:
        try:
            msg = json.loads(f.read_bytes())
            if not SAFE_ID.fullmatch(str(msg.get("id"))) or spend(f.stat().st_size):
                raise ValueError()
        except BAD_FILE:
            counts["malformed"] += 1
            continue
        parts = []
        for folder in (storage / "part" / msg["id"], storage / "part" / sid / msg["id"]):
            if not _safe(folder) or not folder.is_dir():
                continue
            for pf in sorted(folder.iterdir())[:500]:
                try:
                    if pf.suffix == ".json" and _safe(pf) and pf.stat().st_size <= (1 << 20) and not spend(pf.stat().st_size):
                        parts.append(json.loads(pf.read_bytes()))
                except BAD_FILE:
                    counts["malformed"] += 1
        messages.append(dict(info=msg, parts=parts))
    messages.sort(key=lambda m: (((m["info"].get("time") or {}).get("created") or 0), str(m["info"]["id"])))
    return dict(info=dict(id=sid), messages=messages, _adapter="opencode-storage")


PI_ROLES = ("user", "assistant", "toolResult")


def _stamp(value):
    """The value when it reads as a time, else None. One redacted or garbled time must not discard a whole file."""
    if value is None:
        return None
    try:
        ingest._timestamp(value, "seconds", "")
    except BAD_ROW:
        return None
    return value


def _messages(row):
    messages = row.get("messages") or row.get("chat_messages") or row.get("history")
    for item in messages:
        m = item.get("message", item)
        logs = item.get("promptLogs") if isinstance(item.get("promptLogs"), list) else []
        if logs and isinstance(logs[-1], dict) and not m.get("model"):
            # Continue sessions record the model of a reply in the prompt log beside it.
            named = logs[-1].get("modelTitle") or (logs[-1].get("completionOptions") or {}).get("model")
            if isinstance(named, str) and named.strip():
                m = dict(m, model=named.strip()[:120])
        role = m.get("role") or m.get("sender") or m.get("type")
        if role in ("info", "error", "warning"):
            continue
        if role == "gemini":
            role = "assistant"
        if role == "human":
            role = "user"
        body = m.get("content") or m.get("text", "")
        if isinstance(body, list):
            body = [dict(p, type="text") if isinstance(p, dict) and "text" in p and "type" not in p
                    else p for p in body]
        if m.get("type") == "gemini" and m.get("tokens"):
            t = m["tokens"]
            m = dict(m, usage=dict(input_tokens=t.get("input"), output_tokens=t.get("output"),
                                   cached_tokens=t.get("cached", 0)))
        calls = [c for c in m.get("toolCalls") if isinstance(c, dict)] if isinstance(m.get("toolCalls"), list) else []
        results = []
        if calls and role == "assistant":
            # The CLI stores each tool call and its result inside the message that made the call. The model reads the
            # result in its next request, so it is replayed as the input of the next step.
            body = ([dict(type="text", text=body)] if isinstance(body, str) and body.strip() else
                    body if isinstance(body, list) else [])
            for c in calls:
                args = c.get("args")
                body.append(dict(type="tool_use", name=str(c.get("name")),
                                 input=args if isinstance(args, dict) else {"arguments": _compact(args)}))
                results.append(dict(type="tool_result", content=_gemini_result(c.get("result"))))
        stamp = _stamp(m.get("timestamp", m.get("created_at")))
        yield dict(m, role=role, content=body, id=m.get("id") or m.get("uuid"), timestamp=stamp)
        if results:
            yield dict(role="user", content=results, id=f"{m.get('id') or m.get('uuid')}:results", timestamp=stamp)


XU = "xu|"
CALL_MARK = "[tool call] "


XT = "xt|turns"
XS = "xs|seen"


def _excluded_usage(counts, call, sid=None):
    """Token counts (never text) of a request that is left out because it looks like it holds a credential. Its cost was still
    real, so the pricing summary reports it apart from the analyzed requests. A request seen twice (the same session in two files,
    a resumed session) is counted once. A model id or tool name that itself looks like a credential is withheld."""
    seen = counts.setdefault(XS, set())
    if (sid, call.call_id) in seen:
        return
    seen.add((sid, call.call_id))
    if call.tokens_estimated or not isinstance(call.model, str):
        counts[f"{XU}(estimated token counts)|requests"] += 1  # an estimate from text length is not a billing fact: counted, not priced
        return
    # Structure only, for the agent-traffic profile: whether it was a tool call, the tool's name, and the token counts.
    line = next((x for x in call.output.splitlines() if x.startswith(CALL_MARK)), None)   # a sentence may come before the call
    if line is not None:
        head = line[len(CALL_MARK):].split(None, 1)
        tool = head[0] if head and re.fullmatch(r"[A-Za-z0-9_.:-]{1,40}", head[0]) and not SCAN.find(head[0]) else "other"
    else:
        tool = None
    counts.setdefault(XT, []).append(dict(sid=sid, ts=call.timestamp, tool=tool, agentic=call.workflow == "agent-tool",
                                          inp=call.input_tokens, cached=call.cached_tokens, out=call.output_tokens))
    model = "(withheld: credential-like)" if SCAN.find(call.model) else call.model
    base = f"{XU}{model}|"
    fresh = max(0, call.input_tokens - call.cached_tokens - call.cache_write_tokens)
    for field, value in (("requests", 1), ("input", fresh), ("cached", call.cached_tokens), ("write", call.cache_write_tokens),
                         ("write_1h", call.cache_write_1h_tokens), ("output", call.output_tokens)):
        counts[base + field] += value


def _turns(sid, nodes, links, session, system, model, counts):
    if not nodes or not any(n.role == "assistant" for n in nodes):
        counts["incomplete_sessions"] += 1
        return
    if len(links or {}) > MAX_LINKS:
        counts["oversized_sessions"] += 1
        return
    if len(nodes) > MAX_TURNS:
        # Real multi-hour sessions are longer than any fixed bound. The first MAX_TURNS messages have exact context, so
        # they are analyzed and the rest is counted, instead of dropping the whole session.
        counts["truncated_sessions"] += 1
        nodes = nodes[:MAX_TURNS]
    # Retain message counts separately, as some turns have only text.
    usage = {}
    for i, t in enumerate(sessions._group(nodes), 1):
        key = f"{sid}:{t.msg_id if t.msg_id is not None else i}"
        for node in t.nodes:
            if node.message.get("usage"):
                usage[key] = node.message["usage"]
    for result in sessions.session_calls("input", sid, nodes, links, session, "seconds",
                                         system, model or "unknown", Counter(), SCAN):
        if result[0] == "skip":
            counts["unsupported"] += 1
            continue
        _, _, call, kinds = result
        if kinds:
            counts["credentials"] += 1
            try:
                _excluded_usage(counts, _usage(call, usage.get(call.call_id, {})), sid)
            except ValueError:
                pass  # malformed usage on a left-out turn: it is still left out, and the rest of the session is read
            continue
        yield sid, _usage(call, usage.get(call.call_id, {}))


OWNER_KINDS = (
    ("account", ("account_id", "accountId", "account_uuid", "accountUuid", "billing_account_id", "billing_account")),
    ("organization", ("organization_id", "organizationId", "organization_uuid", "organizationUuid", "org_id", "orgId",
                      "organization", "workspace_id", "tenant_id")),
    ("user", ("user_id", "userId", "user", "end_user_id", "enduser_id")),
)
MAX_OWNERS = 10_000


def _owners(row):
    """[(kind, digest)] for the account, organization and user identifiers a record carries. Only digests are kept, and
    only to count calls per identifier; nothing that names an account is stored or shown."""
    if not isinstance(row, dict):
        return []
    scopes = [row]
    for key in ("metadata", "request", "trace", "attributes"):
        if isinstance(row.get(key), dict):
            scopes.append(row[key])
    found = []
    for kind, names in OWNER_KINDS:
        value = None
        for scope in scopes:
            for name in names:
                v = scope.get(name)
                if isinstance(v, dict):
                    v = next((v[k] for k in ("uuid", "id") if k in v), None)
                if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
                    value = v
                    break
            if value is not None:
                break
        if value is None and kind in ("account", "organization") and isinstance(row.get(kind), dict):
            value = next((row[kind][k] for k in ("uuid", "id") if isinstance(row[kind].get(k), (str, int))), None)
        if value is not None:
            found.append((kind, _digest(kind, str(value))))
    return found


def _attribution(attribution, unattributed):
    """Counts only: per identifier kind, how many distinct identifiers and how many calls each holds (largest first)."""
    out = {}
    for kind in ("account", "organization", "user"):
        per = sorted((n for (k, _), n in attribution.items() if k == kind), reverse=True)
        if per:
            out[kind] = dict(distinct=len(per), calls_per_identifier=per[:50], calls=sum(per))
    out["calls_without_identifier"] = unattributed
    return out


def _adapt(rows, prefix, counts, failures, info=None, accounts=None, owners=None):
    info = Counter() if info is None else info
    accounts = set() if accounts is None else accounts
    owners = {} if owners is None else owners
    events = []
    sources = {}
    if any(isinstance(r, dict) and r.get("type") == "gemini" and "content" in r for r in rows) and all(
            isinstance(r, dict) and not any(k in r for k in ("choices", "output", "mapping")) for r in rows):
        rows = [_gemini(rows, prefix)]
    rows = _opencode_lines(rows, prefix)
    event_adapter = "session-events"
    pi_session = None
    for i, row in enumerate(rows):
        fallback = f"{prefix}-{i}"
        try:
            if not isinstance(row, dict):
                raise ValueError()
            row, adapter = _envelope(row)
            if row.get("_onism_web"):
                event_adapter = "session-events-web"
            status = row.get("status_code")
            if (row.get("error") or row.get("status") in ("failed", "error")
                    or type(status) is int and 400 <= status < 600):
                identity = str(row.get("request_id") or row.get("id") or fallback)
                if identity in failures:
                    counts["duplicates"] += 1
                else:
                    failures.add(identity)
                    counts["failed_requests"] += 1
                continue
            if "input" in row and isinstance(row.get("output"), list):
                row, adapter = _responses(row), "responses"
            if "info" in row and "messages" in row and isinstance(row["info"], dict):
                row, adapter = _opencode(row), row.get("_adapter", "opencode")
            if "messages" not in row and "output" not in row and "choices" not in row:
                logged = _conversation_log(row)
                if logged is not None:
                    row, adapter = dict(logged, _adapter="conversation-log"), "conversation-log"
            if "mapping" in row and isinstance(row["mapping"], dict):
                sid = str(row.get("conversation_id") or row.get("id") or fallback)
                sources[sid] = "chatgpt"
                events.extend(dict(e, sessionId=sid) for e in _chat_export(row, info))
            elif (row.get("type") == "session" and isinstance(row.get("id"), str) and "cwd" in row
                  and "version" in row):
                pi_session = row["id"]
                info["new_format_records"] += 1
            elif (row.get("type") == "message" and isinstance(row.get("message"), dict)
                  and row["message"].get("role") in PI_ROLES):
                message = row["message"]
                if message["role"] == "assistant" and message.get("stopReason") in ("error", "aborted"):
                    identity = str(row.get("id") or fallback)
                    if identity not in failures:
                        failures.add(identity)
                        counts["failed_requests"] += 1
                    continue
                event_adapter = "pi"
                events.append(_pi(row, pi_session or prefix))
            elif row.get("type") in ("response_item", "turn_context", "session_meta", "event_msg"):
                event_adapter = "codex"
                events.append(row)
            elif "output" in row or "choices" in row:
                adapter = adapter or row.get("_adapter") or ("langfuse" if "usageDetails" in row else "native")
                call = _native(row, fallback)
                yield str(row.get("session_id") or row.get("sessionId") or call.call_id), call, "calls", adapter, row
            elif (isinstance(row.get("chat_messages"), list)
                  and any(isinstance(m, dict) and m.get("parent_message_uuid") for m in row["chat_messages"])):
                sid = str(row.get("uuid") or fallback)
                sources[sid] = "conversation-export"
                if isinstance(row.get("account"), dict) and row["account"].get("uuid"):
                    accounts.add(_digest(row["account"]["uuid"]))
                    owners[sid] = [("account", _digest("account", str(row["account"]["uuid"])))]
                events.extend(dict(e, sessionId=sid) for e in _assistant_export_branches(row, info))
            elif any(key in row for key in ("messages", "chat_messages", "history")):
                if not adapter:
                    adapter = row.get("_adapter") or ("conversation-export" if "chat_messages" in row else
                               ("continue-session" if "workspaceDirectory" in row else "history") if "history" in row else
                               "gemini" if any(m.get("type") == "gemini" for m in row["messages"]) else "messages")
                if row.get("messages") == [] and row.get("_adapter") in ("aider", "copilot-chat", "lmstudio"):
                    # Aider writes a header at every launch, and editors keep a file for a chat that was opened and
                    # never used: a session without a message is normal, not damage.
                    counts["incomplete_sessions"] += 1
                    continue
                obj = dict(id=row.get("id") or row.get("sessionId") or row.get("uuid") or fallback,
                           model=row.get("model"), messages=list(_messages(row)))
                sid, nodes, links, system, model = sessions._object("input", obj, fallback, SESSION)
                if _owners(row):
                    owners[sid] = _owners(row)
                for key, call in _turns(sid, nodes, links, SESSION, system, model, counts):
                    yield key, call, "conversations", adapter, {}
            else:
                events.append(row)
        except BAD_ROW:
            counts["malformed"] += 1
    if events:
        stream = list(_events(events, info))
        for e in stream:
            if "timestamp" in e:
                e["timestamp"] = _stamp(e["timestamp"])
        if not stream:
            counts["unsupported"] += 1
        groups = defaultdict(list)
        for e in stream:
            groups[str(e.get("sessionId") or e.get("session_id") or prefix)].append(e)
        for sid, group in groups.items():
            session = SESSION
            if any("parentUuid" in e for e in group):
                session = replace(session, id_path=("uuid",), parent_path=("parentUuid",))
            try:
                records = (("input", e, None, None) for e in group)
                nodes, links, _ = sessions._events(records, "input", sid, session)[sid]
                for key, call in _turns(sid, nodes, links, session, [], None, counts):
                    yield key, call, "events", sources.get(sid, event_adapter), {}
            except BAD_ROW:
                counts["malformed"] += 1


def _opencode_aux(path):
    """Session, part and bookkeeping files of the OpenCode JSON tree. Messages bring their parts in themselves."""
    parts = path.parts
    if "storage" not in parts[:-2]:
        return False
    return parts[parts.index("storage") + 1] in ("part", "session", "session_diff", "project", "todo", "snapshot",
                                                 "share", "migration")


def _app(path, adapter):
    """Application label for coverage. Path hints first, since several apps share one parser."""
    parts = [p.lower() for p in path.parts[-10:]]
    hints = ((".codex", "codex"), (".pi", "pi"), (".cursor", "cursor"), (AGENT_HOME, "code"), (".gemini", "gemini"),
             (".continue", "continue"), (".copilot", "copilot"), ("opencode", "opencode"), (".lmstudio", "lmstudio"),
             ("lm-studio", "lmstudio"), (CLINE_DIR, "cline"), ("rooveterinaryinc.roo-cline", "roo"),
             ("chatsessions", "copilot-chat"), (".aider.chat.history.md", "aider"), (".ollama", "ollama"))
    for key, label in hints:
        if key in parts:
            if key == AGENT_HOME and parts[parts.index(key) + 1:][:1] != ["projects"]:
                continue  # a worktree folder of the same name holds other things
            return label
    if path.name == "api_conversation_history.json":
        return "roo" if "rooveterinaryinc.roo-cline" in path.parts or "-" in path.parent.name else "cline"
    return advisor_coverage.ADAPTERS.get(adapter, (adapter or "supplied-files",))[0]


def _provider_id(sid, call, fmt):
    ident = call.call_id if fmt == "calls" else call.call_id.rpartition(":")[2]
    return ident if PROVIDER_ID.fullmatch(ident or "") else None


def _fingerprint(call):
    prompt = call.messages[-1][1] if call.messages else call.prompt
    return _digest(" ".join(str(prompt).split())[:400], " ".join(call.output.split())[:400])


def read(paths, roots=None):
    """Report only aggregate counts. The caller must pop the private session alignment."""
    counts, formats = Counter(), Counter()
    id_variants = {}
    info = Counter()   # run notes kept out of the legacy statistics unless they apply
    found, analyzed, meta_apps = Counter(), Counter(), Counter()
    seen, visited, calls, ids, pids, prints, accounts = {}, set(), [], [], {}, defaultdict(set), set()
    budget = [MAX_TOTAL]
    retained, held = [MAX_RETAINED], set()
    owners, attribution, unattributed = {}, Counter(), [0]
    adapters, failures = Counter(), set()
    metadata = []
    web_pool = []
    web_seen = set()  # event uuids of saved cloud-session pages, shared by every file so pages can be merged
    provenance = Counter()  # requests analyzed per origin: "file", or the name of an authorized source folder
    latencies, retries = {}, {}
    opencode = defaultdict(list)
    ledger_seen = set()
    web_extra = {}   # turn records and final output ids of cloud pages, for a ledger (popped by the caller)
    masked = [0]   # analyzed requests whose text, or the conversation before it, had credential-like text masked

    def spend(n):
        """True when the shared byte budget cannot cover n more bytes."""
        budget[0] -= n
        return budget[0] < 0

    def ingest_rows(path, rows, prefix):
        for sid, call, fmt, adapter, meta in _adapt(rows, prefix, counts, failures, info, accounts, owners):
            if (not isinstance(call.model, str) or
                    call.timestamp is not None and
                    (not math.isfinite(call.timestamp) or abs(call.timestamp) > 10**11)):
                counts["malformed"] += 1
                continue
            if call.model == "<synthetic>":
                counts["synthetic_responses"] += 1
                continue
            if SCAN.find("\n".join([call.model, call.truth or "", call.workflow])):
                counts["credentials"] += 1
                _excluded_usage(counts, call, sid)
                continue
            # session_calls already masked the turns once; a call log and every system message are masked here.
            whole = fmt == "calls"
            texts = [call.output, *(t for _, t in call.messages)] if whole else [t for role, t in call.messages if role == "system"]
            if SCAN.find("\n".join([*texts, call.system])):
                if not SCAN.masking:
                    counts["credentials"] += 1
                    _excluded_usage(counts, call, sid)
                    continue
                fix = lambda t: SCAN.mask(t)[0]
                call = replace(call, system=fix(call.system), masked=True,
                               messages=tuple((r, fix(t) if whole or r == "system" else t) for r, t in call.messages),
                               **(dict(prompt=fix(call.prompt), output=fix(call.output)) if whole else {}))
                again = [call.output, *(t for _, t in call.messages)] if whole else [t for role, t in call.messages if role == "system"]
                if SCAN.find("\n".join([*again, call.system])):
                    counts["credentials"] += 1
                    _excluded_usage(counts, call, sid)
                    continue
            # Identity plus content protects unrelated calls reusing a short ID.
            key = (sid, call.call_id, call.model, call.messages, call.output)
            pid = _provider_id(sid, call, fmt)
            if key not in seen:
                if pid and pid in pids:
                    # The same provider response in another file, resumed session or log.
                    counts["duplicates"] += 1
                    info["replayed_across_sessions"] += 1
                    prints[_fingerprint(call)].add("api" if adapter in API_ADAPTERS else "app")
                    index = pids[pid]
                    if calls[index].tokens_estimated and not call.tokens_estimated:
                        calls[index] = call
                    continue
                # Calls of one session share the text of their earlier messages, so a session call is charged for its own
                # text and one reference per context message. Charging the whole history again for every call made a few
                # long real sessions use up the shared budget (quadratic in session length).
                size = (sum(len(t) for _, t in call.messages) if fmt == "calls"
                        else len(call.prompt) + 16 * len(call.messages)) + len(call.output)
                if fmt != "calls":
                    # Memory kept for the call: a pair and a reference per context message, and the text of any message
                    # string no earlier call already holds (unmerged messages are shared between the calls of a session).
                    retained[0] -= 80 * len(call.messages)
                    for _, text in call.messages:
                        if id(text) not in held:
                            held.add(id(text))
                            retained[0] -= len(text)
                if spend(size) or retained[0] < 0:
                    counts["limit_reached"] += 1
                    break
            latency = meta.get("latency_ms", meta.get("duration_ms"))
            if type(latency) in (float, int) and 0 <= latency <= 86_400_000:
                latencies.setdefault(key, latency)
            retry = meta.get("retry_count")
            if type(retry) is int and 0 <= retry <= 10000:
                retries.setdefault(key, retry)
            if key in seen:
                counts["duplicates"] += 1
                index = seen[key]
                if calls[index].tokens_estimated and not call.tokens_estimated:
                    calls[index] = call
                continue
            seen[key] = len(calls)
            identity = (sid, call.call_id)
            variants = id_variants.setdefault(identity, set())
            variants.add(hash(key))
            if len(variants) == 2:
                info["same_id_different_content"] += 1
            chars = sum(len(t) for _, t in call.messages) + len(call.output)
            # Fewer tokens than 1/40 of the characters is impossible. More tokens than text is normal
            # (unlogged system prompts and tools), so it is not flagged.
            if not call.tokens_estimated and chars > 200 and (call.input_tokens + call.output_tokens) * 40 < chars:
                info["token_count_mismatch"] += 1
            who = owners.get(sid) or _owners(meta)
            if who and len(attribution) < MAX_OWNERS:
                for item in who:
                    attribution[item] += 1
            else:
                unattributed[0] += 1
            if pid:
                pids[pid] = len(calls)
            calls.append(call)
            masked[0] += call.masked
            ids.append(sid)
            formats[fmt] += 1
            adapters[adapter] += 1
            analyzed[_app(path, adapter)] += 1
            provenance[next((name for root, name in (roots or {}).items() if root in path.parents), "file")] += 1
            info["sidechain_requests"] += "subagents" in path.parts
            if "subagents" in path.parts and not call.workflow.startswith(SUBAGENT):
                calls[-1] = replace(call, workflow=SUBAGENT + call.workflow)
            prints[_fingerprint(call)].add("api" if adapter in API_ADAPTERS else "app")

    def document_rows(path, document, prefix, streamed=None):
        """Rows and metadata records of one document, or None when it was fully handled. `streamed` holds the rows of a JSON
        Lines file read a line at a time, in place of `document`."""
        name = path.name.lower()
        if path.suffix.lower() == ".csv":
            table = advisor_metadata.usage_totals_from_csv(document, counts, MAX_ROWS)
            if table is None:
                table = advisor_metadata.from_csv(document, counts, MAX_ROWS)
            if table is None:
                counts["unrecognized_tables"] += 1
                return None
            metadata.extend(table)
            return []
        if name == ".aider.chat.history.md":
            info["new_format_records"] += 1
            return list(_aider_history(document, prefix, info))
        if name.endswith(".log"):
            records = _ollama_log(document, prefix, counts, failures, info)
            info["new_format_records"] += len(records)
            if not records:
                info["ignored_log_files"] += 1
            metadata.extend(records)
            return []
        rows = streamed if streamed is not None else _records(path, document, counts)
        if rows and advisor_webevents.is_web_events(rows):
            info["new_format_records"] += len(rows)
            web_pool.append((path, rows))  # joined after every file is read, so saved pages can be merged
            return []
        else:
            usage = [u for u in map(advisor_webevents.session_usage, rows[:50]) if u]
            if usage:
                info["new_format_records"] += len(usage)
                metadata.extend(usage)
                return []
        if (path.suffix.lower() in (".jsonl", ".ndjson") and rows
                and all(isinstance(r, dict) and type(r.get("kind")) is int and ("v" in r) for r in rows[:5])):
            rows = [_copilot(_replay(rows), path.stem)] if len(rows) <= MAX_ROWS else []
        if name == "api_conversation_history.json":
            rows = _cline(path, rows, info)
        rows, found_meta = _normalize(rows, prefix, path.stem, counts, info)
        metadata.extend(found_meta)
        return rows

    for root in paths:
        if counts["limit_reached"]:
            break
        for path in _files(Path(root)):
            if path.absolute() in visited:
                continue
            if len(visited) >= MAX_FILES or budget[0] <= 0 or retained[0] <= 0:
                counts["limit_reached"] += 1
                break
            visited.add(path.absolute())
            try:
                if SIDECARS.fullmatch(path.name) or _opencode_aux(path) or (
                        path.name in advisor_ledger.SIDECARS and (path.parent / advisor_ledger.KEY).exists()):
                    info["sidecar_files"] += 1
                    continue
                if path.name == advisor_ledger.ROWS and (path.parent / advisor_ledger.KEY).exists():
                    # A ledger is read line by line, as it may be larger than any single log file.
                    found["ledger"] += 1
                    counts["read_files"] += 1
                    rows = advisor_ledger.iter_rows(path, counts, MAX_LEDGER_ROWS)
                    got, got_ids = advisor_ledger.read_rows(rows, counts)
                    got = advisor_ledger.corrected(got, got_ids, path.parent)
                    for call, sid in zip(got, got_ids):
                        if call.call_id in ledger_seen:
                            counts["duplicates"] += 1
                            continue
                        ledger_seen.add(call.call_id)
                        calls.append(call)
                        ids.append(sid)
                        masked[0] += call.masked
                        formats["ledger"] += 1
                        adapters["ledger"] += 1
                        analyzed["ledger"] += 1
                        provenance["file"] += 1
                    counts["source_records"] += len(got)
                    continue
                if path.match("*/storage/message/*/msg_*.json"):
                    opencode[path.parent].append(path)
                    continue
                found[_app(path, "")] += 1
                if path.suffix.lower() == ".db":
                    counts["read_files"] += 1
                    info["new_format_records"] += 1
                    for row in _opencode_db(path, counts, info, spend):
                        ingest_rows(path, [row], _digest(path.name, row["info"]["id"]))
                    continue
                size = path.stat().st_size
                streams = size > STREAM_ABOVE and path.suffix.lower() in LINES
                if size > budget[0] and not (streams and budget[0] > 0):   # the total budget is spent
                    counts["limit_reached" if size <= MAX_FILE or streams else "oversized_files"] += 1
                    continue
                if streams:   # read up to what the budget holds, as reading stops between files at the limit
                    streamed = _streamed_lines(path, budget[0], counts)
                    if streamed is None:
                        counts["oversized_files"] += 1
                        continue
                    rows, used, prefix = streamed
                    budget[0] -= used
                    try:
                        rows = document_rows(path, b"", prefix, streamed=rows)
                        if rows:
                            found_meta, rows = advisor_metadata.split(rows, counts)
                            metadata.extend(found_meta)
                    except BAD_ROW:
                        counts["malformed"] += 1
                        continue
                    if rows is None:
                        continue
                    counts["read_files"] += 1
                    if not rows:
                        continue
                    if counts["source_records"] + len(rows) > 5 * MAX_ROWS:
                        counts["limit_reached"] += 1
                        continue
                    counts["source_records"] += len(rows)
                    ingest_rows(path, rows, prefix)
                    continue
                if size > MAX_FILE:
                    counts["oversized_files"] += 1
                    continue
                with path.open("rb") as f:
                    raw = f.read(MAX_FILE + 1)
                if len(raw) > MAX_FILE:
                    counts["oversized_files"] += 1
                    continue
                budget[0] -= len(raw)
                counted = False
                for document, extra in _documents(path, raw, budget[0], counts):
                    if counts["limit_reached"] or extra > budget[0]:
                        counts["limit_reached"] = 1
                        break
                    budget[0] -= extra
                    prefix = hashlib.sha256(document).hexdigest()
                    try:
                        rows = document_rows(path, document, prefix)
                        if rows is not None and not isinstance(rows, list):
                            rows = list(rows)
                        if rows is not None and not (path.suffix.lower() in (".csv", ".log") or path.name == ".aider.chat.history.md"):
                            found_meta, rows = advisor_metadata.split(rows, counts)
                            metadata.extend(found_meta)
                            if found_meta and not rows:
                                rows = []
                    except BAD_ROW:
                        counts["malformed"] += 1
                        continue
                    if rows is None:
                        continue
                    if not counted:
                        counts["read_files"] += 1
                        counted = True
                    if not rows:
                        continue
                    if counts["source_records"] + len(rows) > 5 * MAX_ROWS:
                        counts["limit_reached"] += 1
                        break
                    counts["source_records"] += len(rows)
                    ingest_rows(path, rows, prefix)
            except BAD_FILE:
                counts["malformed"] += 1
    if web_pool:
        try:
            estimated, finals, turns, side = set(), set(), [], set()
            merged = advisor_webevents.convert([r for _, rows in web_pool for r in rows], web_seen, info, estimated, finals, turns, side)
            counts["source_records"] += len(merged)
            first = len(calls)
            ingest_rows(web_pool[0][0], merged, hashlib.sha256(b"web-events").hexdigest())
            pooled = list(range(first, len(calls)))
            final_flags = [calls[i].call_id.rsplit(":", 1)[-1] in finals for i in pooled]
            for i in pooled:
                if calls[i].call_id.rsplit(":", 1)[-1] in side:
                    calls[i] = replace(calls[i], workflow=SUBAGENT + calls[i].workflow)
            for i in pooled:
                # An output count shared out from its turn's total is an estimate: it says so wherever estimates are counted.
                if calls[i].call_id.rsplit(":", 1)[-1] in estimated:
                    calls[i] = replace(calls[i], tokens_estimated=True)
            # Requests whose turn does not name them keep a streaming snapshot as their output; their turns' totals replace it.
            fixed = advisor_webevents.apportion(
                [dict(session=ids[i], ts=calls[i].timestamp, model=calls[i].model, output=calls[i].output_tokens, final=f)
                 for i, f in zip(pooled, final_flags)], turns)
            snapshots = {}
            for i, change in zip(pooled, fixed):
                if change:
                    snapshots[calls[i].call_id] = calls[i].output_tokens
                    calls[i] = replace(calls[i], output_tokens=change[0], tokens_estimated=True)
            info["web_output_from_turn_totals"] += sum(1 for c in fixed if c)
            # A ledger keeps the snapshot of a request that is not final, and corrects it when read, with every turn it holds.
            web_extra.update(_web_turns=turns, _web_snapshots=snapshots, _web_ids={calls[i].call_id for i in pooled},
                             _web_final={calls[i].call_id for i, f in zip(pooled, final_flags) if f})
        except BAD_FILE:
            counts["malformed"] += 1
    for folder, files in opencode.items():
        found["opencode"] += len(files)
        counts["read_files"] += 1
        info["new_format_records"] += 1
        try:
            row = _opencode_storage(sorted(files), counts, spend)
            counts["source_records"] += 1
            ingest_rows(files[0], [row], _digest("opencode", str(folder.name)))
        except BAD_FILE:
            counts["malformed"] += 1
    safe = []
    for record in metadata:
        if SCAN.find("\n".join(str(record[k]) for k in ("model", "workflow") if record[k])):
            counts["credentials"] += 1
        else:
            safe.append(record)
    metadata, dedup = advisor_metadata.dedupe(safe, (c.call_id for c in calls))
    for record in metadata:
        meta_apps[advisor_coverage.ADAPTERS.get(record["adapter"], (record["adapter"],))[0]] += 1
        info["new_metadata"] += record["adapter"] in ("ollama-log", "aider-analytics", "continue-dev-data")
    info["possible_api_log_overlap"] = sum(len(v) > 1 for v in prints.values())
    info["multiple_accounts_possible"] = len(accounts) > 1
    if attribution:
        info["attribution"] = _attribution(attribution, unattributed[0])
    left_out_turns = counts.pop(XT, [])
    counts.pop(XS, None)
    excluded_usage = {}
    for key in [k for k in counts if k.startswith(XU)]:
        model, field = key[len(XU):].rsplit("|", 1)
        excluded_usage.setdefault(model, dict(model=model))[field] = counts.pop(key)
    ignored = ("duplicates", "read_files", "source_records", "unrecognized_tables", "metadata_reports")
    excluded = sum(n for k, n in counts.items() if k not in ignored)
    stats = dict(counts, **({"_metadata": metadata, "metadata_dedup": dedup, "metadata_records": len(metadata)} if metadata else {}), files=len(visited), sessions=len(set(ids)), _sessions=ids, record_provenance=dict(provenance),
                 **({"excluded_usage": sorted(excluded_usage.values(), key=lambda m: -m["requests"]), "left_out_turns": left_out_turns[:MAX_ROWS]}
                    if excluded_usage else {}),
                 records=len(calls) + excluded + counts["duplicates"], excluded=excluded,
                 duplicates=counts["duplicates"], estimated=sum(c.tokens_estimated for c in calls),
                 **({"masked_requests": masked[0]} if masked[0] else {}),
                 formats=dict(formats), adapters=dict(adapters),
                 observations=dict(failures=len(failures), latency_samples=len(latencies),
                                   latency_ms_median=median(latencies.values()) if latencies else None,
                                   retry_samples=len(retries), retries=sum(retries.values()) if retries else None))
    apps = dict(found=dict(found), analyzed=dict(analyzed), metadata=dict(meta_apps))
    if advisor_coverage.needed(stats, dict(info), apps):
        stats["coverage"] = advisor_coverage.summarize(stats, info, apps)
    stats.update(web_extra)
    return calls, stats
