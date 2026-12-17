"""Read call logs and group them into workflows (stage 1).

The native shape is JSON Lines, one call per line, in the OpenAI chat shape (other shapes: see `onism.ingest`):

    {"id": "c1", "model": "m", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
     "output": "...", "usage": {"prompt_tokens": 120, "completion_tokens": 8},
     "timestamp": "2026-11-02T10:00:00Z", "workflow": "ticket-triage", "accepted": true}

`output` may also be given as the usual `choices[0].message.content`. `workflow`, `accepted`, `timestamp` and `id` are
optional. A line that cannot be read stops the run with its line number: onism never skips a call quietly.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field

from .errors import LogFormatError


@dataclass(frozen=True)
class Call:
    call_id: str
    model: str
    system: str
    prompt: str
    messages: tuple
    output: str
    input_tokens: int
    output_tokens: int
    timestamp: float
    workflow: str
    accepted: object  # True, False, or None when the log does not say
    tokens_estimated: bool = False  # True when the token counts were estimated from text length, not logged
    cached_tokens: int = 0  # the part of input_tokens that a cache served; priced apart (reference.cached_in_per_mtok)
    cache_write_tokens: int = 0  # the part of input_tokens that was written to a cache; priced apart (reference.cache_write_per_mtok)
    cache_write_1h_tokens: int = 0  # the part of cache_write_tokens written with the one-hour lifetime (priced higher by some providers)
    truth: object = None  # the right answer as text, when the log (or a labels file) holds one that does not come from the logged output; None when it does not say
    masked: bool = False  # credential-like text in it, or in the conversation before it, was masked for an offline analysis; never replayed
    signals: object = field(default=None, compare=False)  # a ledger row's precomputed task signals (the text itself is not kept), else None


def parse_line(line, number):
    """One JSON line in the native (OpenAI chat) shape to a Call. Kept for callers that hold a single line."""
    from . import ingest

    where = f"line {number}"
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise LogFormatError(f"{where}: not valid JSON ({exc.msg})") from exc
    if not isinstance(record, dict):
        raise LogFormatError(f"{where}: expected a JSON object")
    try:
        return ingest.build_call(record, where, ingest.NATIVE, f"line{number}")
    except ingest.Unsupported as exc:
        raise LogFormatError(f"{where}: {exc}") from exc


def read_calls(paths, settings=None):
    """The calls of one or more logs, as a list. `onism.ingest.read_log` also reports what was left out."""
    from . import ingest

    return ingest.read_log(paths, settings).calls


_DIGITS = re.compile(r"\d+")


def workflow_key(call):
    """The workflow a call belongs to.

    1. the log's own `workflow` field when present;
    2. otherwise a short hash of the normalised system prompt;
    3. otherwise a short hash of the first 120 characters of the user message with digits masked.
    Grouping by template is a heuristic. Name the workflows in the log when you can.
    """
    if call.workflow:
        return call.workflow
    if call.system.strip():
        text = " ".join(call.system.lower().split())
        return "system-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    skeleton = _DIGITS.sub("#", " ".join(call.prompt.lower().split()))[:120]
    return "prompt-" + hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:8]


def group_by_workflow(calls):
    groups = {}
    for call in calls:
        groups.setdefault(workflow_key(call), []).append(call)
    return groups
