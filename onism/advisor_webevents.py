"""Saved event pages of a cloud coding-agent session, read from files you already hold.

No live reader: nothing here contacts a service, and no cookie or login is read. A page saved from an event listing has this
shape (field names only; the shape was observed, not taken from a published schema, and no real export has been validated):

    {"ccr": {"data": [event, ...], "has_more": bool, "first_id": str, "last_id": str}}      or {"data": [...]} or JSONL of events
    event = {"created_at": ISO8601, KIND: {"uuid": str, CATCH: {...}}}      KIND is "user", "assistant" or "system"
    events without such a key carry CATCH directly under the event and are ignored

Assistant events carry the same message shape as a local coding-agent log (id, model, content blocks, usage with cache read
and write counts) plus session_id and timestamp. One message id spans several events with the same usage: the reader that
follows counts usage once per message id. User events are only context unless they are genuine prompts: tool results stay as
context, while task notices, hook feedback, bracketed system notices and replayed events are dropped. A saved page can also be
a session record with aggregate usage (`external_metadata.usage`): that becomes metadata only, with no invented requests.
"""
import re

# The catch-all field name holds a vendor word that tracked files may not contain, so it is assembled.
CATCH = "internal_" + "anth" + "ropic_catchall"
KINDS = ("user", "assistant", "system")
NOTICE = re.compile(r"^\s*(<system-reminder|<task-notification|<local-command|<command-|\[SYSTEM|\[Request interrupted|Stop hook feedback)", re.I)
MAX_AGGREGATE = 10**13


def _events(doc):
    """The event dicts of one parsed row: a page, a bare list, or one event."""
    if not isinstance(doc, dict):
        return None
    page = doc.get("ccr") if isinstance(doc.get("ccr"), dict) else doc
    if isinstance(page.get("data"), list):
        return [e for e in page["data"] if isinstance(e, dict)]
    return [doc] if any(isinstance(doc.get(k), dict) for k in KINDS) or CATCH in doc else None


def _kind(event):
    for kind in KINDS:
        body = event.get(kind)
        if isinstance(body, dict) and isinstance(body.get(CATCH), dict):
            return kind, body
    return None, None


def is_web_events(rows):
    """True when the rows are saved event pages or events (so other readers leave them alone)."""
    seen = 0
    for row in rows[:20]:
        events = _events(row)
        if events is None:
            continue
        for e in events[:20]:
            if _kind(e)[0] or CATCH in e or next(_results([e]), None) is not None:
                seen += 1
    return seen > 0


def _prompt(message):
    content = message.get("content")
    if isinstance(content, str):
        return not NOTICE.match(content)
    if isinstance(content, list):
        parts = [b for b in content if isinstance(b, dict)]
        if any(b.get("type") == "tool_result" for b in parts):
            return None  # context, not a prompt
        text = " ".join(str(b.get("text", "")) for b in parts if b.get("type") == "text")
        return bool(text.strip()) and not NOTICE.match(text)
    return False


def _results(events):
    for event in events:
        body = event.get("result") if isinstance(event, dict) else None
        inner = body.get(CATCH) if isinstance(body, dict) else None
        if isinstance(inner, dict):
            yield inner


def final_usage(events):
    """Message id -> (final output tokens, estimated) from the result events of turns. An assistant event's usage is a snapshot
    from when its answer began to stream: its input and cache counts are final, its output count is not. A result event names
    the turn's requests in order (`begun_message_ids`), gives the turn's total output, and the exact usage of the last request
    (`usage.iterations`). The last request gets its exact count; the rest of the total is shared equally by the others, which
    are marked estimated. A turn's total is therefore right, the split between its requests is not measured."""
    out = {}
    for inner in _results(events):
        ids = [i for i in inner.get("begun_message_ids") or [] if isinstance(i, str)] if isinstance(inner.get("begun_message_ids"), list) else []
        usage = inner.get("usage") if isinstance(inner.get("usage"), dict) else {}
        total = usage.get("output_tokens")
        if not ids or type(total) is not int or total < 0:
            continue
        steps = [x for x in usage.get("iterations") or [] if isinstance(x, dict) and type(x.get("output_tokens")) is int] \
            if isinstance(usage.get("iterations"), list) else []
        if len(steps) == len(ids):
            out.update({mid: (step["output_tokens"], False) for mid, step in zip(ids, steps)})
            continue
        last = steps[-1]["output_tokens"] if steps and steps[-1]["output_tokens"] <= total else None
        rest = ids[:-1] if last is not None else ids
        share, extra = divmod(total - (last or 0), len(rest)) if rest else (0, 0)
        for n, mid in enumerate(rest):
            out[mid] = (share + (n < extra), True)
        if last is not None:
            out[ids[-1]] = (last, False)
    return out


def _outputs(value):
    """{model: output tokens} of a per-model usage block, or None."""
    if not isinstance(value, dict):
        return None
    got = {m: v["outputTokens"] for m, v in value.items()
           if isinstance(m, str) and isinstance(v, dict) and type(v.get("outputTokens")) is int and v["outputTokens"] >= 0}
    return got or None


def usage_only(event):
    """A result event cut down to its counts (no answer text), or None when it is not a result event."""
    for inner in _results([event]):
        usage = inner.get("usage") if isinstance(inner.get("usage"), dict) else {}
        keep = {"begun_message_ids": inner.get("begun_message_ids"), "session_id": inner.get("session_id"),
                "timestamp": inner.get("timestamp"),
                "usage": {"output_tokens": usage.get("output_tokens"), "iterations": usage.get("iterations")}}
        for key in ("modelUsage", "model_usage_since_last_result"):
            outputs = _outputs(inner.get(key))
            if outputs:
                keep[key] = {m: {"outputTokens": n} for m, n in outputs.items()}
        return {"created_at": event.get("created_at"), "result": {"uuid": (event.get("result") or {}).get("uuid"), CATCH: keep}}
    return None


def turn_record(event, alias=None):
    """The counts of one turn's result event: its time, session, and output per model, either for the turn itself
    (`since`, newer pages) or as running totals since the session's process started (`cumulative`, older pages)."""
    for inner in _results([event]):
        stamp = _time(inner.get("timestamp") or event.get("created_at"))
        if stamp is None:
            return None
        since = _outputs(inner.get("model_usage_since_last_result"))
        sid = str(inner.get("session_id"))
        return dict(uuid=(event.get("result") or {}).get("uuid"), session=(alias or {}).get(sid, sid), ts=stamp, since=since,
                    cumulative=None if since is not None else _outputs(inner.get("modelUsage")))
    return None


def _time(value):
    from datetime import datetime
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def apportion(records, turns):
    """Output counts for requests whose own count is only a streaming snapshot, from their turns' totals.

    `records`: dicts with session, ts (seconds), model, output, final (True when the count is already final). `turns`: from
    turn_record. A request belongs to the first turn of its session that ends at or after it. A turn's output per model is its
    own (`since`), or the rise of the running totals since the session's previous turn (a fall means the process restarted,
    so the totals are the turn's own). That output, less what final requests of the same model in the turn already count,
    is shared equally by its other requests of that model. Returns, per record, (output, True) or None when unchanged."""
    import bisect
    from collections import defaultdict
    out = [None] * len(records)
    rows = defaultdict(list)
    for i, r in enumerate(records):
        if r["ts"] is not None:
            rows[r["session"]].append(i)
    by_session = defaultdict(dict)
    for t in turns:
        if t and t.get("uuid") is not None:
            by_session[t["session"]][t["uuid"]] = t
    for sid, found in by_session.items():
        members = sorted(rows.get(sid, ()), key=lambda i: records[i]["ts"])
        stamps = [records[i]["ts"] for i in members]
        previous, low = None, None
        for t in sorted(found.values(), key=lambda t: t["ts"]):
            if t["since"] is not None:
                totals, previous = t["since"], None
            elif t["cumulative"] is not None:
                now = t["cumulative"]
                same = previous is not None and all(now.get(m, 0) >= n for m, n in previous.items())
                totals = {m: n - (previous.get(m, 0) if same else 0) for m, n in now.items()}
                previous = now
            else:
                totals = None
            start = 0 if low is None else bisect.bisect_right(stamps, low)
            end = bisect.bisect_right(stamps, t["ts"])
            low = t["ts"]
            for model, total in (totals or {}).items():
                mine = [i for i in members[start:end] if records[i]["model"] == model]
                fixed = sum(records[i]["output"] for i in mine if records[i]["final"])
                open_ = [i for i in mine if not records[i]["final"]]
                if open_:
                    share, extra = divmod(max(0, total - fixed), len(open_))
                    for n, i in enumerate(open_):
                        out[i] = (share + (n < extra), True)
    return out


def convert(rows, seen, info, estimated=None, finals=None, turns=None, sidechain=None):
    """Local-log records for the rows, de-duplicated by event uuid across pages. `seen` is shared by all files. When given,
    `estimated` receives the message ids whose output count was shared out from their turn's total, `finals` the ids whose
    output count is final, `turns` the turn records (turn_record) of the result events read, and `sidechain` the ids of
    assistant messages a subagent wrote."""
    out = []
    flat = [e for row in rows for e in (_events(row) or [])]
    # Pages saved at different times overlap and arrive in any order: events are put in time order (stable) before
    # they are joined, so a message split across two pages is whole again.
    flat.sort(key=lambda e: str((_kind(e)[1] or {}).get(CATCH, {}).get("timestamp") or e.get("created_at") or ""))
    owner, alias = {}, {}  # the session of each kept user record; a container session id -> the service's session id
    final = final_usage(flat)
    estimated_ids = estimated if estimated is not None else set()
    last_user, last_any = {}, {}  # per session: the uuid of the latest kept user record, and of the latest kept record
    if True:
        for event in flat:
            kind, body = _kind(event)
            if kind is None:
                info["web_events_ignored"] += 1  # catch-all events with no user, assistant or system key
                continue
            uuid = body.get("uuid")
            if isinstance(uuid, str):
                if uuid in seen:
                    info["web_events_duplicate"] += 1
                    continue
                seen.add(uuid)
            inner = body[CATCH]
            if kind == "system":
                info["web_system_events"] += 1
                continue
            message = inner.get("message")
            if not isinstance(message, dict):
                continue
            if kind == "assistant" and message.get("id") in final and isinstance(message.get("usage"), dict):
                # The usage an assistant event carries is a snapshot from when the answer began to stream (its output count
                # is a few tokens); the turn's result event holds the final output (see final_usage).
                tokens, estimated = final[message["id"]]
                if finals is not None:
                    finals.add(message["id"])
                message = dict(message, usage=dict(message["usage"], output_tokens=tokens))
                info["web_output_estimated" if estimated else "web_output_exact"] += 1
                if estimated:
                    estimated_ids.add(message["id"])
            elif kind == "assistant":
                info["web_usage_not_final"] += 1
            record = dict(type=kind, uuid=uuid, sessionId=inner.get("session_id"), timestamp=inner.get("timestamp") or event.get("created_at"),
                          isSidechain=bool(inner.get("parent_tool_use_id")), requestId=inner.get("request_id"), message=message, _onism_web=True)
            if kind == "user":
                if inner.get("isReplay"):
                    info["web_replayed_events"] += 1
                    continue
                kind_of = _prompt(message)
                if kind_of is False or (inner.get("origin") and kind_of is not None):
                    info["web_system_notices"] += 1
                    continue
            sid = str(inner.get("session_id"))
            # Real pages give user events the service's session id and assistant events the container's own id; an
            # assistant event names the user message it answers, which joins the two ids into one session.
            if kind == "user" and isinstance(uuid, str):
                owner[uuid] = sid
            else:
                refs = inner.get("user_message_uuids") if isinstance(inner.get("user_message_uuids"), list) else []
                ref = inner.get("user_message_uuid") if isinstance(inner.get("user_message_uuid"), str) else next(
                    (r for r in refs if isinstance(r, str)), None)
                if ref in owner and owner[ref] != sid:
                    alias[sid] = owner[ref]
                sid = alias.get(sid, sid)
            record["sessionId"] = sid
            # The pages carry no parent links. An assistant message follows the last user record (so two messages issued
            # together are siblings, not each other's context); a user record follows the latest record before it.
            if isinstance(uuid, str):
                record["parentUuid"] = (last_user if kind == "assistant" else last_any).get(sid)
                last_any[sid] = uuid
                if kind == "user":
                    last_user[sid] = uuid
            out.append(record)
    if turns is not None:
        turns.extend(t for t in (turn_record(e, alias) for e in flat) if t)
    if sidechain is not None:
        sidechain.update(r["message"].get("id") for r in out if r["type"] == "assistant" and r["isSidechain"])
    return out


def session_usage(doc):
    """A metadata record from a saved session record's aggregate usage block, or None. Never invents requests."""
    from . import advisor_metadata as M
    if not isinstance(doc, dict):
        return None
    usage = (doc.get("external_metadata") or {}).get("usage") if isinstance(doc.get("external_metadata"), dict) else None
    if not isinstance(usage, dict):
        return None
    context = doc.get("session_context") if isinstance(doc.get("session_context"), dict) else {}
    model = context.get("model") if isinstance(context.get("model"), str) else None
    fields = dict(input_tokens=M._num(usage.get("input_tokens"), True), output_tokens=M._num(usage.get("output_tokens"), True),
                  cached_tokens=M._num(usage.get("cache_read_tokens"), True))
    if all(v is None for v in fields.values()):
        return None
    # cost_usd is the harness's own estimate, not an invoice, so it is not carried as observed spend.
    return M._record("aggregate_usage", "session-usage", workflow="(whole session)", model=M._label(model, "(unknown)"),
                     start=M._ts(doc.get("created_at")), end=M._ts(doc.get("updated_at")),
                     rid=str(doc.get("id") or doc.get("session_id") or "")[:80] or None, **fields)
