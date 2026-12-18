"""Per-format converters for the logs advisor_sources.py reads: each turns one app's or one tracing tool's records into
the shared shapes (messages, turns, usage) the reader then counts. They read only the record they are given: no files,
no limits, no settings. Discovery, file reading, size limits, masking and counting stay in advisor_sources.py.

To support a new log format, add its converter here and its dispatch in advisor_sources._adapt or advisor_sources.read,
with a test that reads an invented record of that format."""
import hashlib
import html
import json
import math
import re
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone

from . import assess, ingest, sessions


def _epoch(value):
    """Seconds since the epoch from seconds, milliseconds, nanoseconds or an ISO string. None when unknown."""
    try:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value.strip()):
            value = float(value)
        if isinstance(value, (int, float)):
            n = float(value)
            n = n / 1e9 if n > 1e17 else n / 1e3 if n > 1e11 else n
        else:
            when = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
            n = (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
        return n if math.isfinite(n) and 0 < n < 4e9 else None
    except (ValueError, OverflowError, OSError):
        return None


def _digest(*parts):
    return hashlib.sha256("\x00".join(map(str, parts)).encode("utf-8", "replace")).hexdigest()[:20]


def _html_text(value):
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", str(value)[:300_000])
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</div>|</h[1-6]>", "\n", text)
    return html.unescape(re.sub(r"<[^>]{0,2000}>", "", text)).strip()


def _chat_export(row, info):
    """ChatGPT mapping tree. Every branch is kept: an edited or regenerated answer was a real request."""
    mapping = row["mapping"]
    default = row.get("default_model_slug") if isinstance(row.get("default_model_slug"), str) else None
    for node in mapping.values():
        kids = node.get("children") or []
        if len(kids) > 1:
            info["branch_points"] += 1
            info["alternate_branches"] += len(kids) - 1
    for uid, node in mapping.items():
        msg = node.get("message") or {}
        meta = msg.get("metadata") or {}
        body = msg.get("content") or {}
        kind = body.get("content_type")
        base = dict(uuid=uid, parentUuid=node.get("parent"), timestamp=msg.get("create_time"))
        if meta.get("is_visually_hidden_from_conversation") or kind in (
                "thoughts", "reasoning_recap", "user_editable_context", "model_editable_context"):
            info["hidden_messages"] += 1
            yield base  # keep the link so that children still find their parent
            continue
        if kind in ("code", "execution_output", "computer_output") and isinstance(body.get("text"), str):
            text = body["text"]
        else:
            text = "\n".join(s for s in body.get("parts", []) if isinstance(s, str))
        yield dict(base, message=dict(id=msg.get("id") or uid, role=(msg.get("author") or {}).get("role"),
                                      content=text, model=meta.get("model_slug") or default))


def _assistant_export_branches(row, info):
    """Chat-assistant export messages that carry parent links. Edited or retried replies are kept as sibling branches."""
    root = "00000000-0000-4000-8000-000000000000"
    messages = row["chat_messages"]
    children = Counter(m.get("parent_message_uuid") for m in messages if isinstance(m, dict))
    info["branch_points"] += sum(1 for k, n in children.items() if n > 1 and k and k != root)
    info["alternate_branches"] += sum(n - 1 for k, n in children.items() if n > 1 and k and k != root)
    model = row.get("model") if isinstance(row.get("model"), str) else None
    for m in messages:
        parent = m.get("parent_message_uuid")
        role = {"human": "user", "assistant": "assistant"}.get(m.get("sender"))
        blocks = m.get("content")
        if isinstance(blocks, list):
            text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                             and isinstance(b.get("text"), str))
            info["non_text_blocks"] += sum(1 for b in blocks if not isinstance(b, dict) or b.get("type") != "text")
        else:
            text = ""
        text = text or (m.get("text") if isinstance(m.get("text"), str) else "")
        yield dict(uuid=m["uuid"], parentUuid=None if parent in (None, root) else parent, timestamp=m.get("created_at"),
                   message=dict(id=m["uuid"], role=role, content=text, model=model))


def _takeout(rows, prefix, info):
    """Gemini Apps activity from a Takeout export. One entry is one prompt, often without its answer."""
    groups = {}
    for i, r in enumerate(rows):
        title = r.get("title")
        details = {d.get("name"): d.get("value") for d in r.get("details", []) if isinstance(d, dict)} \
            if isinstance(r.get("details"), list) else {}
        match = re.match(r"(?:Prompted|Asked)\b[:\s]*(.*)", title, re.S) if isinstance(title, str) else None
        prompt = (match.group(1).strip() if match else None) or details.get("Request")
        if not isinstance(prompt, str) or not prompt.strip():
            info["takeout_non_prompt_entries"] += 1
            continue
        reply = " ".join(h["html"] for h in r.get("safeHtmlItem", []) if isinstance(h, dict) and isinstance(h.get("html"), str)) \
            if isinstance(r.get("safeHtmlItem"), list) else ""
        reply = _html_text(reply) if reply else (details.get("Response") if isinstance(details.get("Response"), str) else "")
        if not reply and isinstance(r.get("subtitles"), list):
            reply = "\n".join(s["name"] for s in r["subtitles"] if isinstance(s, dict) and isinstance(s.get("name"), str))
        found = re.search(r"/app/(?:c/)?([0-9A-Za-z_-]{6,64})", str(r.get("titleUrl") or ""))
        key = found.group(1) if found else f"entry-{i}"
        stamp = _epoch(r.get("time"))
        groups.setdefault(key, []).append((stamp or 0, i, prompt.strip(), reply.strip(), stamp))
    for key, items in groups.items():
        messages = []
        for _, i, prompt, reply, stamp in sorted(items):
            messages.append(dict(role="user", content=prompt, id=f"{key}-{i}-u", timestamp=stamp))
            if reply:
                messages.append(dict(role="assistant", content=reply, id=f"{key}-{i}-a", timestamp=stamp))
            else:
                info["takeout_without_response"] += 1
        yield dict(id=f"takeout-{prefix[:12]}-{key}", model="unknown", messages=messages, _adapter="takeout-gemini")


def _lmstudio(row, name, info):
    """LM Studio conversation. The selected version of each message is read; other versions are alternatives."""
    messages = []
    model = (row.get("lastUsedModel") or {}).get("indexedModelIdentifier") if isinstance(row.get("lastUsedModel"), dict) else None
    stamp = _epoch(row.get("createdAt"))
    for n, item in enumerate(row["messages"]):
        versions = item["versions"]
        pick = item.get("currentlySelected", 0)
        version = versions[pick if isinstance(pick, int) and 0 <= pick < len(versions) else 0]
        info["alternate_branches"] += max(0, len(versions) - 1)
        role = version["role"]
        if role == "user" or version.get("type") == "singleStep":
            text = "\n".join(p["text"] for p in version.get("content", []) if isinstance(p, dict) and p.get("type") == "text"
                             and isinstance(p.get("text"), str))
            messages.append(dict(role=role, content=text, id=f"m{n}", timestamp=stamp))
            continue
        text, tin, tout, seen = [], 0, 0, False
        for step in version.get("steps", []):
            if not isinstance(step, dict) or step.get("type") != "contentBlock":
                continue
            text += [p["text"] for p in step.get("content", []) if isinstance(p, dict) and p.get("type") == "text"
                     and not p.get("isStructural") and isinstance(p.get("text"), str)]
            gen = step.get("genInfo") or {}
            stats = gen.get("stats") or {}
            model = gen.get("indexedModelIdentifier") or model
            if type(stats.get("promptTokensCount")) is int and type(stats.get("predictedTokensCount")) is int:
                tin, tout, seen = tin + stats["promptTokensCount"], tout + stats["predictedTokensCount"], True
        sender = (version.get("senderInfo") or {}).get("senderName")
        message = dict(role="assistant", content="\n".join(text), id=f"m{n}", timestamp=stamp,
                       model=model or (sender if isinstance(sender, str) else None))
        if seen and tin > 0:
            message["usage"] = dict(prompt_tokens=tin, completion_tokens=tout)
        messages.append(message)
    return dict(id=name, model=model, messages=messages, _adapter="lmstudio")


def _copilot_text(parts):
    out = []
    for part in parts if isinstance(parts, list) else []:
        if not isinstance(part, dict):
            continue
        value = part.get("value") if "kind" not in part else (part.get("content") or {}).get("value") \
            if part.get("kind") == "markdownContent" else None
        if isinstance(value, str):
            out.append(value)
    return "".join(out)


def _copilot_model(req):
    """The model id of a request. Exported sessions without one name it in `result.details` ("Model name • 1x")."""
    if isinstance(req.get("modelId"), str):
        return req["modelId"]
    details = (req.get("result") or {}).get("details") if isinstance(req.get("result"), dict) else None
    if isinstance(details, str) and details.strip():
        name = details.split("\u2022")[0].strip()
        return name[:80] or None
    return None


def _copilot(row, name):
    messages = []
    for n, req in enumerate(row["requests"]):
        if not isinstance(req, dict):
            continue
        message = req.get("message")
        text = message if isinstance(message, str) else (message or {}).get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        stamp = _epoch(req.get("timestamp"))
        messages.append(dict(role="user", content=text, id=f"r{n}-u", timestamp=stamp))
        response = req.get("response")
        # The oldest sessions keep the reply as one string, newer ones as a list of typed parts.
        reply = "" if req.get("isCanceled") else response if isinstance(response, str) else _copilot_text(response)
        if reply.strip():
            m = dict(role="assistant", content=reply, id=f"r{n}", timestamp=stamp, model=_copilot_model(req))
            tin, tout = req.get("promptTokens"), req.get("outputTokens", req.get("completionTokens"))
            if type(tin) is int and type(tout) is int and tin > 0:
                m["usage"] = dict(prompt_tokens=tin, completion_tokens=tout)
            messages.append(m)
    return dict(id=str(row.get("sessionId") or name), messages=messages, _adapter="copilot-chat")


def _replay(rows):
    """Rebuild a chat session from the append log VS Code writes: kind 0 snapshot, 1 set, 2 splice, 3 delete."""
    state = None
    for r in rows:
        kind, key, value = r.get("kind"), r.get("k"), r.get("v")
        if kind == 0:
            state = value
            continue
        if state is None or not isinstance(key, list) or not key or len(key) > 12:
            raise ValueError()
        target = state
        for part in key[:-1]:
            target = target[part]
        last = key[-1]
        if kind == 1:
            target[last] = value
        elif kind == 2:
            current = target[last] if (isinstance(target, dict) and last in target) or (
                isinstance(target, list) and isinstance(last, int) and last < len(target)) else []
            index = r.get("i")
            current = current[:index] if isinstance(index, int) else current
            target[last] = list(current) + list(value or [])
        elif kind == 3:
            del target[last]
    if not isinstance(state, dict):
        raise ValueError()
    return state


def _mlflow(trace, name, info):
    """Chat-model spans from an MLflow trace export. Each span is one request with its recorded token usage."""
    def jsonish(value):
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    tid = str((trace.get("info") or {}).get("trace_id") or (trace.get("info") or {}).get("request_id") or name)
    for span in (trace.get("data") or {}).get("spans", []):
        if not isinstance(span, dict):
            continue
        attrs = _otel_attrs(span)
        if jsonish(attrs.get("mlflow.spanType")) not in ("CHAT_MODEL", "LLM"):
            continue
        inputs, outputs = jsonish(attrs.get("mlflow.spanInputs")), jsonish(attrs.get("mlflow.spanOutputs"))
        usage = jsonish(attrs.get("mlflow.chat.tokenUsage")) or {}
        model = jsonish(attrs.get("mlflow.llm.model"))
        if not isinstance(model, str):
            model = (inputs or {}).get("model") if isinstance(inputs, dict) else None
        if not isinstance(model, str) and isinstance(outputs, dict):
            model = outputs.get("model")
        if isinstance(outputs, dict) and outputs.get("choices"):
            text = ((outputs["choices"][0].get("message") or {}).get("content")) or outputs["choices"][0].get("text")
        else:
            text = outputs if isinstance(outputs, str) else None
        if text is None and isinstance(outputs, dict) and not outputs.get("choices"):
            # A chat model span of a library that logs the message itself (role and content), or any structured answer.
            if isinstance(outputs.get("content"), str) and outputs["content"].strip():
                text = outputs["content"]
            elif not outputs.get("tool_calls"):
                text = _compact(outputs) if outputs else None
        message = outputs["choices"][0].get("message") if isinstance(outputs, dict) and outputs.get("choices") else (
            outputs if isinstance(outputs, dict) and outputs.get("tool_calls") else None)
        if not text and isinstance(message, dict) and message.get("tool_calls"):
            # An agent step that only calls tools answers with calls and no text.
            text = _chat_messages([dict(message, role="assistant")])[0]["content"] or None
        row = dict(id=f"{tid}/{span.get('span_id') or span.get('spanId')}", session_id=tid, output=text, _adapter="mlflow",
                   model=model or "unknown", timestamp=_epoch(span.get("start_time_unix_nano", span.get("start_time_ns"))))
        if isinstance(inputs, dict) and isinstance(inputs.get("messages"), list):
            row["messages"] = [m for m in inputs["messages"] if isinstance(m, dict)]
        elif isinstance(inputs, str):
            row["prompt"] = inputs
        if isinstance(usage, dict) and usage:
            row["usage"] = {k: v for k, v in usage.items() if k != "total_tokens"}
        status = (span.get("status") or {}).get("code") if isinstance(span.get("status"), dict) else span.get("status")
        if isinstance(status, str) and "ERROR" in status.upper():
            row["error"] = "error"
        start, end = span.get("start_time_unix_nano"), span.get("end_time_unix_nano")
        if type(start) is int and type(end) is int and end >= start:
            row["latency_ms"] = (end - start) / 1e6
        yield row


def _otel_attrs(span):
    """Span attributes as a dict, from a plain object or an OTLP/JSON list of `{key, value: {stringValue: ...}}`."""
    attrs = span.get("attributes")
    if isinstance(attrs, dict):
        return attrs
    out = {}
    for item in attrs if isinstance(attrs, list) else ():
        if isinstance(item, dict) and isinstance(item.get("key"), str) and isinstance(item.get("value"), dict):
            value = item["value"]
            out[item["key"]] = next((value[k] for k in ("stringValue", "intValue", "doubleValue", "boolValue", "arrayValue",
                                                         "kvlistValue") if k in value), None)
    return out


def _otel_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _otel_text(parts):
    """Text of a GenAI message: its parts as text, with tool calls and results written as in the other adapters."""
    if isinstance(parts, str):
        return parts
    out = []
    for part in parts if isinstance(parts, list) else ():
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("content"), str):
            out.append(part["content"])
        elif kind == "tool_call":
            out.append(f"[tool call] {part.get('name')} {_compact(part.get('arguments'))}")
        elif kind == "tool_call_response":
            response = part.get("response")
            out.append(response if isinstance(response, str) else _compact(response))
    return "\n".join(t for t in out if t.strip())


_SIZE = re.compile(r"([0-9][0-9,]*(?:[.][0-9]+)?)([kKmM]?)")


def _size(text):
    m = _SIZE.fullmatch(text.strip())
    if not m:
        return None
    return int(round(float(m.group(1).replace(",", "")) * {"": 1, "k": 1000, "m": 1_000_000}[m.group(2).lower()]))


def _aider_history(raw, digest, info):
    """Aider chat history: #### lines are the user's input, > lines are notices, other lines are the reply."""
    found, cur, fence, mode = [], None, False, None
    for line in raw.decode("utf-8", "replace").splitlines():
        started = re.fullmatch(r"# aider chat started at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if started and not fence:
            when = _epoch(started.group(1).replace(" ", "T"))
            cur = dict(id=f"aider-{digest[:12]}-{len(found)}", messages=[], _adapter="aider", _model=None, _stamp=when)
            found.append(cur)
            fence, mode = False, None
            continue
        if cur is None:
            continue
        messages = cur["messages"]
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("#### "):
            if mode != "user":
                messages.append(dict(role="user", content="", id=f"u{len(messages)}", timestamp=cur["_stamp"]))
            messages[-1]["content"] += line[5:] + "\n"
            mode = "user"
        elif not fence and line.startswith(">"):
            mode = "notice"
            text = line[1:].strip()
            m = re.match(r"(?:Main model|Model): (\S+)", text)
            if m and not cur["_model"]:
                cur["_model"] = m.group(1)
            t = re.match(r"Tokens: ([0-9.,]+k?) sent(?:, ([0-9.,]+k?) cache write)?(?:, ([0-9.,]+k?) cache hit)?, "
                         r"([0-9.,]+k?) received", text)
            if t and messages and messages[-1]["role"] == "assistant":
                tin, tout, hit = _size(t.group(1)), _size(t.group(4)), _size(t.group(3) or "0")
                if tin and tout is not None:
                    messages[-1]["usage"] = dict(prompt_tokens=tin, completion_tokens=tout,
                                                 **({"cached_tokens": hit} if hit and hit <= tin else {}))
        elif not line.strip() and not fence:
            if mode != "assistant":
                mode = None
            elif messages:
                messages[-1]["content"] += "\n"
        elif mode == "notice" and not fence:
            continue  # unprefixed continuation of a notice
        elif not messages:
            # Text before the first user line is the rest of the launch notice: a command line that holds a newline
            # (for example a long --message) is echoed with the prefix on its first line only. A reply cannot come first.
            continue
        else:
            if mode != "assistant":
                if messages and messages[-1]["role"] == "assistant":
                    pass  # more of the same reply after a notice
                else:
                    messages.append(dict(role="assistant", content="", id=f"a{len(messages)}", timestamp=cur["_stamp"]))
                mode = "assistant"
            messages[-1]["content"] += line + "\n"
    info["approximate_timestamps"] += bool(found)
    for s in found:
        s.pop("_stamp")
        model = s.pop("_model")
        if model:
            s["model"] = model
        s["messages"] = [dict(m, content=m["content"].strip()) for m in s["messages"] if m["content"].strip()]
        yield s


def _meta(adapter, rid, model, start, tin, tout, usd=None, workflow=None):
    return dict(kind="request_metadata", adapter=adapter, workflow=workflow or "(unnamed)", model=model or "(unknown)",
                requests=1, priced_requests=int(usd is not None), usd=usd, currency="USD", input_tokens=tin,
                output_tokens=tout, cached_tokens=None, start=start, end=None, rid=rid)


def _count(value):
    return value if type(value) is int and 0 <= value <= 10**10 else None


_ROLES = {"human": "user", "user": "user", "ai": "assistant", "assistant": "assistant", "system": "system",
          "developer": "system", "tool": "tool", "function": "tool"}


def _decoded(value):
    """A value that is JSON text in an export, decoded; anything else as it is."""
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _part_text(value):
    value = _decoded(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(p["text"] if isinstance(p, dict) and isinstance(p.get("text"), str) else _compact(p)
                         if not isinstance(p, str) else p for p in value)
    return "" if value is None else _compact(value)


def _call_text(message):
    """The tool calls of a message, in the OpenAI form (function) or the short form (name and args) some libraries log."""
    out = []
    calls = message.get("tool_calls")
    if not isinstance(calls, list) and isinstance(message.get("additional_kwargs"), dict):
        calls = message["additional_kwargs"].get("tool_calls")   # where some libraries keep them
    for call in calls if isinstance(calls, list) else ():
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        out.append(f"{sessions.TOOL_CALL}{function.get('name')} {_compact(function.get('arguments', function.get('args')))}")
    return out


def _lf_message(message):
    if isinstance(message, str):
        return dict(role="user", content=message)
    if not isinstance(message, dict):
        raise ValueError()
    role = _ROLES.get(str(message.get("role") or message.get("type") or "user").lower(), "user")
    body = _otel_text(message["parts"]) if isinstance(message.get("parts"), list) else _part_text(message.get("content"))
    text = "\n".join([t for t in [body] if t] + _call_text(message))
    if role == "tool":
        return dict(role="user", content=sessions.TOOL_RESULT + text)
    return dict(role=role, content=text)


def _langfuse(row):
    """One generation of a Langfuse export: input messages (or text), output message (or text) and usageDetails."""
    inputs, output = _decoded(row.get("input")), _decoded(row.get("output"))
    if isinstance(inputs, dict):
        inputs = inputs.get("messages") if isinstance(inputs.get("messages"), list) else [dict(role="user", content=_compact(inputs))]
    messages = [m for m in (_lf_message(m) for m in (inputs if isinstance(inputs, list) else [inputs]) if m is not None)
                if m["content"].strip()]
    if isinstance(output, list) and output and all(isinstance(m, dict) for m in output):
        output = output[-1]   # the GenAI message form: a list holding the answer
    if isinstance(output, dict) and any(k in output for k in ("role", "parts", "content", "tool_calls")):
        text = _lf_message(output)["content"]
    else:
        text = _part_text(output)   # a string, or a structured answer written as JSON
    usage = row.get("usageDetails") if isinstance(row.get("usageDetails"), dict) else {}
    usage = usage if usage.get("input") or usage.get("output") else row.get("usage") if isinstance(row.get("usage"), dict) else usage
    counts = {k: usage[f] for k, f in (("prompt_tokens", "input"), ("completion_tokens", "output"))
              if type(usage.get(f)) is int and usage[f] >= 0}
    out = dict(id=row.get("id"), session_id=row.get("traceId") or row.get("sessionId"), messages=messages, output=text,
               model=row.get("model") if isinstance(row.get("model"), str) else None, _adapter="langfuse",
               timestamp=row.get("startTime"))
    if len(counts) == 2 and counts["prompt_tokens"] > 0:
        out["usage"] = counts
    start, end = _epoch(row.get("startTime")), _epoch(row.get("endTime"))
    if start is not None and end is not None and end >= start:
        out["latency_ms"] = (end - start) * 1000
    if str(row.get("level") or "").upper() == "ERROR":
        out["error"] = "error"
    return out


def _pi(row, sid):
    """A pi session entry (`type: message`, tree linked by `id` and `parentId`) as the event shape the other
    coding-agent histories use: tool results become user turns and tool calls become tool_use blocks."""
    message = row["message"]
    content = message.get("content")
    if isinstance(content, list):
        blocks = []
        for block in content:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "toolCall":
                arguments = block.get("arguments")
                blocks.append(dict(type="tool_use", name=str(block.get("name") or "tool"),
                                   input=arguments if isinstance(arguments, dict) else {"arguments": _compact(arguments)}))
            elif kind in ("text", "thinking", "image") or isinstance(block, dict):
                blocks.append(block)
        content = blocks
    role = message["role"]
    if role == "toolResult":
        role, content = "user", [dict(type="tool_result", content=content)]
    usage = message.get("usage") or {}
    if role == "assistant":
        message_out = dict(role=role, content=content, id=row.get("id"), model=message.get("model"),
                           usage=dict(input_tokens=usage.get("input"), output_tokens=usage.get("output"),
                                      cache_read_input_tokens=usage.get("cacheRead", 0),
                                      cache_creation_input_tokens=usage.get("cacheWrite", 0)))
    else:
        message_out = dict(role=role, content=content)
    return dict(uuid=row.get("id"), parentUuid=row.get("parentId"), sessionId=sid, timestamp=row.get("timestamp"),
                message=message_out)


def _compact(value):
    if isinstance(value, str):
        return value[:200_000]
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)[:200_000]


def _tool_output(value):
    """A tool result in whichever shape a rollout holds it: text, a list of text parts or an object."""
    if value is None or isinstance(value, str):
        return value or ""
    if isinstance(value, list):
        return [dict(p, type="text") if isinstance(p, dict) and isinstance(p.get("text"), str) else
                {"type": "text", "text": _compact(p)} for p in value]
    return _compact(value)


def _events(rows, info=None):
    """Adapt event envelopes. Ignore duplicate Codex event_msg summaries."""
    sid = model = last_answer = None
    response = 0
    # Exact counts of a CLI session come in assistant.usage events. A usage event belongs to the assistant message with
    # the same API call ID, or else to the message just before it.
    copilot_usage, last, by_call = {}, None, {}
    for row in rows:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        if row.get("type") == "assistant.message" and not data.get("parentToolCallId"):
            last = row
            if data.get("apiCallId") is not None:
                by_call[data["apiCallId"]] = row
        elif row.get("type") == "assistant.usage" and not data.get("parentToolCallId"):
            tin, tout = _count(data.get("inputTokens")), _count(data.get("outputTokens"))
            target = by_call.get(data.get("apiCallId")) or last
            if tin and tout is not None and target is not None and id(target) not in copilot_usage:
                copilot_usage[id(target)] = dict(
                    input_tokens=tin, output_tokens=tout, cache_read_input_tokens=_count(data.get("cacheReadTokens")) or 0,
                    cache_creation_input_tokens=_count(data.get("cacheWriteTokens")) or 0)
    unanswered = False  # an editor transcript's step: the tool calls of its message have no recorded result
    has_items = any(row.get("type") == "response_item" for row in rows)
    for row in rows:
        kind = row.get("type")
        payload = row.get("payload") or {}
        if kind == "session_meta":
            sid = payload.get("id")
        elif kind == "turn_context":
            model = payload.get("model")
        elif kind == "event_msg":
            if payload.get("type") == "token_count" and last_answer:
                usage = (payload.get("info") or {}).get("last_token_usage")
                if usage:
                    last_answer["usage"] = dict(usage, cached_tokens=usage.get("cached_input_tokens", 0))
                last_answer = None
            if not has_items and payload.get("type") in ("user_message", "agent_message"):
                role = "user" if payload["type"] == "user_message" else "assistant"
                last_answer = dict(role=role, content=payload["message"], model=model)
                yield dict(sessionId=sid, timestamp=row.get("timestamp"), message=last_answer)
        elif kind == "response_item":
            item = payload.get("type")
            if item == "message":
                content = [{"type": "text", "text": p["text"]} for p in payload["content"]
                           if p.get("type") in ("input_text", "output_text")]
            elif item in ("function_call", "custom_tool_call", "local_shell_call"):
                # custom tool calls (patch edits) carry a text `input`; shell calls an `action` object
                raw = payload.get("arguments", payload.get("input", payload.get("action")))
                content = [{"type": "tool_use", "name": str(payload.get("name") or item),
                            "input": {"arguments": raw if isinstance(raw, str) else _compact(raw)}}]
            elif item in ("function_call_output", "custom_tool_call_output"):
                content = _tool_output(payload.get("output"))
            else:
                continue
            role = "tool" if item.endswith("_output") else payload.get("role", "assistant")
            if role != "assistant":
                response += 1
            # Items between two non-assistant items (text, reasoning, tool calls) are one model response: they share
            # an id so that the request is one call and the token_count event that follows belongs to it.
            message = dict(id=payload.get("id") or f"response-{response}", role=role, content=content,
                           model=model or payload.get("model"))
            if role == "assistant":
                last_answer = message
            yield dict(sessionId=sid, timestamp=row.get("timestamp"), message=message)
        elif kind in ("user.message", "assistant.message"):
            data = row["data"]
            content = data["content"]
            message = dict(role=kind.split(".")[0], content=content, id=row.get("id"), model=data.get("model"))
            if data.get("parentToolCallId"):
                if info is not None:
                    info["skipped_subagent_messages"] += 1   # a delegated agent's step has a context of its own
                continue
            if kind == "assistant.message":
                # A step that only calls tools has no text. The calls are the answer, and their results arrive as
                # tool.execution_complete events, which are the input of the next step.
                blocks = [dict(type="text", text=content)] if isinstance(content, str) and content.strip() else []
                for request in data.get("toolRequests") if isinstance(data.get("toolRequests"), list) else ():
                    if isinstance(request, dict):
                        args = request.get("arguments")
                        blocks.append(dict(type="tool_use", name=str(request.get("name")),
                                           input=args if isinstance(args, dict) else {"arguments": _compact(args)}))
                message["content"] = blocks
                counted = copilot_usage.get(id(row))
                if counted:
                    message["usage"] = counted
            yield dict(timestamp=row.get("timestamp"), message=message)
        elif kind == "tool.execution_complete":
            data = row["data"]
            if data.get("parentToolCallId"):
                continue
            result = data.get("result") if isinstance(data.get("result"), dict) else {}
            text = result.get("content") if isinstance(result.get("content"), str) else _compact(result.get("content", data.get("error")))
            yield dict(timestamp=row.get("timestamp"), message=dict(
                role="user", content=[dict(type="tool_result", content=text or "")], id=row.get("id")))
        elif row.get("role") in ("user", "assistant", "tool"):
            message = row.get("message", row)
            beside = isinstance(message, dict) and "role" not in message
            if beside:
                message = dict(message, role=row["role"])   # the role may sit beside the message, not inside it
            if beside and row["role"] == "assistant" and unanswered:
                # Editor agent transcripts record the model's messages but not the tool results between them (some do
                # not record the calls either), so a run of assistant messages is a run of requests. Each one follows
                # a placeholder result, and the gap is counted.
                if info is not None:
                    info["omitted_tool_results"] += 1
                yield dict(message=dict(role="user", content=sessions.TOOL_RESULT + "(not recorded in this transcript)"),
                           timestamp=row.get("timestamp"), sessionId=row.get("sessionId"))
            unanswered = bool(beside and row["role"] == "assistant")
            yield dict(message=message, timestamp=row.get("timestamp"), sessionId=row.get("sessionId"))
        elif "message" in row or "uuid" in row:
            yield row


def _gemini(rows, fallback):
    """Apply the visible-message portion of the CLI journal in file order."""
    messages = {}
    sid = fallback
    for row in rows:
        meta = row.get("$set", row)
        sid = meta.get("sessionId") or sid
        if "$rewindTo" in row:
            while messages and messages.popitem()[0] != row["$rewindTo"]:
                pass
        elif "$patch" in row:
            patch = row["$patch"]
            for update in (patch, *patch.get("updates", [])):
                if "content" in update and update.get("id") in messages:
                    messages[update["id"]]["content"] = update["content"]
            for key in patch.get("removeIds", []):
                messages.pop(key, None)
            for key in patch.get("orderIds", []):
                if key in messages:
                    messages[key] = messages.pop(key)
        elif "messages" in meta:
            if "$set" in row:
                messages.clear()
            for msg in meta["messages"]:
                messages[msg["id"]] = msg
        elif row.get("type") in ("user", "gemini"):
            messages[row["id"]] = row
    return dict(sessionId=sid, messages=list(messages.values()))


def _opencode_lines(rows, prefix):
    """A session exported as JSON lines: one message per line, the message info and its `parts` in one object. The lines
    become one export object, which the info and parts reader below converts."""
    flat = [r for r in rows if isinstance(r, dict) and r.get("role") in ("user", "assistant")
            and isinstance(r.get("parts"), list) and isinstance(r.get("id"), str) and r["id"].startswith("msg_")
            and "info" not in r and "message" not in r]
    if not flat or len(flat) * 2 < len(rows):
        return rows
    export = dict(info=dict(id=prefix), messages=[
        dict(info={k: v for k, v in r.items() if k != "parts"}, parts=[p for p in r["parts"] if isinstance(p, dict)])
        for r in flat if not r.get("error")])
    return [export] + [r for r in rows if not any(r is f for f in flat)]


def _opencode(row):
    """Convert OpenCode info/parts JSON exports, excluding reasoning and attachments."""
    messages = []
    for item in row["messages"]:
        info = item["info"]
        stamp = info.get("time", {}).get("created")
        parts = [p for p in item["parts"] if p.get("type") == "text"]
        results = []
        for p in item["parts"]:
            if p.get("type") == "tool":
                state = p.get("state") or {}
                arguments = state.get("input", {})
                parts.append(dict(type="tool_use", name=p["tool"], input=arguments if isinstance(arguments, dict) else
                                  {"arguments": str(arguments)}))
                # The result is stored inside the same part, but the model reads it in the next request.
                result = state.get("output", state.get("error"))
                if isinstance(result, str):
                    results.append(dict(type="tool_result", content=result))
        tokens = info.get("tokens") or {}
        cache = tokens.get("cache") or {}
        reasoning = tokens.get("reasoning") if type(tokens.get("reasoning")) is int else 0
        usage = dict(input_tokens=tokens.get("input"),
                     output_tokens=None if tokens.get("output") is None else tokens["output"] + reasoning,
                     cache_read_input_tokens=cache.get("read", 0), cache_creation_input_tokens=cache.get("write", 0))
        messages.append(dict(role=info["role"], id=info["id"], content=parts, model=info.get("modelID"),
                             timestamp=None if stamp is None else stamp / 1000, usage=usage))
        if results and info["role"] == "assistant":
            messages.append(dict(role="user", content=results))
    return dict(id=row["info"]["id"], messages=messages)


def _envelope(row):
    """Paired request and response exports. A response alone cannot recover the input."""
    req, resp = row.get("request"), row.get("response")
    if not isinstance(req, dict) or not isinstance(resp, dict):
        return row, None
    joined = dict(req, **resp)
    if "eval_count" in resp:
        joined["output"] = resp.get("response") or resp.get("message", {}).get("content")
        joined["usage"] = dict(prompt_tokens=resp.get("prompt_eval_count"), completion_tokens=resp["eval_count"])
        if "total_duration" in resp:
            joined["latency_ms"] = resp["total_duration"] / 1_000_000
        joined["timestamp"] = resp.get("created_at")
        adapter = "ollama"
    else:
        adapter = "chat-completions"
    for field in ("id", "timestamp", "session_id", "retry_count", "latency_ms", "status_code"):
        if field in row and field not in joined:
            joined[field] = row[field]
    return joined, adapter


def _responses(row):
    def text(parts, kind):
        if isinstance(parts, str):
            return parts
        if not isinstance(parts, list) or not all(p.get("type") == kind for p in parts):
            raise ValueError()
        return "\n".join(p["text"] for p in parts)

    inputs = row["input"]
    if isinstance(inputs, str):
        inputs = [dict(role="user", content=inputs)]
    messages = []
    if row.get("instructions"):
        messages.append(dict(role="system", content=row["instructions"]))
    for m in inputs:
        role = m["role"]
        messages.append(dict(role="system" if role == "developer" else role,
                             content=text(m["content"], "output_text" if role == "assistant" else "input_text")))
    outputs = [text(m["content"], "output_text") for m in row["output"] if m.get("type") == "message"]
    if not outputs:
        raise ValueError()
    return dict(row, messages=messages, output="\n".join(outputs), timestamp=row.get("created_at"))


SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "chatgpt": "assistant", "assistant": "assistant",
                  "bing": "assistant", "bard": "assistant", "model": "assistant",
                  "system": "system"}


def _conversation_log(row):
    """Public chat-log datasets: WildChat-style rows (`conversation` of role and content, with the model and a time on the
    row) and ShareGPT-style rows (`conversations` of `from` and `value`). Returns the row with `messages`, or None."""
    items = row.get("conversation")
    if isinstance(items, list) and items and all(isinstance(m, dict) and "role" in m for m in items):
        stamp = row.get("timestamp")
        messages = [dict(role=m["role"], content=m.get("content"),
                         timestamp=m.get("timestamp") or (stamp if m["role"] == "assistant" else None)) for m in items]
        ident = row.get("conversation_hash") or row.get("conversation_id") or row.get("id")
        return dict(id=ident, model=row.get("model"), messages=messages)
    items = row.get("conversations")
    if isinstance(items, list) and items and all(isinstance(m, dict) and "from" in m and "value" in m for m in items):
        messages = []
        for m in items:
            role = SHAREGPT_ROLES.get(str(m["from"]).lower())
            if role is None:
                raise ValueError()
            messages.append(dict(role=role, content=m["value"]))
        return dict(id=row.get("id"), model=row.get("model"), messages=messages)
    return None


def _gemini_result(value):
    """Text of a tool result as the Gemini CLI records it: function responses holding an output, or any other value."""
    out = []
    for item in value if isinstance(value, list) else [value]:
        response = (item.get("functionResponse") or {}).get("response") if isinstance(item, dict) else None
        if isinstance(response, dict):
            part = response.get("output", response.get("error", response))
        else:
            part = item
        out.append(part if isinstance(part, str) else _compact(part))
    return "\n".join(t for t in out if t)


def _usage(call, usage):
    """Prefer complete counts. Cache reads may be included in or additional to input."""
    total = usage.get("prompt_tokens", usage.get("input_tokens"))
    out = usage.get("completion_tokens", usage.get("output_tokens"))
    if total is None or out is None:
        return call
    cached = usage.get("cache_read_input_tokens", (usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}).get(
        "cached_tokens", usage.get("cached_tokens", 0)))
    written = usage.get("cache_creation_input_tokens", usage.get("cache_write_tokens", 0))
    if any(type(n) is not int or n < 0 or n > 10**10 for n in (total, out, cached, written)):
        raise ValueError()
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        total += cached + written
    if cached + written > total:
        raise ValueError()
    split = usage.get("cache_creation")
    long = split.get("ephemeral_1h_input_tokens", 0) if isinstance(split, dict) else 0
    long = long if type(long) is int and 0 <= long <= written else 0  # the one-hour part of the writes, when the log splits them
    return replace(call, input_tokens=total, output_tokens=out, cached_tokens=cached,
                   cache_write_tokens=written, cache_write_1h_tokens=long, tokens_estimated=False)


def _chat_messages(messages):
    """Chat-completions messages in the roles and text the replay reads: `developer` is a system message, a tool call
    or result is written as text like the session adapters do, so agent API logs are analyzed instead of excluded."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            out.append(m)
            continue
        role, content = m["role"], m.get("content")
        calls = m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else []
        if m.get("function_call"):
            calls = [dict(function=m["function_call"])]
        if role == "developer":
            role = "system"
        if calls or role in ("tool", "function"):
            if isinstance(content, list):
                content = "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
            text = content if isinstance(content, str) else ""
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    raise ValueError()
                text += f"\n{sessions.TOOL_CALL}{function.get('name')} {_compact(function.get('arguments'))}"
            if role in ("tool", "function"):
                role, text = "user", sessions.TOOL_RESULT + text
            m = dict(role=role, content=text.strip())
        elif role != m["role"]:
            m = dict(m, role=role)
        out.append(m)
    return out


def _native(row, fallback):
    if isinstance(row.get("messages"), list):
        row = dict(row, messages=_chat_messages(row["messages"]))
    if "input" in row and "messages" not in row and "prompt" not in row:
        row = assess.call(row, "", row.get("model") or "unknown")
        if not row:
            raise ValueError()
        row.pop("workflow")
    if isinstance(row.get("prompt"), str) and "messages" not in row:
        row = dict(row, messages=[dict(role="user", content=row["prompt"])])
    if "request_id" in row and "id" not in row:
        row = dict(row, id=row["request_id"])
    if "created" in row and "timestamp" not in row:
        row = dict(row, timestamp=row["created"])
    if row.get("tools") or row.get("functions"):
        # Mark offered tools even when the response did not call one. Never include schemas.
        row = dict(row, messages=[dict(role="system", content="The assistant had these tools: [omitted]"),
                                  *row["messages"]])
    fields = dict(ingest.NATIVE.fields, input_tokens=("chars", 4), output_tokens=("chars", 4))
    call = ingest.build_call(dict(row, model=row.get("model") or "unknown"), "record",
                             replace(ingest.NATIVE, fields=fields), fallback)
    usage = row.get("usage") or row
    for key in ("cached_tokens", "cache_write_tokens"):
        if key in row:
            usage = dict(usage, **{key: row[key]})
    return _usage(call, usage)
