"""Synthetic coding-session transcripts for the tests: invented names, text and numbers, shaped like agent transcripts.

`events()` writes the shape with one event per record (an assistant message spread over one record per content block, with
metadata records between), `session_object()` the shape with one record per whole session.
"""

import copy


def usage(fresh=3, cache_read=1000, cache_write=0, out=50):
    return {"input_tokens": fresh, "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_write, "output_tokens": out}


def event(sid, uid, parent, role, content, msg_id=None, model="reference-model", use=None, stamp="2026-11-02T10:00:00Z"):
    message = {"role": role, "content": content}
    if role == "assistant":
        message.update(id=msg_id, model=model, usage=use if use is not None else usage())
    return {"type": role, "sessionId": sid, "uuid": uid, "parentUuid": parent, "timestamp": stamp, "message": message}


def meta(sid, uid, parent):
    return {"type": "mode", "sessionId": sid, "uuid": uid, "parentUuid": parent, "mode": "normal"}


def thinking(text="plan the step"):
    return {"type": "thinking", "thinking": text}


def text(value):
    return {"type": "text", "text": value}


def tool_use(name, **arguments):
    return {"type": "tool_use", "id": "t-" + name, "name": name, "input": arguments}


def tool_result(value, error=False):
    return {"type": "tool_result", "tool_use_id": "t", "content": value, "is_error": error}


def events(sid="s1"):
    """A thread: user asks, the assistant thinks, says something and reads a file (three records, one message), the tool
    answers, the assistant finishes. Beside it a side thread (a helper started from the first assistant message) whose records are in
    the same file. Returns the records in file order."""
    return [
        event(sid, "u1", None, "user", "Fix the failing test in parser.py"),
        meta(sid, "m1", "u1"),
        event(sid, "a1-0", "u1", "assistant", [thinking()], "msg-1", use=usage(3, 1000, 200, 60)),
        event(sid, "a1-1", "a1-0", "assistant", [text("Let me read the file.")], "msg-1", use=usage(3, 1000, 200, 60)),
        event(sid, "a1-2", "a1-1", "assistant", [tool_use("Read", path="parser.py")], "msg-1", use=usage(3, 1000, 200, 60)),
        event(sid, "side-u", "a1-2", "user", "Count the lines of parser.py"),
        event(sid, "side-a", "side-u", "assistant", [text("There are 120 lines.")], "msg-side", use=usage(2, 1400, 0, 10)),
        event(sid, "u2", "a1-2", "user", [tool_result("def parse(): return 1")]),
        meta(sid, "m2", "u2"),
        event(sid, "a2-0", "u2", "assistant", [text("The test expects 2. I changed it.")], "msg-2", use=usage(4, 1300, 0, 30)),
    ]


def session_object(sid="cloud-1", model="reference-model"):
    return {
        "id": sid, "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "Rename the variable x to count"},
            {"id": "c1", "role": "assistant", "content": [text("Renaming."), tool_use("Edit", old="x", new="count")], "usage": usage(5, 800, 0, 40)},
            {"role": "user", "content": [tool_result("ok")]},
            {"id": "c2", "role": "assistant", "content": [text("Done: x is now count.")], "usage": usage(5, 900, 0, 20)},
        ],
    }


def native(n=3, model="reference-model", prefix="n"):
    return [
        {"id": f"{prefix}{i}", "model": model, "messages": [{"role": "system", "content": "Label the ticket."}, {"role": "user", "content": f"Ticket {i}: refund please"}],
         "output": "billing", "usage": {"prompt_tokens": 20, "completion_tokens": 2}, "timestamp": 1793613600.0 + i}
        for i in range(n)
    ]


def settings(**session):
    from tests import demo_data as demo

    s = copy.deepcopy(demo.demo_settings())
    block = {
        "replay_instruction": "Continue the transcript. A tool call is a line that starts with [tool call].",
        "workflow_by": "tool_or_text",
        "usage": {"input": ["usage.input_tokens", "usage.cache_creation_input_tokens"], "cached": ["usage.cache_read_input_tokens"], "output": ["usage.output_tokens"]},
        "max_prompt_tokens": 100000, "non_text": "unsupported", "tool_definitions": "none",
        "timestamp_path": "timestamp", "id_path": "uuid", "parent_path": "parentUuid",
    }
    block.update(session)
    for key in [k for k, v in block.items() if v is None]:
        del block[key]
    s["log"] = {"detect": "auto", "on_unsupported": "exclude", "on_duplicate": "first", "on_secrets": "exclude", "on_incomplete_last_record": "exclude", "session": block}
    s["reference"]["cached_in_per_mtok"] = 0.3
    return s
