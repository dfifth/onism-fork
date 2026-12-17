"""Write the sessions of this example: invented coding-agent sessions, in two shapes, plus a few plain calls.

    python examples/sessions/make_sessions.py

    inbox/local-1.jsonl ... local-6.jsonl   sessions as a local tool might keep them: one event per line, an assistant message spread
                                            over one line per content block, other lines (mode changes, file snapshots) between
    inbox/gateway.jsonl                     24 plain calls, in the native shape, from the repository's example log, moved to the same days
    cloud-export.json                       12 sessions as a cloud service might return them: one object per session, with its messages

Every name, file, number and sentence is invented. The shapes are made up for this example and match no product. The files are
a function of SEED; tests/test_examples.py checks that the committed files are what this script writes.
"""

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE_LOG = HERE.parent / "calls.example.jsonl"
SEED = 20261212
FIRST_DAY = datetime(2026, 11, 2, 9, 0, 0, tzinfo=timezone.utc)
DAYS = 9
LOCAL_FILES, SESSIONS_PER_FILE, CLOUD_SESSIONS, GATEWAY_CALLS = 6, 6, 12, 24
MODEL = "reference-model"

FILES = ["parser.py", "config.py", "cache.py", "server.py", "utils.py", "models.py", "report.py", "scheduler.py"]
NAMES = ["load_rows", "merge_state", "parse_header", "build_index", "flush_cache", "read_config", "render_table", "retry_call", "split_batch", "check_limit"]
FLAGS = [("verbose", "prints each step"), ("dry-run", "shows what would change and changes nothing"), ("limit", "stops after N items"), ("quiet", "prints only errors")]
SECRET_LINE = 'api_key = "' + "q7Zk" + "R2mX9" + "vB4tLc8Wp3Hn" + '"'  # an invented value, built from pieces; its mix of letters and digits is what the credential scan looks for


def tokens(text):
    return max(1, len(text) // 4)


class Context:
    """Counts what a model would have read: the whole conversation so far, of which the part before the newest turn is cached."""

    def __init__(self, rng):
        self.size = 2500 + rng.randrange(1500)
        self.new = 0

    def add(self, text):
        self.new += tokens(text)

    def usage(self, rng, out_tokens):
        cached, fresh = self.size, self.new
        self.size += self.new
        self.new = 0
        return {"input_tokens": 2 + rng.randrange(4), "cache_read_input_tokens": cached, "cache_creation_input_tokens": fresh, "output_tokens": out_tokens}


def plan(rng, number):
    """One task as (user request, [(sentence before the step, tool, arguments, tool result)], closing sentence)."""
    kind = rng.choice(["rename", "fix", "flag", "explain"])
    f1, f2 = rng.sample(FILES, 2)
    old, new = rng.sample(NAMES, 2)
    if kind == "rename":
        steps = [
            (f"I will find every use of {old}.", "Grep", {"pattern": old}, f"{f1}:{10 + number}: def {old}(rows):\n{f2}:{3 + number}:     return {old}(batch)"),
            (f"Renaming it in {f1}.", "Edit", {"path": f1, "old": old, "new": new}, "edited 1 place"),
            (f"And in {f2}.", "Edit", {"path": f2, "old": old, "new": new}, "edited 1 place"),
        ]
        return f"Rename {old} to {new} everywhere in the project.", steps, f"Renamed {old} to {new} in {f1} and {f2}."
    if kind == "fix":
        a, b = rng.randrange(1, 9), rng.randrange(10, 99)
        steps = [
            (f"Running the failing test first.", "Run", {"command": f"pytest -k {new}"}, f"FAILED test_{new} - assert {a} == {b}\n1 failed"),
            (f"The function lives in {f1}; reading it.", "Read", {"path": f1}, f"def {new}(x):\n    return x + {b}  # expected {a}"),
            (f"The constant is wrong; fixing it.", "Edit", {"path": f1, "old": f"x + {b}", "new": f"x + {a}"}, "edited 1 place"),
            (f"Running the test again.", "Run", {"command": f"pytest -k {new}"}, "1 passed"),
        ]
        return f"test_{new} fails with an assertion error. Please fix it.", steps, f"The constant in {new} was {b}, the test expects {a}. Fixed, and the test passes."
    if kind == "flag":
        flag, what = rng.choice(FLAGS)
        steps = [
            ("Looking at how the command line is built.", "Read", {"path": "cli.py"}, f"parser.add_argument('--out')\n# {len(FLAGS)} options so far"),
            (f"Adding --{flag}.", "Edit", {"path": "cli.py", "old": "parser.add_argument('--out')", "new": f"parser.add_argument('--out')\nparser.add_argument('--{flag}', action='store_true')"}, "edited 1 place"),
        ]
        return f"Add a --{flag} option to cli.py that {what}.", steps, f"Added --{flag} to cli.py. It is a plain switch; the behaviour behind it is not written yet."
    steps = [(f"Reading {f1}.", "Read", {"path": f1}, f"def {old}(rows):\n    seen = set()\n    return [r for r in rows if r not in seen and not seen.add(r)]")]
    return f"What does {old} in {f1} do?", steps, f"{old} returns the rows without repeats, keeping the order of first appearance."


def messages_of(rng, number, with_image=False, with_secret=False):
    """The session as a list of (role, content blocks, usage or None, assistant message id)."""
    request, steps, closing = plan(rng, number)
    context = Context(rng)
    context.add(request)
    out = [("user", request, None, None)]
    for index, (say, tool, arguments, result) in enumerate(steps, start=1):
        blocks = [{"type": "thinking", "thinking": "weigh the next step"}] if rng.random() < 0.6 else []
        blocks += [{"type": "text", "text": say}, {"type": "tool_use", "id": f"t{index}", "name": tool, "input": arguments}]
        used = tokens(say) + tokens(json.dumps(arguments)) + (rng.randrange(20, 160) if blocks[0]["type"] == "thinking" else 0)
        out.append(("assistant", blocks, context.usage(rng, used), f"m{index}"))
        if with_image and index == 1:
            body = [{"type": "text", "text": result}, {"type": "image", "source": "screenshot"}]
        elif with_secret and index == 1:
            body = result + "\n" + SECRET_LINE
        else:
            body = result
        context.add(json.dumps(body))
        out.append(("user", [{"type": "tool_result", "tool_use_id": f"t{index}", "content": body}], None, None))
    out.append(("assistant", [{"type": "text", "text": closing}], context.usage(rng, tokens(closing) + rng.randrange(10, 60)), f"m{len(steps) + 1}"))
    return out


def stamp(when):
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def events_of(sid, rng, number, start, **flags):
    """The session as event lines: one per user message, one per content block of an assistant message, metadata lines between."""
    records, parent, moment = [], None, start
    for i, (role, content, usage, message_id) in enumerate(messages_of(rng, number, **flags)):
        moment += timedelta(seconds=rng.randrange(3, 40))
        for j, content_of_record in enumerate([[b] for b in content] if role == "assistant" else [content]):
            uid = f"{sid}-{i}-{j}"
            message = {"role": role, "content": content_of_record}
            if role == "assistant":
                message.update(id=f"{sid}-{message_id}", model=MODEL, usage=usage)
            records.append({"type": role, "sessionId": sid, "uuid": uid, "parentUuid": parent, "timestamp": stamp(moment), "message": message})
            parent = uid
        if rng.random() < 0.4:
            records.append({"type": "mode", "sessionId": sid, "uuid": f"{sid}-{i}-meta", "parentUuid": parent, "mode": "normal"})
            parent = f"{sid}-{i}-meta"
    return records


def object_of(sid, rng, number, start, **flags):
    """The session as one object with its messages."""
    moment, out = start, []
    for role, content, usage, message_id in messages_of(rng, number, **flags):
        moment += timedelta(seconds=rng.randrange(3, 40))
        message = {"role": role, "content": content, "timestamp": stamp(moment)}
        if role == "assistant":
            message.update(id=f"{sid}-{message_id}", usage=usage)
        out.append(message)
    return {"id": sid, "model": MODEL, "messages": [{"role": "system", "content": "You are a coding assistant working in the user's repository."}, *out]}


def lines(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def build():
    """{relative path: text} of every file this example holds."""
    rng = random.Random(SEED)
    files, number = {}, 0
    total = LOCAL_FILES * SESSIONS_PER_FILE + CLOUD_SESSIONS
    slots = sorted(rng.sample(range(total * 1000), total))
    when = lambda n: FIRST_DAY + timedelta(seconds=slots[n] * DAYS * 86400 // (total * 1000))  # noqa: E731
    for f in range(LOCAL_FILES):
        rows = []
        for _ in range(SESSIONS_PER_FILE):
            flags = {"with_image": number == 7, "with_secret": number == 20}
            rows += events_of(f"local-{number:02d}", rng, number, when(number), **flags)
            number += 1
        files[f"inbox/local-{f + 1}.jsonl"] = lines(rows)
    sessions = []
    for _ in range(CLOUD_SESSIONS):
        sessions.append(object_of(f"cloud-{number:02d}", rng, number, when(number), with_image=number == 40))
        number += 1
    files["cloud-export.json"] = json.dumps(sessions, sort_keys=True, indent=1) + "\n"
    plain = [json.loads(line) for line in NATIVE_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    triage = [dict(r) for r in plain if r["workflow"] == "ticket-triage"][:GATEWAY_CALLS]
    for r, offset in zip(triage, sorted(rng.sample(range(DAYS * 86400), len(triage)))):
        r["timestamp"] = (FIRST_DAY + timedelta(seconds=offset)).timestamp()  # the same days as the sessions, so one window fits the folder
    files["inbox/gateway.jsonl"] = lines(triage)
    return files


if __name__ == "__main__":
    for name, text in build().items():
        path = HERE / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {name}")
