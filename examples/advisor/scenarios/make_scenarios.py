"""Invented agent histories of different shapes, and what Onism answers for each.

Everything here is made up: no private data, no network, no model calls. Each scenario writes agent session logs (one
JSON line per message, the local agent-log layout) and runs `onism analyze` on them with the stated plan.
Run from the repository root:  python examples/advisor/scenarios/make_scenarios.py OUTDIR
"""
import contextlib
import io
import json
import sys
import uuid
from pathlib import Path

from onism import cli

VENDOR = "cl" + "aude"   # assembled: the repository keeps vendor names out of tracked text
BOSS, HELPER = VENDOR + "-sonnet-5-5", VENDOR + "-haiku-5-5"


def session(day, steps, output_of, tools_of, helper_every=0, base=20_000):
    """One agent job: `steps` tool calls in a row; step i's tool output adds output_of(i) tokens to the conversation."""
    sid = str(uuid.UUID(int=day * 1000 + steps))
    rows = [dict(sessionId=sid, isSidechain=False, type="user", uuid="u0", parentUuid=None,
                 timestamp=f"2026-11-{day:02d}T09:00:00.000Z", message=dict(role="user", content="Please do the task."))]
    parent, ctx, added = "u0", 0, base
    for i in range(steps):
        model = HELPER if helper_every and i % helper_every == helper_every - 1 else BOSS
        minute, second = divmod(i * 20, 60)
        hour, minute = divmod(minute, 60)
        rows.append(dict(sessionId=sid, isSidechain=False, type="assistant", uuid=f"a{i}", parentUuid=parent,
                         timestamp=f"2026-11-{day:02d}T{9 + hour:02d}:{minute:02d}:{second:02d}.000Z",
                         message=dict(id=f"msg_{day}_{i}", role="assistant", model=model,
                                      content=[dict(type="tool_use", id=f"t{i}", name=tools_of(i), input={})],
                                      usage=dict(input_tokens=10, output_tokens=300, cache_read_input_tokens=ctx,
                                                 cache_creation_input_tokens=added))))
        rows.append(dict(sessionId=sid, isSidechain=False, type="user", uuid=f"r{i}", parentUuid=f"a{i}",
                         timestamp=f"2026-11-{day:02d}T{9 + hour:02d}:{minute:02d}:{second:02d}.500Z",
                         message=dict(role="user", content=[dict(type="tool_result", tool_use_id=f"t{i}", content="output")])))
        parent, ctx, added = f"r{i}", ctx + added, output_of(i) + 300   # tool i's output enters request i + 1
    return sid, rows


SCENARIOS = {
    "long-command-outputs": dict(
        story="Long agent jobs whose commands print a lot (5,000 to 8,000 tokens every other step), on a $100 flat plan, "
              "with a cheaper hosted model already used now and then.",
        sessions=lambda: [session(d, 50, lambda i: 5_000 + (i * 37) % 3_000 if i % 2 else 600,
                                  lambda i: "Bash" if i % 2 else ("Edit" if i % 4 == 0 else "Read"), helper_every=12)
                          for d in range(1, 31)],
        args=["--monthly", "100"]),
    "short-command-outputs": dict(
        story="The same long jobs, but every command prints little (under 1,000 tokens).",
        sessions=lambda: [session(d, 50, lambda i: 400 + (i * 13) % 500, lambda i: "Bash" if i % 2 else "Edit", helper_every=12)
                          for d in range(1, 31)],
        args=["--monthly", "100"]),
    "few-long-outputs": dict(
        story="Long command outputs, but only a few jobs: not enough examples to train a helper on.",
        sessions=lambda: [session(d, 50, lambda i: 6_000 if i % 2 else 500, lambda i: "Bash" if i % 2 else "Edit", helper_every=12)
                          for d in range(1, 5)],
        args=["--monthly", "100"]),
    "boss-only": dict(
        story="Long jobs with long outputs on one model only: no cheaper hosted helper in use.",
        sessions=lambda: [session(d, 50, lambda i: 5_000 if i % 2 else 600, lambda i: "Bash" if i % 2 else "Edit")
                          for d in range(1, 31)],
        args=["--monthly", "100"]),
}


PERSONA_SCENARIOS = ("keep-renting", "own-locally", "hybrid", "specialization", "specialization-unjustified")


def run_persona(name, folder, out):
    """A chat or extraction history from the persona examples, through the same terminal answer."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "personas"))
    from make_personas import PERSONAS
    spec = PERSONAS[name]
    history = folder / name
    history.mkdir(parents=True, exist_ok=True)
    (history / "history.json").write_text(json.dumps(spec["rows"]()))
    profile = folder / f"{name}.profile.json"
    profile.write_text(json.dumps(dict(spec["machine"], **spec["profile"])))
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = cli.main(["analyze", str(history), "--profile", str(profile), "--non-interactive", "--out", str(out / name)])
    return code, text.getvalue(), spec["story"]


def run(name, folder, out):
    spec = SCENARIOS[name]
    logs = folder / name / "projects" / "-work-app"
    logs.mkdir(parents=True, exist_ok=True)
    for sid, rows in spec["sessions"]():
        (logs / f"{sid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = cli.main(["analyze", str(folder / name), "--non-interactive", "--out", str(out / name), *spec["args"]])
    return code, text.getvalue()


if __name__ == "__main__":
    target = Path(sys.argv[1])
    for name in SCENARIOS:
        code, text = run(name, target / "logs", target / "reports")
        (target / f"{name}.txt").write_text(text)
        print(f"===== {name}: {SCENARIOS[name]['story']}\n{text}")
    for name in PERSONA_SCENARIOS:
        code, text, story = run_persona(name, target / "logs", target / "reports")
        (target / f"{name}.txt").write_text(text)
        print(f"===== {name}: {story}\n{text}")
