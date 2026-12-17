"""Generate synthetic histories and run the advisor for materially different personas.

Everything here is invented: no private data, no network, no model calls.
Run from the repository root:  python examples/advisor/personas/make_personas.py OUTDIR
"""
import json
import sys
import tempfile
from pathlib import Path

from onism import cli

GPU = dict(ram_gib=64, available_gib=48, vram_gib=24, disk_gib=500)
LAPTOP = dict(ram_gib=8, available_gib=3, vram_gib=0, disk_gib=40)


def call(i, prompt, model, tin=1200, tout=150, truth=None, ts=None):
    row = dict(id=f"c{i}", prompt=prompt, output="ok", model=model, usage=dict(prompt_tokens=tin, completion_tokens=tout),
               timestamp=ts or f"2026-11-{1 + i % 28:02d}T10:00:00Z")
    if truth:
        row["truth"] = truth
    return row


def invoices(n, model, start=0, truth=False):
    return [call(start + i, f"Extract the invoice number and total amount from this text: invoice {1000 + i} total {i * 3 % 90 + 10}.50 EUR",
                 model, 1500, 40, truth=f"{1000 + i}|{i * 3 % 90 + 10}.50" if truth else None) for i in range(n)]


def hard(n, model, start=0):
    return [call(start + i, f"Debug why the build fails across the services in repository {i}. The stack trace points at a race condition "
                 f"between the queue worker and the migration script, and tests pass locally but fail in CI on step {i % 7}.",
                 model, 9000, 1800) for i in range(n)]


def chat(n, model, start=0):
    return [call(start + i, f"Can you explain idea number {i} about {['tides', 'tax brackets', 'sourdough', 'chess openings'][i % 4]} simply?",
                 model, 200, 400) for i in range(n)]


PERSONAS = {
    "keep-renting": dict(
        rows=lambda: chat(40, "gpt-5.4") + hard(30, "gpt-5.4", 100), machine=LAPTOP, profile=dict(monthly=[20]),
        story="Subscriber with a thin laptop and mostly hard, one-off work. Keeping the plan is the honest answer."),
    "own-locally": dict(
        rows=lambda: invoices(180, "gpt-5.4"), machine=GPU,
        profile=dict(metered=True, local_monthly=6, days=3),
        story="Privacy-first developer with a 24 GiB GPU and heavy repetitive extraction on a metered API."),
    "hybrid": dict(
        rows=lambda: invoices(150, "gpt-5.4") + hard(20, "gpt-5.4", 5000), machine=GPU,
        profile=dict(metered=True, local_monthly=6, days=3, minimum_success=.9,
                     outcomes=[dict(task="extraction", model="qwen3:8b", route="local", successes=196, total=200)]),
        story="Same GPU, repetitive extraction plus occasional hard debugging. Extraction moves local on measured evidence; the hard work stays hosted."),
    "specialization": dict(
        rows=lambda: invoices(600, "gpt-5.4", truth=True), machine=GPU,
        profile=dict(metered=True, local_monthly=6, days=3, minimum_success=.85),
        story="A single repeated, structured workflow at high volume with reference answers: training a small model is worth weighing."),
    "specialization-unjustified": dict(
        rows=lambda: invoices(100, "gpt-5.4-mini", truth=True), machine=GPU,
        profile=dict(metered=True, local_monthly=6, days=3),
        story="The same workflow at lower volume on an already cheap model. Too few repeats to train on."),
    "metadata-only": dict(
        rows=None, files=lambda: {"history.json": json.dumps(gateway_rows())}, machine=GPU, profile={},
        story="Only a spending export from a gateway. No prompts exist, so no task, routing or savings claims are possible."),
    "insufficient-evidence": dict(
        rows=lambda: chat(25, "gpt-5.4") + hard(10, "gpt-5.4", 100), machine=LAPTOP, profile={},
        story="History but no billing information on a thin laptop: usage findings and conditional thresholds only."),
}


def gateway_rows():
    out = []
    for i in range(240):
        out.append(dict(id=f"g{i}", type="GENERATION", name=["route", "summarize", "extract"][i % 3], model="gpt-5.4-mini",
                        totalCost=0.004 + (i % 5) * .001, usageDetails=dict(input=1800 + i, output=120),
                        startTime=f"2026-{10 + i % 3}-{1 + i % 27:02d}T09:00:00Z"))
    return out


def agent_rows(n, model, start=0):
    """Long tool-using sessions: many turns, tools on offer, large inputs."""
    out = []
    for i in range(n):
        turns = []
        for t in range(6):
            turns.append(dict(role="user", content=f"Step {t}: continue the migration of service {i}, then run the tests and fix what breaks."))
            turns.append(dict(role="assistant", content=f"Ran step {t}; tests still failing in module {t}, patching next."))
        turns.append(dict(role="user", content=f"Now reconcile the failing integration test for service {i} with the schema change."))
        out.append(dict(id=f"a{start + i}", model=model, messages=turns, output="patched and re-ran", tools=[dict(name="shell"), dict(name="edit")],
                        usage=dict(prompt_tokens=24000, completion_tokens=2500), timestamp=f"2026-11-{1 + (start + i) % 28:02d}T10:00:00Z"))
    return out


def conflicting_files():
    first = invoices(20, "gpt-5.4")
    # Same IDs again with different prompts and answers, and token counts that contradict the text length.
    clash = [dict(r, prompt=r["prompt"] + " (revised)", output="different") for r in first[:6]]
    skewed = [dict(call(900 + i, "Summarize the meeting notes about the quarterly plan in two sentences. " * 4, "gpt-5.4", 3, 3), id=f"s{i}")
              for i in range(10)]
    impossible = [dict(call(950 + i, "Translate this paragraph to a formal tone.", "gpt-5.4"), id=f"x{i}",
                       usage=dict(prompt_tokens=100, completion_tokens=10, cache_read_input_tokens=50,
                                  cache_creation_input_tokens=10 ** 12)) for i in range(5)]
    billing = dict(start_time=1761955200, end_time=1762041600, results=[
        dict(object="organization.costs.result", amount=dict(value=12.5, currency="usd"), line_item="gpt-5.4, input"),
        dict(object="organization.costs.result", amount=dict(value=9.0, currency="eur"), line_item="gpt-5.4, output")])
    return {"calls.jsonl": "\n".join(json.dumps(r) for r in first + clash + skewed + impossible),
            "billing.json": json.dumps(billing)}


def account_export(account, n, start):
    """One conversation export per account. Both use the same model id."""
    chats = []
    for i in range(n):
        base = f"{account}-{i}"
        chats.append(dict(uuid=f"conv-{base}", account=dict(uuid=account), model="gpt-5.4", chat_messages=[
            dict(uuid=f"{base}-h", sender="human", text=f"Explain topic {start + i} about budgeting in plain words.",
                 parent_message_uuid="00000000-0000-4000-8000-000000000000", created_at=f"2026-11-{1 + i % 28:02d}T09:00:00Z"),
            dict(uuid=f"{base}-a", sender="assistant", text="Here is a plain explanation with a short example.",
                 parent_message_uuid=f"{base}-h", created_at=f"2026-11-{1 + i % 28:02d}T09:00:05Z")]))
    return chats


def mixed_rows():
    cloud = hard(12, "gpt-5.4", 0) + chat(12, "gpt-5.4", 100)
    local = [dict(call(300 + i, f"Classify the support ticket number {i} as billing, bug or account.", "qwen3:8b", 300, 5),
                  output="billing") for i in range(60)]
    return cloud + local


PERSONAS.update({
    "apple-silicon": dict(
        rows=lambda: invoices(150, "gpt-5.4") + hard(8, "gpt-5.4", 5000),
        machine=dict(ram_gib=32, available_gib=20, vram_gib=0, disk_gib=200),
        profile=dict(metered=True, local_monthly=3, days=3, unified=True, minimum_success=.9,
                     outcomes=[dict(task="extraction", model="qwen3:8b", route="local", successes=196, total=200)]),
        story="Laptop with 32 GiB of unified memory and no separate GPU, entered by hand with the unified-memory flag. "
              "Repetitive extraction on a metered API and a little hard work."),
    "several-subscriptions": dict(
        rows=lambda: chat(20, "gpt-5.4") + invoices(20, "gpt-5.2") + hard(10, "gemini-3.1-pro-preview", 200), machine=LAPTOP,
        profile=dict(monthly=[20, 20, 25], days=3),
        story="Three separate plans, each tied to one model, on a thin laptop. Spending is flat, so there is little to move."),
    "free-tier": dict(
        rows=lambda: chat(30, "gpt-4o-mini"), machine=LAPTOP, profile=dict(monthly=[0], days=3),
        story="Everything runs on free plans and the bill is zero. There is nothing to save, and the report must not invent a saving."),
    "unknown-format": dict(
        rows=None, files=lambda: {"notes.json": json.dumps([dict(note=f"entry {i}", tags=["a", "b"], score=i) for i in range(50)]),
                                  "export.csv": "name,color,size\n" + "\n".join(f"item{i},red,{i}" for i in range(30)) + "\n",
                                  "broken.jsonl": "{not json}\n" * 20},
        machine=LAPTOP, profile={},
        story="The folder holds files from a tool the readers do not know. Nothing can be analyzed, and the report counts what was left out."),
    "complex-agents": dict(
        rows=lambda: agent_rows(30, "gpt-5.4"), machine=GPU, profile=dict(monthly=[200], metered=True, local_monthly=6, days=3),
        story="Long multi-step agent sessions with tools and very large inputs. Nothing here is a candidate for a smaller model."),
    "conflicting-data": dict(
        rows=None, files=conflicting_files, machine=GPU, profile=dict(days=3),
        story="Repeated IDs with different content, token counts that contradict the text, impossible cache figures and a billing export "
              "in two currencies. The report must count and flag the conflicts, not average them away."),
    "shared-accounts": dict(
        rows=lambda: account_export("acct-personal", 10, 0) + account_export("acct-work", 10, 100), machine=LAPTOP,
        profile=dict(monthly=[20, 20], days=3),
        story="Two accounts exporting conversations with the same model id. The history cannot say whose plan paid for what."),
    "mixed-cloud-local": dict(
        rows=mixed_rows, machine=GPU, profile=dict(metered=True, local_monthly=6, days=3),
        story="Most traffic already runs on a local model at no per-token cost. What is left on the hosted model is hard or unclear, so there is little more to move."),
})


def main(out, only=None):
    out = Path(out)
    for name, spec in PERSONAS.items():
        if only and name not in only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "history"
            history.mkdir()
            if spec.get("files"):
                for filename, text in spec["files"]().items():
                    (history / filename).write_text(text)
            else:
                (history / "history.json").write_text(json.dumps(spec["rows"]()))
            profile = Path(tmp) / "profile.json"
            profile.write_text(json.dumps(dict(spec["machine"], **spec["profile"])))
            target = out / name
            assert cli.main(["analyze", str(history), "--profile", str(profile), "--out", str(target)]) == 0
            (target / "STORY.txt").write_text(spec["story"] + "\n")


def write_inputs(out, only=None):
    """Write each persona's history folder and profile so the exact `onism analyze` command can be run by hand."""
    out = Path(out)
    for name, spec in PERSONAS.items():
        if only and name not in only:
            continue
        folder = out / name / "history"
        folder.mkdir(parents=True)
        if spec.get("files"):
            for filename, text in spec["files"]().items():
                (folder / filename).write_text(text)
        else:
            (folder / "history.json").write_text(json.dumps(spec["rows"]()))
        (out / name / "profile.json").write_text(json.dumps(dict(spec["machine"], **spec["profile"]), indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inputs"]:
        write_inputs(sys.argv[2], sys.argv[3:] or None)
        raise SystemExit(0)
    main(sys.argv[1] if len(sys.argv) > 1 else "personas-out", sys.argv[2:] or None)
