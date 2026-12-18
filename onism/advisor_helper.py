"""Opt-in: measure a helper on your own long tool outputs. `onism check-helper`.

The plan's hand-off saving rests on two assumptions: how short a helper's report is, and whether it keeps what the boss
needs. This command measures both on a seeded sample of your own long tool outputs (a loopback model by default; a
hosted one only with --hosted-approved, a key variable and a spend cap), after a preview you confirm.

For each sample the helper gets the command line and its output and is asked for a short report. Onism records only
numbers: the output's and the report's token counts, and how many of the output's key facts the report kept. Key facts
are found without a model: lines that report an error or a failure, file paths, and counts such as "3 failed". A fact
is kept when its text appears in the report. The file `helper.json` holds no text; `onism analyze --helper-check FILE`
then uses the measured report size instead of the assumed one.
"""
import json
import os
import random
import re
import statistics
import tempfile
from pathlib import Path

from . import advisor_hardware as hardware
from . import sessions
from . import advisor_validate as V
from .errors import ConfigError, ReplayError

KIND = "onism-helper-check"
VERSION = 1
MIN_OUTPUT = 2_000            # tokens, as in the plan: shorter outputs are not handed off
CHARS_PER_TOKEN = 4           # to size an output from its text when the logs give no count for it
PROMPT = ("You are a helper for a coding agent. The agent ran the command below. Read its output and report back in a few "
          "lines what the agent needs to decide its next step: errors and failures with their messages, file names, "
          "counts and results. Leave out everything else.")
FACT_LINE = re.compile(r"(?i)\b(error|errors|failed|failure|fail|exception|traceback|denied|not found|fatal|warning)\b")
EXTENSIONS = ("py", "js", "ts", "tsx", "jsx", "json", "jsonl", "md", "txt", "yml", "yaml", "toml", "cfg", "ini", "csv", "html",
              "css", "go", "rs", "java", "kt", "c", "h", "cpp", "hpp", "rb", "php", "sh", "sql", "lock", "log", "xml", "swift")
PATH = re.compile(r"(?<![\w/.-])(?:\.{0,2}/)?(?:[\w-]+/)*[\w-]+\.(?:" + "|".join(EXTENSIONS) + r")(?::\d+)?(?![\w/.(])")
READS = re.compile(r'^(?:Read|Grep|Glob)\b|"command":\s*"\s*(?:cat|sed|head|tail|less|grep|rg|nl|awk|find|ls|tree|wc)\b')
COUNT = re.compile(r"(?i)\b\d[\d,]*\s+(?:passed|failed|errors?|warnings?|skipped|tests?|files?|changed|insertions?|deletions?)\b")


def facts(text):
    """The key facts of a tool output, as lowercase strings a faithful report repeats: paths, counts, error lines."""
    found = {m.group(0).lower() for m in PATH.finditer(text)}
    found |= {m.group(0).lower() for m in COUNT.finditer(text)}
    for line in text.splitlines():
        if FACT_LINE.search(line):
            words = re.findall(r"[A-Za-z_][\w.]{3,}", line)
            if words:
                found.add(max(words, key=len).lower())   # the line's most specific word stands for it
    return found


def kept(fact_set, report):
    low = report.lower()
    return sum(f in low for f in fact_set)


def long_outputs(calls):
    """(request number, command line, output text, output tokens) for every tool output of MIN_OUTPUT tokens or more."""
    out = []
    for i, c in enumerate(calls):
        if c.masked or len(c.messages) < 2:
            continue
        (r1, prev), (r2, last) = c.messages[-2], c.messages[-1]
        if r2 != "user" or not last.startswith(sessions.TOOL_RESULT) or r1 != "assistant":
            continue
        command = next((x for x in prev.splitlines() if x.startswith(sessions.TOOL_CALL)), None)
        text = last[len(sessions.TOOL_RESULT):]
        tokens = len(text) // CHARS_PER_TOKEN
        if command and tokens >= MIN_OUTPUT:
            out.append((i, command[len(sessions.TOOL_CALL):], text, tokens))
    return out


def register(sub):
    h = sub.add_parser("check-helper", help="OPT-IN: measure a helper's reports on a sample of your own long tool outputs")
    h.add_argument("paths", nargs="+", type=Path, help="agent session files or folders (raw logs, not a ledger: it needs the text)")
    h.add_argument("--helper", required=True, help="the model name to send to the endpoint")
    h.add_argument("--catalog-id", help="the catalog id that prices a hosted helper (default: the helper name)")
    h.add_argument("--base-url", default=V.DEFAULT_URL, help=f"endpoint, default {V.DEFAULT_URL}; anything not loopback is hosted")
    h.add_argument("--api", choices=("ollama", "openai", "messages"), default="ollama")
    h.add_argument("--api-key-env", help="NAME of the one environment variable that holds the key")
    h.add_argument("--hosted-approved", action="store_true", help="allow a non-loopback endpoint; needs --max-usd")
    h.add_argument("--max-usd", type=float, help="spend cap for a hosted helper")
    h.add_argument("--sample", type=int, default=20, help="tool outputs to send (default 20)")
    h.add_argument("--max-input-tokens", type=int, default=30_000, help="longest output sent (default 30,000 tokens)")
    h.add_argument("--max-tokens", type=int, default=600, help="report length allowed (default 600 tokens)")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--timeout", type=float, default=120)
    h.add_argument("--retries", type=int, default=1)
    h.add_argument("--simulated", action="store_true", help="mark the result as coming from a test double (tests only)")
    h.add_argument("--yes", action="store_true")
    h.add_argument("--dry-run", action="store_true", help="print the preview and stop")
    h.add_argument("--out", type=Path, help="new directory for helper.json")
    h.set_defaults(func=run)


def run(a):
    if not 1 <= a.sample <= 200 or not 100 <= a.max_tokens <= 4000 or not MIN_OUTPUT <= a.max_input_tokens <= 200_000:
        raise ConfigError("--sample 1 to 200, --max-tokens 100 to 4000, --max-input-tokens 2000 to 200000")
    target = V.endpoint(a.base_url, a.hosted_approved)
    key, entry = None, None
    if not target["local"]:
        if a.max_usd is None or not 0 < a.max_usd <= 1e6:
            raise ConfigError("A hosted helper needs a spend cap: --max-usd AMOUNT")
        if not a.api_key_env or not os.environ.get(a.api_key_env):
            raise ConfigError("A hosted helper needs --api-key-env NAME, a set environment variable that holds its key")
        key = os.environ[a.api_key_env]
        catalog = V._catalog()
        ident = hardware.canonical(a.catalog_id or a.helper)
        entry = catalog.get(ident) or catalog.get(hardware.resolve(ident, hardware.index_of(catalog)) or "")
        if not entry or entry.get("input") is None or entry.get("output") is None:
            raise ConfigError("The helper has no listed price, so its cost is unknown and nothing will be sent. Pass --catalog-id.")
    elif a.api_key_env:
        key = os.environ.get(a.api_key_env) or None
    calls, _ = V.read_history(a.paths)
    pool = [x for x in long_outputs(calls) if x[3] <= a.max_input_tokens]
    if not pool:
        raise ConfigError(f"No tool output of {MIN_OUTPUT:,} tokens or more with its text in these logs. A ledger keeps no text: "
                          "point check-helper at the session files themselves.")
    sample = sorted(random.Random(a.seed).sample(pool, min(a.sample, len(pool))))
    tin = sum(x[3] + 200 for x in sample)
    cost = None
    if entry:
        cost = (tin * entry["input"] + len(sample) * a.max_tokens * entry["output"]) / 1e6 * (a.retries + 1)
    print("HELPER CHECK PREVIEW (nothing has been sent yet)\n")
    print(f"Helper: {a.helper} at {target['label']} ({'loopback, stays on this machine' if target['local'] else 'HOSTED, leaves this machine'}), api {a.api}")
    print(f"Sample: {len(sample)} of {len(pool):,} long tool outputs, about {tin:,} input tokens, up to {a.max_tokens} tokens per report")
    print("What is sent: for each sample, a fixed instruction, the command line and the command's output exactly as in your logs.")
    print("Cost: no per-token charge, your own hardware." if cost is None else
          f"Cost: worst case ${cost:.4f} at list prices; your cap is ${a.max_usd:.4f}.")
    for i, command, _, tokens in sample[:V.LIST_LIMIT]:
        print(f"  request {i + 1}  {tokens:,} tokens  {command.split(' ')[0]}")
    if cost is not None and cost > a.max_usd:
        raise ConfigError(f"Worst-case cost ${cost:.4f} exceeds --max-usd {a.max_usd:g}. Nothing was sent.")
    if not V.confirm(a):
        return 0 if a.dry_run else 2
    client = V.Client(target, a.api, key, a.timeout, a.retries)
    rows, spent, errors, timed = [], 0., 0, []
    for i, command, text, tokens in sample:
        messages = [dict(role="system", content=PROMPT), dict(role="user", content=f"Command: {command}\n\nOutput:\n{text}")]
        t0 = V._clock()
        try:
            reply = client.complete(a.helper, messages, 0, a.max_tokens)
        except ReplayError:
            errors += 1
            continue
        seconds = V._clock() - t0
        report = V.strip_reasoning(str(reply))
        size = (reply.usage or {}).get("output_tokens") if isinstance(reply.usage, dict) else None
        if size is not None and seconds > 0:
            timed.append((size, seconds))   # only counts the server reported: an estimated size is no measurement of speed
        size = size or max(1, len(report) // CHARS_PER_TOKEN)
        found = facts(text)
        rows.append(dict(request=i + 1, kind="file read" if READS.search(command) else "command run", output_tokens=tokens,
                         report_tokens=size, cut_off=size >= a.max_tokens, facts=len(found), kept=kept(found, report)))
        if entry:
            spent += (tokens * entry["input"] + size * entry["output"]) / 1e6
    if not rows:
        raise ConfigError("No report came back. Check that the helper runs at the endpoint.")
    ratios = [r["report_tokens"] / r["output_tokens"] for r in rows]
    with_facts = [r for r in rows if r["facts"]]
    doc = dict(kind=KIND, version=VERSION, helper=a.helper, destination=target["label"], local=target["local"],
               simulated=bool(a.simulated or client.simulated), samples=len(rows), errors=errors, seed=a.seed,
               report_share=dict(median=round(statistics.median(ratios), 4), p90=round(sorted(ratios)[int(0.9 * (len(ratios) - 1))], 4)),
               facts_kept=round(sum(r["kept"] for r in with_facts) / max(1, sum(r["facts"] for r in with_facts)), 4) if with_facts else None,
               cut_off=sum(r["cut_off"] for r in rows), by_kind=_by_kind(rows), cost_usd=round(spent, 4) if entry else None,
               **({"speed": V.speed_of(timed)} if V.speed_of(timed) else {}), rows=rows)
    out = a.out or Path(tempfile.mkdtemp(prefix="onism-helper-", dir="."))
    if a.out:
        out.mkdir(mode=0o700, parents=True)
    V._write_private(out / "helper.json", json.dumps(doc, indent=1) + "\n")
    print(f"\nMeasured on {len(rows)} of your outputs: reports were {doc['report_share']['median']:.0%} of the output "
          f"(90th percentile {doc['report_share']['p90']:.0%})"
          + (f" and kept {doc['facts_kept']:.0%} of the errors, file names and counts" if doc["facts_kept"] is not None else "") + ".")
    for kind, k in doc["by_kind"].items():
        print(f"  {kind}s: {k['samples']}, reports {k['report_share']:.0%} of the output"
              + (f", kept {k['facts_kept']:.0%} of the key facts" if k["facts_kept"] is not None else ""))
    if doc.get("speed"):
        sp = doc["speed"]
        print(f"Speed: {sp['output_tokens_per_second']:,.1f} output tokens a second over {sp['speed_calls']} calls, end to end, "
              "prompt reading included.")
    if doc["cut_off"]:
        print(f"{doc['cut_off']} report(s) reached the {a.max_tokens}-token limit and were cut off; raise --max-tokens to let them finish.")
    if errors:
        print(f"{errors} request(s) failed and are not counted.")
    if entry:
        print(f"Estimated spend ${spent:.4f} (cap ${a.max_usd:g}).")
    print(f"Wrote {out / 'helper.json'} (numbers only). Use it: onism analyze PATHS --helper-check {out / 'helper.json'}")
    return 0


def _by_kind(rows):
    out = {}
    for kind in ("command run", "file read"):
        group = [r for r in rows if r["kind"] == kind]
        if not group:
            continue
        facts_n = sum(r["facts"] for r in group)
        out[kind] = dict(samples=len(group), report_share=round(statistics.median(r["report_tokens"] / r["output_tokens"] for r in group), 4),
                         facts_kept=round(sum(r["kept"] for r in group) / facts_n, 4) if facts_n else None)
    return out


def load(path):
    """A helper.json written by run(), checked. Simulated files are refused: they are fixtures, not measurements."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read the helper check {path}") from exc
    if not isinstance(doc, dict) or doc.get("kind") != KIND or doc.get("version") != VERSION:
        raise ConfigError(f"{path} is not a helper check written by onism check-helper")
    share = doc.get("report_share") or {}
    if not all(isinstance(share.get(k), (int, float)) and 0 < share[k] < 1 for k in ("median", "p90")):
        raise ConfigError(f"{path} has no valid report sizes")
    speed = doc.get("speed")
    if speed is not None and not (isinstance(speed, dict) and type(speed.get("output_tokens_per_second")) in (int, float)
                                  and speed["output_tokens_per_second"] > 0 and type(speed.get("speed_calls")) is int
                                  and speed["speed_calls"] > 0):
        doc.pop("speed")   # an edited speed is dropped; it never decides anything
    return doc
