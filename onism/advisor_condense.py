"""Opt-in: put a helper between your agent and its long command outputs. `onism condense` and `onism setup-helper`.

`onism analyze` can answer "hybrid": keep the paid model as the boss, and hand long tool outputs to a cheaper helper that
passes back a short report. These two commands make that answer something to act on.

`onism condense -- COMMAND` runs one command for the agent. An output under the hand-off size (2,000 tokens, the bar the
plan uses) is printed unchanged. A longer one is saved to a private file, sent to the helper with the same instruction
`onism check-helper` measures, and the agent gets the helper's report, the lines the report left out that look like
errors, the file's path (so the agent can still read the whole output) and the command's own exit code. If the helper
cannot be reached, the full output is printed: a failed hand-off never hides an output.

Nothing leaves the machine unless the endpoint is loopback or you pass --hosted-approved, a key variable and a per-call
spend cap; an output that looks like it holds a credential is never sent to a hosted helper.

`onism setup-helper --helper MODEL` prints the steps for one helper: pull it, measure it on your own long outputs, try it
on one command, and the rule to add to your agent's instructions. It reads and writes no file.
"""
import os
import shlex
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from . import advisor_hardware as hardware
from . import advisor_validate as V
from .advisor_bars import KEEP_MIN
from .advisor_helper import CHARS_PER_TOKEN, FACT_LINE, MIN_OUTPUT, PROMPT
from .errors import ConfigError, ReplayError
from .sensitive import find_secrets

MISSED_LIMIT = 12          # error lines the report left out, repeated verbatim after it at most
HEAD_SHARE = 0.25          # of a cut output, the share kept from its start; the rest from its end, where results usually are
OUTPUTS = "onism-outputs"  # the folder, in the system's temporary folder, that keeps full outputs unless --outputs says where


# ---- onism condense ---------------------------------------------------------------------------------------------


def run_command(argv, timeout):
    """(output text, exit code) of `argv`, standard error merged into standard output as an agent sees them. A single
    argument is a shell command line, so pipes and redirections work; several are run as they are, without a shell."""
    shell = len(argv) == 1
    try:
        done = subprocess.run(argv[0] if shell else argv, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=timeout)
    except FileNotFoundError:
        return f"onism condense: command not found: {argv[0]}\n", 127
    except subprocess.TimeoutExpired as exc:
        text = (exc.output or b"").decode("utf-8", errors="replace")
        return text + f"\nonism condense: the command ran past {timeout:g} seconds and was stopped.\n", 124
    code = done.returncode if done.returncode >= 0 else 128 - done.returncode   # killed by a signal: the shell's 128 + N
    return done.stdout.decode("utf-8", errors="replace"), code


def cut(text, max_tokens):
    """`text` cut to about `max_tokens`: its start and, mostly, its end, with a line saying how much was left out."""
    limit = max_tokens * CHARS_PER_TOKEN
    if len(text) <= limit:
        return text, 0
    head, tail = int(limit * HEAD_SHARE), limit - int(limit * HEAD_SHARE)
    head_text = text[:head].rsplit("\n", 1)[0]
    tail_text = text[-tail:].split("\n", 1)[-1]
    left = text[len(head_text):len(text) - len(tail_text)]
    lines = left.count("\n")
    return f"{head_text}\n[... {lines:,} lines left out here ...]\n{tail_text}", lines


def missed_lines(text, report):
    """The output's lines that look like errors or failures and whose text the report does not repeat, in order, without
    repeats. The helper's report may summarize; these are what the boss most often needs word for word."""
    low, out, seen = report.lower(), [], set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line in seen or not FACT_LINE.search(line):
            continue
        seen.add(line)
        if line.lower() not in low:
            out.append(line[:300])
    return out


def save(folder, command, text):
    """Write the full output to a new private file in `folder` and return its path."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    first = (command.split() or ["output"])[0]
    word = "".join(ch if ch.isalnum() else "-" for ch in Path(first).name)[:24]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1000):
        path = folder / f"{stamp}-{os.getpid()}-{n}-{word or 'output'}.txt"
        try:
            V._write_private(path, text)
            return path
        except FileExistsError:
            continue
    raise ConfigError(f"Could not create a new file in {folder}")


def _hosted(a, target):
    """The key and the catalog entry a hosted helper needs, or a ConfigError that says what is missing."""
    if a.max_usd is None or not 0 < a.max_usd <= 100:
        raise ConfigError("A hosted helper needs a spend cap for each call: --max-usd AMOUNT (at most 100)")
    if not a.api_key_env or not os.environ.get(a.api_key_env):
        raise ConfigError("A hosted helper needs --api-key-env NAME, a set environment variable that holds its key")
    catalog = V._catalog()
    ident = hardware.canonical(a.catalog_id or a.helper)
    entry = catalog.get(ident) or catalog.get(hardware.resolve(ident, hardware.index_of(catalog)) or "")
    if not entry or entry.get("input") is None or entry.get("output") is None:
        raise ConfigError("The helper has no listed price, so a call's cost is unknown and nothing will be sent. Pass --catalog-id.")
    return os.environ[a.api_key_env], entry


def condense(a, out=None):
    """Run the command, then print its output or, for a long one, the helper's report. Returns the command's exit code."""
    out = out or sys.stdout
    argv = list(a.cmd)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise ConfigError("Name the command after --, for example: onism condense --helper MODEL -- pytest -q")
    if not 500 <= a.min_tokens <= 200_000 or not 100 <= a.max_tokens <= 4000 or not 2000 <= a.max_input_tokens <= 200_000:
        raise ConfigError("--min-tokens 500 to 200000, --max-tokens 100 to 4000, --max-input-tokens 2000 to 200000")
    target = V.endpoint(a.base_url, a.hosted_approved)   # checked before the command runs: a bad setup fails at once
    key, entry = (None, None)
    if not target["local"]:
        key, entry = _hosted(a, target)
    elif a.api_key_env:
        key = os.environ.get(a.api_key_env) or None
    command = argv[0] if len(argv) == 1 else shlex.join(argv)
    text, code = run_command(argv, a.command_timeout)
    tokens = len(text) // CHARS_PER_TOKEN
    if tokens < a.min_tokens:
        out.write(text)
        return code
    folder = a.outputs or Path(tempfile.gettempdir()) / OUTPUTS
    path = save(folder, command, text)
    lines = text.count("\n") + (not text.endswith("\n"))

    def whole(why):
        out.write(text if text.endswith("\n") else text + "\n")
        out.write(f"[onism condense: {why}, so the full output is above (about {tokens:,} tokens). "
                  f"Also saved in {path}. Exit code {code}.]\n")
        return code

    if not target["local"] and find_secrets(text):
        return whole("the output looks like it holds a credential and the helper is hosted, so it was not sent")
    sent, left_out = cut(text, a.max_input_tokens)
    if entry:
        worst = ((len(sent) // CHARS_PER_TOKEN + 300) * entry["input"] + a.max_tokens * entry["output"]) / 1e6
        if worst > a.max_usd:
            return whole(f"a call could cost up to ${worst:.4f}, over the --max-usd {a.max_usd:g} cap")
    client = V.Client(target, a.api, key, a.timeout, a.retries)
    messages = [dict(role="system", content=PROMPT), dict(role="user", content=f"Command: {command}\n\nOutput:\n{sent}")]
    try:
        report = V.strip_reasoning(str(client.complete(a.helper, messages, 0, a.max_tokens))).strip()
    except ReplayError as exc:
        return whole(f"the helper did not answer ({exc})")
    if not report:
        return whole("the helper's report was empty")
    out.write(report + "\n")
    missed = missed_lines(text, report)
    if missed:
        out.write("\nLines the report did not repeat that look like errors" + (f" (first {MISSED_LIMIT} of {len(missed)})"
                                                                              if len(missed) > MISSED_LIMIT else "") + ":\n")
        out.writelines(f"  {x}\n" for x in missed[:MISSED_LIMIT])
    out.write(f"\n[onism condense: {a.helper} summarized {lines:,} lines (about {tokens:,} tokens)"
              + (f", of which it saw the start and the end ({left_out:,} lines in between left out)" if left_out else "")
              + f". Full output: {path}. Exit code {code}.]\n")
    return code


# ---- onism setup-helper ------------------------------------------------------------------------------------------


def rule(prefix, min_tokens):
    """The text to add to the agent's instructions file, for a helper reached with `prefix`."""
    paragraphs = [
        "When a command may print a lot (test suites, builds, linters, installs, logs, large diffs), run it through the "
        "output helper instead of directly:",
        f"    {prefix} -- COMMAND",
        "For example, end it with -- pytest -q, or quote a command that uses pipes or redirections:",
        "    -- \"make 2>&1 | tail -n 200\"",
        f"Outputs under about {min_tokens:,} tokens come back unchanged. A longer one comes back as a short report, then any "
        "error lines the report did not repeat, then the path of a file with the full output; the command's exit code is "
        "kept. When the report is not enough to decide the next step, read the part of that file you need instead of "
        "running the command again.",
        "Read source files directly, not through the helper: you need code you are about to edit word for word."]
    lines = ["## Long command outputs", ""]
    for x in paragraphs:
        lines += ([x] if x.startswith("    ") else textwrap.wrap(x, width=100, break_on_hyphens=False, break_long_words=False)) + [""]
    return "\n".join(lines)


def setup(a, out=None):
    out = out or sys.stdout
    url = a.base_url
    if a.hosted and url == V.DEFAULT_URL:
        url = None   # a paid helper's address is the provider's: the commands name a placeholder for it
    target = V.endpoint(url, True) if url else None
    hosted = a.hosted or not target["local"]
    api = "openai" if hosted and a.api == "ollama" else a.api
    helper = shlex.quote(a.helper)
    flags = "" if url == V.DEFAULT_URL else f" --base-url {shlex.quote(url) if url else 'PROVIDER_URL'}"
    flags += "" if api == "ollama" else f" --api {api}"
    key = a.api_key_env or "HELPER_API_KEY"
    if hosted:
        flags += f" --hosted-approved --api-key-env {key}" + (f" --catalog-id {shlex.quote(a.catalog_id)}" if a.catalog_id else "")
    prefix = f"onism condense --helper {helper}{flags}" + (" --max-usd 0.05" if hosted else "")
    logs = a.logs or "SESSION_LOGS"
    w = out.write
    w(f"SET UP {a.helper} AS YOUR AGENT'S HELPER\n\n")
    w("Your paid model stays the boss: it plans, decides and edits. The helper reads long command outputs and hands the\n"
      "boss a short report, so the boss stops re-reading thousands of tokens on every later step.\n\n")
    if hosted:
        where = target["host"] if target else "your provider"
        text = ("1. Point the commands at the helper and give them its key" + ("" if target else
                ": replace PROVIDER_URL with your provider's API address (its OpenAI-compatible base URL, or use --api messages)")
                + f". Put the key in an environment variable the agent's shell can read, {key}. Every hand-off is a paid call "
                f"to {where}; --max-usd caps each one.")
        w("\n".join(textwrap.wrap(text, width=110, subsequent_indent="   ", break_long_words=False)) + "\n\n")
    elif api == "ollama":
        w(f"1. Get the helper. It runs on this computer and sends nothing elsewhere:\n      ollama pull {helper}\n\n")
    else:
        w(f"1. Start the helper on your local server at {url}.\n\n")
    w(f"2. Measure it on your own long outputs before relying on it. It shows a preview first:\n"
      f"      onism check-helper {logs} --helper {helper}{flags}{' --max-usd 1' if hosted else ''} --out helper\n"
      f"      onism analyze {logs} --helper-check helper/helper.json\n"
      f"   Go on only if its reports keep at least {KEEP_MIN:.0%} of the key facts (errors, file names, counts).\n\n")
    w(f"3. Try it on one command you run often:\n      {prefix} -- pytest -q\n\n")
    w("4. Add this to your agent's instructions (AGENTS.md, or the rules file your agent reads):\n\n")
    w("".join(f"      {x}".rstrip() + "\n" for x in rule(prefix, a.min_tokens).splitlines()))
    w("\n5. After a week, run onism analyze again: hand-offs show up as shorter tool outputs in your logs. If the boss often\n"
      "   reads the saved full outputs, the helper leaves out what it needs: try a larger helper, or remove the rule.\n")
    return 0


# ---- command line ------------------------------------------------------------------------------------------------


def _endpoint_args(p):
    p.add_argument("--helper", required=True, help="the model name to send to the endpoint, e.g. an ollama tag")
    p.add_argument("--base-url", default=V.DEFAULT_URL, help=f"endpoint, default {V.DEFAULT_URL}; anything not loopback is hosted")
    p.add_argument("--api", choices=("ollama", "openai", "messages"), default="ollama")
    p.add_argument("--api-key-env", help="NAME of the one environment variable that holds the key")
    p.add_argument("--catalog-id", help="the catalog id that prices a hosted helper (default: the helper name)")
    p.add_argument("--min-tokens", type=int, default=MIN_OUTPUT,
                   help=f"outputs shorter than this many tokens are printed unchanged (default {MIN_OUTPUT:,}, the plan's bar)")


def register(sub):
    c = sub.add_parser("condense", help="run a command for an agent; hand a long output to a helper and print its short report",
                       description="Run COMMAND. A short output is printed unchanged; a long one is saved to a file and the "
                                   "helper's short report is printed instead, with error lines it left out, the file's path "
                                   "and the command's exit code.",
                       usage="onism condense --helper MODEL [options] -- COMMAND [ARGS...]")
    _endpoint_args(c)
    c.add_argument("--hosted-approved", action="store_true", help="allow a non-loopback endpoint; needs --max-usd")
    c.add_argument("--max-usd", type=float, help="spend cap for each call to a hosted helper")
    c.add_argument("--max-tokens", type=int, default=600, help="report length allowed (default 600 tokens)")
    c.add_argument("--max-input-tokens", type=int, default=30_000,
                   help="longest output sent; a longer one is sent as its start and end (default 30,000 tokens)")
    c.add_argument("--outputs", type=Path, help=f"folder for full outputs (default: {OUTPUTS} in the system's temporary folder)")
    c.add_argument("--timeout", type=float, default=120, help="seconds to wait for the helper (default 120)")
    c.add_argument("--retries", type=int, default=1)
    c.add_argument("--command-timeout", type=float, default=None, help="stop the command after this many seconds")
    c.add_argument("cmd", nargs="+", metavar="COMMAND", help="the command, after --; one quoted argument runs in the shell")
    c.set_defaults(func=condense)
    s = sub.add_parser("setup-helper", help="print the steps to give your agent a helper for long command outputs",
                       description="Print how to pull, measure, try and wire up one helper. Reads and writes no file.")
    _endpoint_args(s)
    s.add_argument("--hosted", action="store_true", help="the helper is a paid model at your provider: the commands name "
                   "a placeholder for its address unless --base-url gives it")
    s.add_argument("--logs", help="your agent session folder, filled into the measuring command (default: a placeholder)")
    s.set_defaults(func=setup)
