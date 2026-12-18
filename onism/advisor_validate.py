"""Opt-in quality validation: will a candidate model be good enough for MY requests?

`onism analyze` never calls a model. This module is the one place that does, and only when you run
`onism check-quality` and confirm a preview that lists exactly what is sent where. It

1. groups your history into workflows by repetition and structure (identical normalized templates first, then
   similar-wording clusters, and weak task labels only as a last resort) and ranks them by spend,
2. draws a seeded, length-stratified sample of each top workflow,
3. replays the sampled requests on one candidate (a loopback server by default; a hosted endpoint only with
   `--hosted-approved` and a spend cap),
4. scores each reply with deterministic checks (JSON equality, short exact match, a regular expression you give, or a
   command you give and that is run without a shell), and writes a spot-check sheet for a person,
5. stores only counts, request numbers and booleans (never prompt or output text) in a validation file that
   `onism analyze --validation FILE` turns into MEASURED evidence for the optimizer.
"""
import csv
import hashlib
import io
import ipaddress
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from . import advisor_catalog, advisor_sources, advisor_tasks, config
from . import advisor_hardware as hardware
from . import portfolio
from .backends import Reply, replayed_messages, reported_usage
from .errors import ConfigError, ReplayError
from .grade import grade, normalize_spec
from .stats import cp_lower, cp_upper
from .advisor_policy import _route_ok as policy_route_ok

KIND = "onism-validation"
VERSION = 1
MIN_GROUP = 5          # requests a template or cluster needs before it is a workflow
MIN_HUMAN = 10         # human verdicts before they replace the deterministic count as the evidence
MAX_REPLY = 2 << 20    # bytes read from one reply
MAX_CELL = 4000        # characters of one cell in the spot-check sheet
MAX_ERRORS_IN_ROW = 5  # a dead server stops the run
SHORT_REFERENCE = 200  # characters; longer references are not scored by exact match
LIST_LIMIT = 300       # requests itemised in the preview
DEFAULT_URL = "http://localhost:11434"
MESSAGES_VERSION_HEADER = "an" + "thropic-version"   # the Messages API names its version header after its vendor
MESSAGES_VERSION = "2023-06-01"
_sleep = time.sleep    # replaced in tests
_clock = time.monotonic

WORKLOAD_NOTE = ("The sample is a seeded draw from your own history, so a result describes those request types and nothing else. "
                 "A small sample gives a wide interval; the lower bound is what the advisor uses.")
EXACT_NOTE = ("Exact and JSON-equality checks are strict: a correct answer worded differently counts as a failure, so these counts are "
              "conservative for free text. Review the spot-check sheet before treating a low count as final.")
LOGGED_NOTE = ("The reference is the output your history logged, not a verified answer: agreement measures similarity to what you "
               "received, not correctness.")

LENGTH_BUCKETS = ((500, "short"), (4000, "medium"))


def _bucket(tokens):
    for limit, name in LENGTH_BUCKETS:
        if tokens < limit:
            return name
    return "long"



# ---- endpoint and safety -----------------------------------------------------------------------------------------


def is_loopback(host):
    """True only for the literal name localhost or an address in a loopback range. Other names are never resolved."""
    if not isinstance(host, str) or not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def endpoint(url, hosted_approved):
    """The parsed destination. A loopback host is a local route. Anything else is a hosted route and needs approval and https."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise ConfigError("--base-url is not a valid URL") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ConfigError("--base-url needs http(s)://host[:port][/path] with no credentials, query or fragment")
    local = is_loopback(parts.hostname)
    if not local:
        if not hosted_approved:
            raise ConfigError(f"{parts.hostname} is not a loopback address, so your requests would leave this machine. "
                              "Onism sends nothing off-machine unless you pass --hosted-approved and a spend cap --max-usd.")
        if parts.scheme != "https":
            raise ConfigError("A hosted endpoint must use https")
    return dict(scheme=parts.scheme, host=parts.hostname, port=port or (443 if parts.scheme == "https" else 80),
                path=parts.path.rstrip("/"), local=local, label=f"{parts.hostname}:{port or (443 if parts.scheme == 'https' else 80)}")


class Client:
    """One POST per call to the user's endpoint over http.client: no proxy lookup, no redirects, bounded replies."""

    def __init__(self, target, api, key, timeout, retries, wait=0.5):
        self.t, self.api, self.key, self.timeout, self.retries, self.wait = target, api, key, timeout, retries, wait
        self.simulated = False  # set when the server says it is a test double (header X-Onism-Simulated)
        self.grammar = None  # a GBNF grammar sent as the `grammar` field of an OpenAI-style request (llama.cpp servers)

    def _post(self, path, payload):
        import http.client
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "onism-validate"}
        if self.key and self.api == "messages":
            headers["x-api-key"] = self.key
        elif self.key:
            headers["Authorization"] = "Bearer " + self.key
        if self.api == "messages":
            headers[MESSAGES_VERSION_HEADER] = MESSAGES_VERSION
        last = None
        for attempt in range(self.retries + 1):
            cls = http.client.HTTPSConnection if self.t["scheme"] == "https" else http.client.HTTPConnection
            conn = cls(self.t["host"], self.t["port"], timeout=self.timeout)
            try:
                conn.request("POST", self.t["path"] + path, body, headers)
                resp = conn.getresponse()
                if resp.getheader("X-Onism-Simulated") == "1":
                    self.simulated = True
                data = resp.read(MAX_REPLY + 1)
                if len(data) > MAX_REPLY:
                    raise ReplayError("the model server's reply is larger than the 2 MiB limit")
                if resp.status == 429 or 500 <= resp.status <= 599:
                    last = ReplayError(f"HTTP {resp.status} from the model server")
                elif resp.status != 200:
                    raise ReplayError(f"HTTP {resp.status} from the model server")
                else:
                    try:
                        return json.loads(data)
                    except ValueError as exc:
                        raise ReplayError("the model server's reply is not valid JSON") from exc
            except (OSError, http.client.HTTPException) as exc:
                last = ReplayError(f"model call failed: {type(exc).__name__}")
            finally:
                conn.close()
            if attempt < self.retries:
                _sleep(min(self.wait * 2 ** attempt, 10))
        raise last

    def complete(self, model, messages, temperature, max_tokens):
        if self.api == "ollama":
            reply = self._post("/api/chat", dict(model=model, messages=messages, stream=False,
                                                 options=dict(temperature=temperature, num_predict=max_tokens)))
            text = (reply.get("message") or {}).get("content") if isinstance(reply, dict) else None
            usage = reported_usage(reply.get("prompt_eval_count"), reply.get("eval_count"), None) if isinstance(reply, dict) else None
        elif self.api == "messages":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            turns = [m for m in messages if m["role"] != "system"]
            payload = dict(model=model, messages=turns, max_tokens=max_tokens)   # newer models refuse a temperature
            if system:
                payload["system"] = system
            reply = self._post("/messages", payload)
            try:
                text = "".join(b.get("text", "") for b in reply["content"] if isinstance(b, dict) and b.get("type") == "text")
            except (KeyError, TypeError) as exc:
                raise ReplayError("the model server's reply has no content blocks") from exc
            u = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
            usage = reported_usage(u.get("input_tokens"), u.get("output_tokens"), None)
        else:
            payload = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=False)
            if self.grammar:
                payload["grammar"] = self.grammar
            reply = self._post("/chat/completions", payload)
            try:
                text = reply["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ReplayError("the model server's reply has no choices[0].message.content") from exc
            u = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
            usage = reported_usage(u.get("prompt_tokens"), u.get("completion_tokens"), None)
        if not isinstance(text, str) or not text.strip():
            raise ReplayError("the model server's reply is empty or not text")
        return Reply(text, usage)


class _JudgeBackend:
    """The repository's Judge asks `backend.complete(model, call, temperature, max_tokens)`."""

    def __init__(self, client):
        self.client = client

    def complete(self, model, call, temperature, max_tokens):
        return self.client.complete(model, replayed_messages(call), temperature, max_tokens)


# ---- reading the history and choosing what to send ---------------------------------------------------------------


def _catalog():
    try:
        snapshot = advisor_catalog.load()
    except ConfigError:
        snapshot = None
    return {**(hardware.extended(snapshot) if snapshot else {}), **hardware.MODELS}


def _call_price(call, catalog, index):
    key = hardware.canonical(call.model)
    key = key if key in catalog else hardware.resolve(key, index) or key
    return portfolio.price(call, catalog.get(key), True)


def read_history(paths):
    calls, stats = advisor_sources.read(paths)
    sessions = stats.pop("_sessions")
    rows, _ = advisor_tasks.analyze(calls, sessions)
    return calls, rows


def _eligible(call, row, max_input):
    return bool(not call.masked and call.output and call.output.strip() and call.accepted is not False and not row["sensitive"]
                and not row["tool_context"] and call.input_tokens <= max_input and call.prompt.strip())


def group_workflows(calls, rows, catalog):
    """Candidate workflows: identical normalized templates (at least MIN_GROUP requests), then similar-wording clusters of
    requests no template took, then task labels for the rest. Ranked by list-price spend, then tokens."""
    index = hardware.index_of(catalog)
    templates = {}
    for i, (call, row) in enumerate(zip(calls, rows)):
        templates.setdefault(advisor_tasks._template(call, row["task"]), []).append(i)
    taken, groups = set(), []
    for key, members in templates.items():
        if len(members) >= MIN_GROUP:
            groups.append(("identical template", members))
            taken.update(members)
    clusters = defaultdict(list)
    for i, row in enumerate(rows):
        if i not in taken and row.get("cluster") is not None:
            clusters[row["cluster"]].append(i)
    for members in clusters.values():
        if len(members) >= MIN_GROUP:
            groups.append(("similar wording", members))
            taken.update(members)
    labels = defaultdict(list)
    for i, row in enumerate(rows):
        if i not in taken:
            labels[row["task"]].append(i)
    for members in labels.values():
        if len(members) >= MIN_GROUP:
            groups.append(("task label only (weak)", members))
    out = []
    for basis, members in groups:
        prices = [_call_price(calls[i], catalog, index) for i in members]
        known = [p for p in prices if p is not None]
        task = Counter(rows[i]["task"] for i in members).most_common(1)[0][0]
        out.append(dict(basis=basis, members=members, task=task, requests=len(members),
                        spend=math.fsum(known) if known else None, priced=len(known),
                        tokens=sum(calls[i].input_tokens + calls[i].output_tokens for i in members)))
    out.sort(key=lambda g: (-(g["spend"] or 0), -g["tokens"], g["members"][0]))
    return out


def _allocate(strata, n):
    """Seat counts per stratum, proportional to size, largest remainder, one seat each when n allows."""
    total = sum(len(v) for v in strata.values())
    if total <= n:
        return {k: len(v) for k, v in strata.items()}
    seats = {k: min(len(v), int(n * len(v) / total)) for k, v in strata.items()}
    if n >= len(strata):
        seats = {k: max(1, s) for k, s in seats.items()}
    order = sorted(strata, key=lambda k: -(n * len(strata[k]) / total - int(n * len(strata[k]) / total)))
    while sum(seats.values()) < n:
        grew = False
        for k in order:
            if sum(seats.values()) < n and seats[k] < len(strata[k]):
                seats[k] += 1
                grew = True
        if not grew:
            break
    while sum(seats.values()) > n:
        k = max(seats, key=lambda k: seats[k])
        seats[k] -= 1
    return seats


def _rng(seed, label):
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}|{label}".encode()).digest()[:8], "big"))


REASONING = re.compile(r"\A\s*<think>.*?</think>\s*", re.S)


def strip_reasoning(text):
    """The reply without a leading `<think>...</think>` block. Some local servers return a reasoning model's thinking (an empty
    block when thinking is switched off) inside the reply text; it is not part of the answer being checked."""
    return REASONING.sub("", text, count=1)


def choose_method(references, regex, command):
    """The deterministic check this workflow's references allow, as a (name, grader spec) pair, or ('none', None)."""
    if command:
        return "command", None
    if regex:
        return "regex", normalize_spec(dict(type="regex_extract", pattern=regex[0], group=regex[1]))
    parsed = 0
    for ref in references:
        try:
            parsed += isinstance(json.loads(ref), (dict, list))
        except ValueError:
            pass
    if references and parsed >= 0.9 * len(references):
        return "json_equal", normalize_spec("json_equal")
    if references and all(len(r) <= SHORT_REFERENCE and r.count("\n") <= 2 for r in references):
        return "exact", normalize_spec("exact")
    return "none", None


def plan(calls, rows, a):
    """The workflows to validate and the exact requests sampled from each. Nothing is sent here."""
    catalog = _catalog()
    groups = group_workflows(calls, rows, catalog)
    wanted = []
    for g in groups:
        pool = {}
        for i in g["members"]:
            if _eligible(calls[i], rows[i], a.max_input_tokens):
                pool.setdefault(calls[i].messages, i)  # the same conversation twice is one request
        if len(pool) >= MIN_GROUP:
            wanted.append((g, sorted(pool.values())))
        if len(wanted) == a.workflows:
            break
    per = min(a.sample, max(1, a.max_requests // max(1, len(wanted)))) if wanted else 0
    flows, notes = [], []
    if wanted and per < a.sample:
        notes.append(f"The sample is limited to {per} requests per workflow so the total stays within --max-requests {a.max_requests}.")
    for n, (g, pool) in enumerate(wanted, 1):
        wid = f"w{n}"
        strata = defaultdict(list)
        for i in pool:
            strata[_bucket(calls[i].input_tokens or 0)].append(i)
        seats = _allocate(dict(strata), per)
        chosen = []
        for key in sorted(strata):
            chosen += _rng(a.seed, f"{wid}|{key}").sample(strata[key], seats.get(key, 0))
        accepted = [i for i in pool if calls[i].accepted is True]
        pick = set(chosen)
        if len(accepted) >= len(chosen):  # a reference you accepted is better than one you merely received
            strata = defaultdict(list)
            for i in accepted:
                strata[_bucket(calls[i].input_tokens or 0)].append(i)
            seats = _allocate(dict(strata), per)
            pick = set()
            for key in sorted(strata):
                pick.update(_rng(a.seed, f"{wid}|acc|{key}").sample(strata[key], seats.get(key, 0)))
            reference = "accepted outputs"
        else:
            reference = "logged outputs"
        if any(calls[i].truth is not None for i in pick):
            reference = "supplied targets where given, otherwise " + reference
        refs = [calls[i].truth if calls[i].truth is not None else calls[i].output for i in sorted(pick)]
        method, spec = choose_method(refs, a.regex_spec, a.check_argv)
        flows.append(dict(id=wid, basis=g["basis"], task=g["task"], requests_in_history=g["requests"], eligible=len(pool),
                          spend=g["spend"], priced=g["priced"], requests=sorted(pick), reference=reference, method=method,
                          spec=spec, strata={k: len(v) for k, v in sorted(strata.items())}))
    if not flows:
        raise ConfigError(f"No workflow has at least {MIN_GROUP} eligible requests. Requests with sensitive cues, tool context, "
                          f"rejected answers or more than {a.max_input_tokens} input tokens are never sent. Check the paths or lower --max-input-tokens.")
    return flows, notes


# ---- preview and confirmation ------------------------------------------------------------------------------------


def hosted_cost(flows, calls, entry, a):
    """(expected USD, worst-case USD) for the sampled requests on a priced hosted model; refuses unknown prices."""
    if not entry or entry.get("input") is None or entry.get("output") is None:
        raise ConfigError("The catalog has no price for this candidate, so its cost is unknown and nothing will be sent. "
                          "Use a model with a listed price or --catalog-id.")
    cost_in, cost_out = entry["input"] / 1e6, entry["output"] / 1e6
    tries = a.retries + 1
    ids = [i for f in flows for i in f["requests"]]
    tin = sum(calls[i].input_tokens for i in ids)
    expected = tin * cost_in + sum(min(calls[i].output_tokens or a.max_tokens, a.max_tokens) for i in ids) * cost_out
    worst = tries * (tin * cost_in + len(ids) * a.max_tokens * cost_out)
    return expected, worst


def preview(flows, calls, target, a, cost, notes):
    ids = [i for f in flows for i in f["requests"]]
    where = f"{target['label']} ({'loopback, stays on this machine' if target['local'] else 'HOSTED, leaves this machine'})"
    lines = ["VALIDATION PREVIEW (nothing has been sent yet)", "",
             f"Candidate: {a.candidate} at {where}, api {a.api}",
             f"Workflows: {len(flows)}  Requests to send: {len(ids)}  Input tokens: about {sum(calls[i].input_tokens for i in ids):,}",
             f"Limits: {a.timeout:g} s per call, {a.retries} retries, {a.max_tokens} output tokens, {a.max_minutes:g} minutes in total"]
    if getattr(a, "grammar_file", None):
        lines.append(f"Decoding: the reply is limited by a grammar ({Path(a.grammar_file).stat().st_size} bytes, from a file you named); the model cannot answer outside it.")
    if target["local"]:
        lines.append("Cost: no per-token charge. It uses your own hardware.")
    else:
        lines.append(f"Cost: expected up to ${cost[0]:.4f}, worst case ${cost[1]:.4f}; your cap is ${a.max_usd:.4f}. "
                     "Prices are catalog list prices. The run stops before a request that could pass the cap.")
    lines += ["", "What is sent: for each request listed below, its messages (system and conversation text) exactly as in your history,",
              "to the one destination above. Not sent: file paths, request ids, timestamps, other requests, credentials from your",
              "history or your environment" + (f" (only the variable {a.api_key_env} is read, as a bearer token)" if a.api_key_env else "") + "."]
    if a.judge:
        lines.append(f"Judge (--judge-approved): each prompt, reference answer and candidate answer is also sent to {a.judge} at the same loopback endpoint.")
    if a.check_argv:
        lines.append("Command run on this machine without a shell, once per reply, with the reply on standard input: " + shlex.join(a.check_argv))
    lines += ["", "Workflows (ranked by list-price spend in your history):"]
    for f in flows:
        spend = "unpriced" if f["spend"] is None else f"${f['spend']:.4f} at list price" + ("" if f["priced"] == f["requests_in_history"] else f" ({f['priced']} of {f['requests_in_history']} priced)")
        lines.append(f"  {f['id']}  {f['task']}  grouped by {f['basis']}  {f['requests_in_history']} requests in history  {spend}")
        lines.append(f"      sample {len(f['requests'])} of {f['eligible']} eligible, strata by length {f['strata']}, reference {f['reference']}, check {f['method']}")
    lines += ["", "Requests to send (number in your history, input tokens):"]
    shown = 0
    for f in flows:
        for i in f["requests"]:
            if shown < LIST_LIMIT:
                lines.append(f"  {f['id']}  request {i + 1}  {calls[i].input_tokens} tokens  -> {target['label']}")
            shown += 1
    if shown > LIST_LIMIT:
        lines.append(f"  ... and {shown - LIST_LIMIT} more, in the same order as the sheet")
    lines += [""] + [f"Note: {n}" for n in notes]
    return "\n".join(lines)


def confirm(a, ask=None):
    if a.dry_run:
        print("Dry run: nothing was sent.")
        return False
    if a.yes:
        return True
    try:
        answer = (ask or input)("Send exactly this? Type yes to continue, anything else cancels: ")
    except EOFError:
        print("No interactive confirmation was possible. Re-run with --yes to confirm non-interactively.")
        return False
    return answer.strip() == "yes"


# ---- running the replay ------------------------------------------------------------------------------------------


def run_command(argv, text, timeout):
    """True when the user's command exits 0 for this reply. No shell, no inherited environment but PATH, a scratch directory."""
    with tempfile.TemporaryDirectory(prefix="onism-check-") as scratch:
        try:
            done = subprocess.run(argv, input=text.encode("utf-8"), capture_output=True, timeout=timeout, cwd=scratch,
                                  env={"PATH": os.environ.get("PATH", "")}, shell=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReplayError(f"the check command failed to run: {type(exc).__name__}") from exc
    return done.returncode == 0


def score(flow, call, output, a):
    """(passed or None, json_valid) for one reply. None means this check cannot judge it."""
    reference = call.truth if call.truth is not None else call.output
    valid = None
    if flow["method"] == "json_equal":
        try:
            json.loads(output)
            valid = True
        except ValueError:
            valid = False
    if flow["method"] == "none":
        return None, valid
    if flow["method"] == "command":
        return run_command(a.check_argv, output, a.check_timeout), valid
    return grade(flow["spec"], output, reference), valid


def execute(flows, calls, client, a, judge=None, entry=None):
    """Send each sampled request once, in a seeded shuffled order so that stopping early still leaves a random subset.
    Returns (pair records, run facts, kept outputs for the sheet)."""
    order = [(f, i) for f in flows for i in f["requests"]]
    random.Random(a.seed).shuffle(order)
    pairs, kept, spent, errors_in_row = [], {}, 0.0, 0
    facts = dict(complete=True, stopped=None, latencies=defaultdict(list), speed=defaultdict(list), cost_usd=0.0)
    started = _clock()
    try:
        for flow, i in order:
            call = calls[i]
            if _clock() - started > a.max_minutes * 60:
                facts.update(complete=False, stopped="time limit")
                break
            if entry is not None:
                worst = (call.input_tokens * entry["input"] + a.max_tokens * entry["output"]) / 1e6 * (a.retries + 1)
                if spent + worst > a.max_usd:
                    facts.update(complete=False, stopped="spend cap")
                    break
            record = dict(workflow=flow["id"], request=i + 1, det=None, human=None, judge=None, error=False)
            t0 = _clock()
            try:
                reply = client.complete(a.candidate, replayed_messages(call), 0, a.max_tokens)
                seconds = _clock() - t0
                facts["latencies"][flow["id"]].append(seconds * 1000)
                produced = (reply.usage or {}).get("output_tokens")
                if produced is not None and seconds > 0:
                    facts["speed"][flow["id"]].append((produced, seconds))
                if entry is not None:
                    u = reply.usage or {}
                    spent += ((u.get("input_tokens") if u.get("input_tokens") is not None else call.input_tokens) * entry["input"]
                              + (u.get("output_tokens") if u.get("output_tokens") is not None else a.max_tokens) * entry["output"]) / 1e6
                try:
                    text = strip_reasoning(str(reply)) if getattr(a, "strip_reasoning", False) else str(reply)
                    record["det"], valid = score(flow, call, text, a)
                    if valid is not None:
                        record["json_valid"] = valid
                except ReplayError:
                    record["error"] = True  # the reference or the check could not judge it: counted apart, never scored
                if judge is not None and not record["error"]:
                    try:
                        record["judge"] = judge.grade(call, text, call.truth if call.truth is not None else call.output)
                    except ReplayError:
                        pass
                kept[(flow["id"], i + 1)] = strip_reasoning(str(reply)) if getattr(a, "strip_reasoning", False) else str(reply)
                errors_in_row = 0
            except ReplayError:
                record["error"] = True
                errors_in_row += 1
                if entry is not None:
                    spent += (call.input_tokens * entry["input"]) / 1e6  # a failed call may still have been billed
                if errors_in_row >= MAX_ERRORS_IN_ROW:
                    facts.update(complete=False, stopped="repeated errors")
                    pairs.append(record)
                    break
            pairs.append(record)
    except KeyboardInterrupt:
        facts.update(complete=False, stopped="cancelled")
    facts["cost_usd"] = spent
    facts["simulated"] = getattr(client, "simulated", False)
    return pairs, facts, kept


# ---- counts and evidence -----------------------------------------------------------------------------------------


def rate(k, n):
    if not n:
        return dict(k=k, n=n, rate=None, lower=None, upper=None)
    return dict(k=k, n=n, rate=k / n, lower=cp_lower(k, n, .025), upper=cp_upper(k, n, .025))


def _count(pairs, wid, field):
    vals = [p[field] for p in pairs if p["workflow"] == wid and p.get(field) is not None]
    return sum(vals), len(vals)


def summarize(doc):
    """Per-workflow counts with exact two-sided 95% bounds, recomputed from the pair records."""
    out = []
    for w in doc["workflows"]:
        det, hum, jud = (_count(doc["pairs"], w["id"], f) for f in ("det", "human", "judge"))
        mine = [p for p in doc["pairs"] if p["workflow"] == w["id"]]
        valid = [p["json_valid"] for p in mine if "json_valid" in p]
        out.append(dict(w, sent=len(mine), errors=sum(p["error"] for p in mine), deterministic=rate(*det), human=rate(*hum),
                        judge=rate(*jud), json_valid=rate(sum(valid), len(valid)) if valid else None))
    return out


def provenance_of(doc):
    """simulated (a fake or test backend), endpoint (a real model endpoint) or not recorded (an older or edited file)."""
    backend = doc.get("backend")
    kind = backend.get("kind") if isinstance(backend, dict) else None
    return kind if kind in ("simulated", "endpoint") else "not recorded"


SIMULATED_NOTE = "SIMULATED: this file came from a fake backend, not a real model. It is a test fixture and not a measurement."


def outcomes_of(doc):
    """One (task, model, route) count per task from the pair records: a person's verdicts when at least MIN_HUMAN exist for the
    workflow, otherwise the deterministic check. Judge verdicts never count. Counts of a task's workflows are added."""
    cand = doc["candidate"]
    by_task = {}
    for w in summarize(doc):
        for field, name in (("human", "human verdict"), ("deterministic", "deterministic check")):
            c = w[field]
            if c["n"] and (field == "deterministic" or c["n"] >= MIN_HUMAN):
                t = by_task.setdefault(w["task"], dict(successes=0, total=0, bases=set(), workflows=[]))
                t["successes"] += c["k"]
                t["total"] += c["n"]
                t["bases"].add(name)
                t["workflows"].append(w["id"])
                break
    return [dict(task=task, model=cand["model"], route=cand["route"], successes=t["successes"], total=t["total"],
                 basis=" and ".join(sorted(t["bases"])), workflows=t["workflows"], source="validation", served_as=cand["served_as"],
                 provenance=provenance_of(doc))
            for task, t in sorted(by_task.items()) if cand.get("model")]


def speed_of(samples):
    """Output tokens a second over the calls whose server reported its output tokens, measured end to end: the time includes
    reading the prompt, so it is lower than a model's generation speed alone. Empty when no call reported its output."""
    tokens, seconds = sum(t for t, _ in samples), sum(s for _, s in samples)
    if not samples or seconds <= 0:
        return {}
    return dict(output_tokens_per_second=round(tokens / seconds, 2), speed_calls=len(samples))


def build_doc(flows, calls, pairs, facts, a, target, entry, model_id):
    lat = facts["latencies"]
    flows_doc = []
    for f in flows:
        ms = sorted(lat.get(f["id"], []))
        flows_doc.append(dict(id=f["id"], task=f["task"], basis=f["basis"], requests_in_history=f["requests_in_history"], eligible=f["eligible"],
                              sampled=len(f["requests"]), reference=f["reference"], method=f["method"],
                              median_ms=statistics.median(ms) if ms else None, p95_ms=ms[min(len(ms) - 1, math.ceil(.95 * len(ms)) - 1)] if ms else None,
                              **speed_of(facts.get("speed", {}).get(f["id"], ())), spend_usd_list_price=f["spend"]))
    doc = dict(kind=KIND, version=VERSION, created=datetime.now(timezone.utc).date().isoformat(), seed=a.seed,
               candidate=dict(served_as=a.candidate, model=model_id, route="local" if target["local"] else "hosted", endpoint=target["label"], api=a.api),
               complete=facts["complete"], stopped=facts["stopped"], cost_usd=round(facts["cost_usd"], 6) if entry is not None else None,
               backend=dict(kind="simulated" if (a.simulated or facts.get("simulated") or os.environ.get("ONISM_SIMULATED_BACKEND") == "1") else "endpoint",
                            location="loopback" if target["local"] else "hosted"),
               judge=dict(model=a.judge) if a.judge else None,
               workflows=flows_doc, pairs=pairs, notes=[WORKLOAD_NOTE, EXACT_NOTE,
                                                       *( [LOGGED_NOTE] if any("logged" in f["reference"] for f in flows) else [])])
    doc["outcomes"] = outcomes_of(doc)
    return doc


def check_doc(doc, where="validation file"):
    """Schema check of a file a person may have edited. Outcomes are always recomputed from the pairs, never trusted."""
    if (not isinstance(doc, dict) or doc.get("kind") != KIND or doc.get("version") != VERSION
            or not isinstance(doc.get("candidate"), dict) or not isinstance(doc.get("workflows"), list)
            or not isinstance(doc.get("pairs"), list) or len(doc["pairs"]) > 5000 or len(doc["workflows"]) > 50):
        raise ConfigError(f"{where} is not an Onism validation file (version {VERSION})")
    c = doc["candidate"]
    if (c.get("route") not in ("local", "hosted") or not isinstance(c.get("served_as"), str)
            or not (c.get("model") is None or isinstance(c["model"], str))):
        raise ConfigError(f"{where}: invalid candidate")
    ids = set()
    for w in doc["workflows"]:
        if not isinstance(w, dict) or not isinstance(w.get("id"), str) or not isinstance(w.get("task"), str) or w["id"] in ids:
            raise ConfigError(f"{where}: invalid workflow record")
        ids.add(w["id"])
    for p in doc["pairs"]:
        if (not isinstance(p, dict) or p.get("workflow") not in ids or type(p.get("request")) is not int
                or any(p.get(f) is not None and type(p[f]) is not bool for f in ("det", "human", "judge")) or type(p.get("error")) is not bool):
            raise ConfigError(f"{where}: invalid pair record")
    return doc


def load_many(paths):
    docs = []
    for path in paths:
        docs.append(check_doc(config.load_json(path), str(path)))
    return docs


def merge(p, canonical, catalog, tasks):
    """Profile outcomes plus validation outcomes, and a report block. Validation never overrides a count you supplied, and a
    count for a model the advisor cannot recommend is shown but cannot steer routes."""
    outcomes = list(p.get("outcomes", []))
    taken = {(o["task"], canonical(o["model"]), o["route"]) for o in outcomes}
    used, report, owners, rank = {}, [], {}, {}
    for number, doc in enumerate(p["validation"], 1):
        check_doc(doc)
        shown = dict(file=number, candidate={k: doc["candidate"].get(k) for k in ("served_as", "model", "route", "api") if k in doc["candidate"]}, provenance=provenance_of(doc), complete=doc.get("complete"), stopped=(None if doc.get("stopped") is None else str(doc.get("stopped"))[:60]), created=str(doc.get("created"))[:40],
                     workflows=[{k: w[k] for k in ("id", "task", "basis", "sampled", "reference", "method", "sent", "errors", "deterministic",
                                                    "human", "judge", "json_valid", "median_ms", "p95_ms", "output_tokens_per_second", "speed_calls") if k in w} for w in summarize(doc)],
                     used=[], skipped=[],
                     notes=([SIMULATED_NOTE] if provenance_of(doc) == "simulated" else []) + list(doc.get("notes", [])))
        for o in outcomes_of(doc):
            model = canonical(o["model"])
            key = (o["task"], model, o["route"])
            if o["task"] not in tasks:
                why = "the task label is not one the advisor knows"
            elif model not in catalog:
                why = "the model is not in the advisor's catalog, so it cannot be recommended"
            elif not policy_route_ok(catalog[model], o["route"]):
                why = "the route does not match the catalog entry"
            elif key in taken:
                why = "you supplied counts for this task, model and route in your profile, which take precedence"
            elif key in used and rank[key] >= (o["provenance"] != "simulated", bool(doc.get("complete")), o["total"]):
                held = rank[key]
                why = ("another validation file ranks higher for the same task, model and route"
                       + (" (a real measurement beats a simulated one)" if held[0] != (o["provenance"] != "simulated") else
                          " (a complete run beats a stopped one)" if held[1] != bool(doc.get("complete")) else " (it has a larger sample)")
                       + ". Two files for the same task, model and route are never added together: a counts-only file cannot show "
                         "whether they sampled the same requests, so one is kept. To count them together, run one check-quality over all the requests")
            else:
                why = None
            if why:
                shown["skipped"].append(dict(task=o["task"], model=o["model"], successes=o["successes"], total=o["total"], reason=why))
                continue
            if key in used:
                earlier = owners[key]
                gone = used.pop(key)
                earlier["used"] = [u for u in earlier["used"] if (u["task"], u["model"], u["route"]) != key]
                earlier["skipped"].append(dict(task=gone["task"], model=gone["model"], successes=gone["successes"], total=gone["total"],
                                               reason=f"validation file {number} ranks higher for the same task, model and route (real beats simulated, complete beats stopped, then "
                                                      "the larger sample), and counts are never added across files (a counts-only file cannot show whether "
                                                      "they sampled the same requests)"))
            owners[key] = shown
            rank[key] = (o["provenance"] != "simulated", bool(doc.get("complete")), o["total"])
            used[key] = dict(o, model=model)
            shown["used"].append(dict(task=o["task"], model=model, route=o["route"], successes=o["successes"], total=o["total"], basis=o["basis"]))
        report.append(shown)
    return outcomes + list(used.values()), report


# ---- spot-check sheet and human verdicts -------------------------------------------------------------------------


def _safe(text):
    text = text if len(text) <= MAX_CELL else text[:MAX_CELL] + " [truncated]"
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def sheet(flows, calls, pairs, kept, size, seed):
    """CSV text of up to `size` replies per workflow, in random order, without any automatic verdict."""
    rows = []
    for f in flows:
        got = sorted(p["request"] for p in pairs if p["workflow"] == f["id"] and (f["id"], p["request"]) in kept)
        rows += [(f["id"], r) for r in _rng(seed, f"sheet|{f['id']}").sample(got, min(size, len(got)))]
    _rng(seed, "sheet-order").shuffle(rows)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["pair", "workflow", "request", "prompt", "your_reference", "candidate_output", "verdict"])
    for wid, r in rows:
        c = calls[r - 1]
        w.writerow([f"{wid}:r{r}", wid, r, _safe(c.prompt), _safe(c.truth if c.truth is not None else c.output), _safe(kept[(wid, r)]), ""])
    return buf.getvalue(), len(rows)


VERDICTS = {"pass": True, "p": True, "yes": True, "y": True, "1": True, "true": True, "good": True,
            "fail": False, "f": False, "no": False, "n": False, "0": False, "false": False, "bad": False}


def read_verdicts(path):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ConfigError("Could not read the label file") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not {"pair", "verdict"} <= set(reader.fieldnames):
        raise ConfigError("The label file needs the columns pair and verdict (the sheet Onism wrote)")
    found, blank = {}, 0
    for n, row in enumerate(reader, 2):
        raw = (row.get("verdict") or "").strip().lower()
        pair = (row.get("pair") or "").strip()
        if not raw:
            blank += 1
            continue
        if raw not in VERDICTS:
            raise ConfigError(f"Row {n}: verdict must be pass or fail (or blank); got a different value")
        if pair in found:
            raise ConfigError(f"Row {n}: {pair} is labelled twice")
        found[pair] = VERDICTS[raw]
    return found, blank


def import_labels(doc_path, labels_path):
    doc = check_doc(config.load_json(doc_path), str(doc_path))
    found, blank = read_verdicts(labels_path)
    index = {f"{p['workflow']}:r{p['request']}": p for p in doc["pairs"]}
    unknown = sorted(set(found) - set(index))
    if unknown:
        raise ConfigError(f"{len(unknown)} labelled pair(s) are not in this validation file, for example {unknown[0]}. Use the sheet written with it.")
    for pair, verdict in found.items():
        index[pair]["human"] = verdict
    doc["outcomes"] = outcomes_of(doc)
    _replace_private(Path(doc_path), json.dumps(doc, indent=1, allow_nan=False) + "\n")
    return doc, len(found), blank


# ---- files ---------------------------------------------------------------------------------------------------------


def _write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _replace_private(path, text):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".validation-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---- command ---------------------------------------------------------------------------------------------------------


def register(sub):
    v = sub.add_parser("check-quality", help="OPT-IN: replay a sample of your own requests on one candidate model and measure agreement")
    v.add_argument("paths", nargs="*", type=Path, help="history files or folders, read as `analyze` reads them")
    v.add_argument("--candidate", help="the model name to send to the endpoint, for example qwen3:4b")
    v.add_argument("--catalog-id", help="the advisor catalog id that counts for this candidate (default: the candidate name)")
    v.add_argument("--base-url", default=DEFAULT_URL, help=f"endpoint, default {DEFAULT_URL}. Loopback hosts are local; anything else is hosted")
    v.add_argument("--api", choices=("ollama", "openai", "messages"), default="ollama",
                   help="ollama: POST /api/chat; openai: POST <base-url>/chat/completions; messages: POST <base-url>/messages")
    v.add_argument("--api-key-env", help="NAME of the one environment variable holding a bearer token (no other variable is read)")
    v.add_argument("--hosted-approved", action="store_true", help="allow a non-loopback endpoint; needs --max-usd")
    v.add_argument("--max-usd", type=float, help="spend cap for a hosted candidate")
    v.add_argument("--workflows", type=int, default=3, help="top-spend workflows to validate (default 3)")
    v.add_argument("--sample", type=int, default=30, help="requests per workflow (default 30)")
    v.add_argument("--max-requests", type=int, default=150, help="total requests across workflows (default 150)")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--max-input-tokens", type=int, default=6000)
    v.add_argument("--max-tokens", type=int, default=512, help="output tokens allowed per reply")
    v.add_argument("--timeout", type=float, default=60, help="seconds per call")
    v.add_argument("--retries", type=int, default=1)
    v.add_argument("--max-minutes", type=float, default=30)
    v.add_argument("--regex", help="regular expression: the captured text must match between reply and reference")
    v.add_argument("--regex-group", type=int, default=0)
    v.add_argument("--check-command", help="your own command, run without a shell with each reply on standard input; exit 0 passes")
    v.add_argument("--check-timeout", type=float, default=30)
    v.add_argument("--judge", help="optional: model name at the same loopback endpoint that grades replies (never counted as MEASURED)")
    v.add_argument("--judge-criteria", help="what a passing answer is, for --judge")
    v.add_argument("--judge-approved", action="store_true", help="confirm that prompts and answers may go to the judge")
    v.add_argument("--sheet-size", type=int, default=25, help="replies per workflow in the spot-check sheet (default 25)")
    v.add_argument("--grammar-file", type=Path,
                   help="a GBNF grammar file that limits the reply (sent as `grammar` to an OpenAI-style llama.cpp server; not for --api ollama)")
    v.add_argument("--strip-reasoning", action="store_true",
                   help="remove a leading <think>...</think> block from each reply before it is checked and saved (servers that return it inline)")
    v.add_argument("--simulated", action="store_true",
                   help="mark the results as coming from a test double or fake backend, not a real model (fixtures and tests only)")
    v.add_argument("--yes", action="store_true", help="confirm the preview without asking (required when not interactive)")
    v.add_argument("--dry-run", action="store_true", help="print the preview and stop")
    v.add_argument("--out", type=Path, help="new directory for validation.json and spot-check.csv")
    v.add_argument("--import-labels", type=Path, help="CSV you filled in; updates the file named by --validation")
    v.add_argument("--validation", type=Path, help="with --import-labels: the validation.json to update")
    v.set_defaults(func=run)


def _grammar(a):
    """The text of --grammar-file, checked before anything is previewed or sent: a regular UTF-8 file of at most 64 KiB, with the
    OpenAI-style API and without a judge (the judge would be constrained by it too). None when no file was given."""
    path = getattr(a, "grammar_file", None)
    if not path:
        return None
    if a.api == "ollama" or a.judge:
        raise ConfigError("--grammar-file works with --api openai (a llama.cpp server) and without --judge")
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024:
        raise ConfigError("--grammar-file must name a regular file of at most 64 KiB")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError("--grammar-file must be UTF-8 text") from exc


def _check_args(a):
    for name, low, high in (("workflows", 1, 10), ("sample", 5, 200), ("max_requests", 5, 2000), ("max_input_tokens", 100, 200000),
                            ("max_tokens", 1, 32768), ("retries", 0, 5), ("sheet_size", 0, 200)):
        if not low <= getattr(a, name) <= high:
            raise ConfigError(f"--{name.replace('_', '-')} must be between {low} and {high}")
    for name in ("timeout", "max_minutes", "check_timeout"):
        if not 0 < getattr(a, name) <= 24 * 60 or getattr(a, name) != getattr(a, name):
            raise ConfigError(f"--{name.replace('_', '-')} must be positive")
    a.regex_spec = None
    if a.regex:
        a.regex_spec = (a.regex, a.regex_group)
        normalize_spec(dict(type="regex_extract", pattern=a.regex, group=a.regex_group))
    a.check_argv = shlex.split(a.check_command) if a.check_command else None
    if a.check_argv and not shutil.which(a.check_argv[0]):
        raise ConfigError("The check command was not found on PATH. Give a program name or a path.")
    if a.check_command and a.regex:
        raise ConfigError("Use --regex or --check-command, not both")


def run(a):
    if a.import_labels:
        if not a.validation:
            raise ConfigError("--import-labels needs --validation FILE (the validation.json it belongs to)")
        doc, n, blank = import_labels(a.validation, a.import_labels)
        print(f"Imported {n} human verdict(s); {blank} sheet row(s) were left blank. Outcomes recomputed.")
        for w in summarize(doc):
            h = w["human"]
            print(f"  {w['id']} {w['task']}: human {h['k']}/{h['n']}" + ("" if not h["n"] else f", 95% interval {h['lower']:.1%} to {h['upper']:.1%}")
                  + ("" if h["n"] >= MIN_HUMAN else f" (fewer than {MIN_HUMAN}: the deterministic count is still the evidence)" if h["n"] else ""))
        print("Use it with: onism analyze ... --validation", a.validation)
        return 0
    if not a.candidate or not a.paths:
        raise ConfigError("check-quality needs history PATHS and --candidate MODEL")
    _check_args(a)
    grammar_text = _grammar(a)
    target = endpoint(a.base_url, a.hosted_approved)
    if grammar_text and not target["local"]:
        raise ConfigError("--grammar-file is a llama.cpp extension for a local server: it is not sent to a hosted endpoint")
    key = None
    catalog = _catalog()
    index = hardware.index_of(catalog)
    ident = a.catalog_id or a.candidate
    model_id = hardware.canonical(ident)
    model_id = model_id if model_id in catalog else hardware.resolve(model_id, index)
    entry = None
    if not target["local"]:
        if a.max_usd is None or not 0 < a.max_usd <= 1e6:
            raise ConfigError("A hosted candidate needs a spend cap: --max-usd AMOUNT")
        if not a.api_key_env:
            raise ConfigError("A hosted candidate needs --api-key-env NAME, the one environment variable that holds its token")
        key = os.environ.get(a.api_key_env)
        if not key:
            raise ConfigError(f"The environment variable {a.api_key_env} is not set")
        entry = catalog.get(model_id)
        if entry is None:
            raise ConfigError("The candidate is not in the catalog, so its price is unknown and nothing will be sent. Pass --catalog-id.")
    elif a.api_key_env:
        key = os.environ.get(a.api_key_env) or None
    if a.judge:
        if not (a.judge_approved and a.judge_criteria and a.judge_criteria.strip()):
            raise ConfigError("--judge needs --judge-criteria and --judge-approved: prompts and answers go to the judge model")
        if not target["local"]:
            raise ConfigError("The judge runs only at a loopback endpoint")
    calls, rows = read_history(a.paths)
    flows, notes = plan(calls, rows, a)
    cost = hosted_cost(flows, calls, entry, a) if entry is not None else None
    if cost is not None and cost[0] > a.max_usd:
        print(preview(flows, calls, target, a, cost, notes))
        raise ConfigError(f"Expected cost ${cost[0]:.4f} exceeds --max-usd {a.max_usd:g}. Nothing was sent.")
    if model_id is None:
        notes.append(f"{a.candidate} is not a model the advisor can recommend, so its counts are reported but will not change routes. "
                     "The bundled local builds and catalog hosted models can.")
    print(preview(flows, calls, target, a, cost, notes))
    if not confirm(a):
        return 0 if a.dry_run else 2
    out = a.out or Path(tempfile.mkdtemp(prefix="onism-validate-", dir="."))
    if a.out:
        out.mkdir(mode=0o700, parents=True)
    client = Client(target, a.api, key, a.timeout, a.retries)
    client.grammar = grammar_text
    judge = None
    if a.judge:
        from .judge import Judge
        judge = Judge(_JudgeBackend(client), a.judge, a.judge_criteria, 0, 8)
    pairs, facts, kept = execute(flows, calls, client, a, judge, entry)
    doc = build_doc(flows, calls, pairs, facts, a, target, entry, model_id)
    text, size = sheet(flows, calls, pairs, kept, a.sheet_size, a.seed)
    _write_private(out / "validation.json", json.dumps(doc, indent=1, allow_nan=False) + "\n")
    _write_private(out / "spot-check.csv", text)
    print(f"\nSent {len(pairs)} request(s). " + ("Complete." if facts["complete"] else f"STOPPED EARLY ({facts['stopped']}); the counts cover only what ran."))
    if entry is not None:
        print(f"Estimated spend ${facts['cost_usd']:.4f} (cap ${a.max_usd:g}).")
    for w in summarize(doc):
        d = w["deterministic"]
        line = f"  {w['id']} {w['task']} ({w['method']}): "
        line += "no deterministic check applies; use the spot-check sheet" if not d["n"] else (
            f"{d['k']}/{d['n']} pass, 95% interval {d['lower']:.1%} to {d['upper']:.1%}")
        if w["errors"]:
            line += f"; {w['errors']} error(s) not scored"
        print(line)
    print(f"Wrote {out / 'validation.json'} (counts and request numbers only) and {out / 'spot-check.csv'} ({size} rows with your text; keep it private).")
    print(f"Fill the verdict column (pass or fail), then: onism check-quality --import-labels {out / 'spot-check.csv'} --validation {out / 'validation.json'}")
    print(f"Use the evidence: onism analyze PATHS --validation {out / 'validation.json'}")
    return 130 if facts["stopped"] == "cancelled" else 0
