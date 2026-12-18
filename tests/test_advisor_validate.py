"""Opt-in validation: the preview gate, loopback and spend rules, deterministic scoring, human labels and the evidence round trip.

Every model here is a function in a loopback server defined by the tests. No real model, no real network.
"""
import ast
import csv
import json
import os
import re
import socket
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import fakeserver
from onism import advisor, advisor_hardware, advisor_sources, advisor_validate as V, cli
from onism.errors import ConfigError, ReplayError
from onism.stats import cp_lower

LOCAL_ADDR = "127" + ".0.0.1"
GPU = dict(ram_gib=32, available_gib=24, vram_gib=24, disk_gib=100)
SENTIMENT = "Classify the sentiment of this review as positive or negative: review number {i}"
FIELDS = "Extract the invoice fields as JSON from record {i}"


def tricky(i):
    return i % 5 == 0


def history(tmp_path, n=60, with_sensitive=True):
    rows = []
    for i in range(n):
        rows.append(dict(id=f"s{i}", model="gpt-4o", prompt=SENTIMENT.format(i=i), output="positive" if i % 2 else "negative",
                         accepted=True, usage=dict(prompt_tokens=300 + (i % 4) * 400, completion_tokens=3)))
        rows.append(dict(id=f"f{i}", model="gpt-4o", prompt=FIELDS.format(i=i), output=json.dumps(dict(invoice=i, total=i * 2)),
                         accepted=True, usage=dict(prompt_tokens=500, completion_tokens=20)))
    if with_sensitive:
        rows += [dict(id=f"x{i}", model="gpt-4o", prompt=f"Classify the sentiment of this review as positive or negative: contact bob{i}" f"@example.com about review {i}",
                      output="positive", usage=dict(prompt_tokens=300, completion_tokens=3)) for i in range(8)]
    path = tmp_path / "history.json"
    path.write_text(json.dumps(rows))
    return path


def number_of(text):
    return int(re.search(r"(\d+)\s*$", text).group(1))


def model_answer(prompt):
    """The pretend candidate: wrong on every fifth sentiment review, malformed JSON on every fifth record."""
    i = number_of(prompt)
    if prompt.startswith("Classify"):
        right = "positive" if i % 2 else "negative"
        return ("neutral" if tricky(i) else right.upper())  # upper case: exact matching ignores case
    return "{broken" if tricky(i) else json.dumps(dict(total=i * 2, invoice=i))


def respond(style="ollama", seen_prompts=None):
    def handler(path, headers, body):
        prompt = body["messages"][-1]["content"]
        if seen_prompts is not None:
            seen_prompts.append(prompt)
        text = model_answer(prompt)
        if style == "ollama":
            assert path == "/api/chat" and body["stream"] is False
            return 200, dict(message=dict(role="assistant", content=text), prompt_eval_count=11, eval_count=3)
        assert path == "/v1/chat/completions"
        return 200, dict(choices=[dict(message=dict(content=text), finish_reason="stop")], usage=dict(prompt_tokens=11, completion_tokens=3))
    return handler


def validate(tmp_path, base, *extra, hist=None, out="out", yes=True):
    args = ["check-quality", str(hist or history(tmp_path)), "--candidate", "qwen3:4b", "--base-url", base, "--workflows", "2",
            "--sample", "20", "--out", str(tmp_path / out)]
    if yes:
        args.append("--yes")
    return cli.main([*args, *extra])


def load(tmp_path, out="out"):
    return json.loads((tmp_path / out / "validation.json").read_text())


# ---- the gate -----------------------------------------------------------------------------------------------------


def test_dry_run_prints_preview_and_sends_nothing(tmp_path, capsys):
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--dry-run", yes=False) == 0
    out = capsys.readouterr().out
    assert not seen and not (tmp_path / "out").exists()
    assert "VALIDATION PREVIEW (nothing has been sent yet)" in out
    assert "loopback, stays on this machine" in out and "Requests to send" in out and "request " in out
    assert "bob0" + "@example.com" not in out  # prompt text is not echoed by the preview


def test_confirmation_is_never_the_default(tmp_path, monkeypatch, capsys):
    with fakeserver.serve(respond()) as (base, seen):
        monkeypatch.setattr("builtins.input", lambda prompt="": "no")
        assert validate(tmp_path, base, yes=False) == 2
        monkeypatch.setattr("builtins.input", lambda prompt="": "")
        assert validate(tmp_path, base, yes=False) == 2

        def eof(prompt=""):
            raise EOFError
        monkeypatch.setattr("builtins.input", eof)
        assert validate(tmp_path, base, yes=False) == 2
        assert not seen and not (tmp_path / "out").exists()
        monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
        assert validate(tmp_path, base, yes=False) == 0
        assert seen


def test_non_loopback_refused_without_approval_and_nothing_resolved(tmp_path, monkeypatch, capsys):
    def forbidden(*a, **k):
        pytest.fail("a name was resolved or a socket opened")
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    for url in ("http://models.invalid:11434", "https://models.invalid/v1", "http://192.0.2" + ".7:11434"):
        assert validate(tmp_path, url) != 0
        assert "not a loopback address" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_loopback_detection():
    assert V.is_loopback("localhost") and V.is_loopback(LOCAL_ADDR) and V.is_loopback("::1") and V.is_loopback("[::1]")
    assert not V.is_loopback("models.invalid") and not V.is_loopback("0" + ".0.0.0") and not V.is_loopback("") and not V.is_loopback("localhost.evil.invalid")
    with pytest.raises(ConfigError):
        V.endpoint("http://user:pw@localhost:1", False)
    with pytest.raises(ConfigError):
        V.endpoint("ftp://localhost", False)


def test_hosted_needs_approval_cap_key_https_and_a_known_price(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEST_VALIDATE_KEY", "secret-token")
    def forbidden(*a, **k):
        pytest.fail("a connection was attempted")
    monkeypatch.setattr(socket, "socket", forbidden)
    base = "https://models.invalid/v1"
    cases = [
        (["--hosted-approved"], "spend cap"),
        (["--hosted-approved", "--max-usd", "1"], "api-key-env"),
        (["--hosted-approved", "--max-usd", "1", "--api-key-env", "NOT_SET_ANYWHERE"], "not set"),
    ]
    for extra, word in cases:
        assert validate(tmp_path, base, *extra) != 0
        assert word in capsys.readouterr().err
    assert validate(tmp_path, "http://models.invalid/v1", "--hosted-approved", "--max-usd", "1", "--api-key-env", "TEST_VALIDATE_KEY") != 0
    assert "https" in capsys.readouterr().err
    # unknown price: a candidate that is not in the catalog is refused, not guessed
    rc = cli.main(["check-quality", str(history(tmp_path)), "--candidate", "mystery-model", "--base-url", base, "--hosted-approved", "--max-usd", "1",
                   "--api-key-env", "TEST_VALIDATE_KEY", "--yes", "--out", str(tmp_path / "o2")])
    assert rc != 0 and "price is unknown" in capsys.readouterr().err
    # a priced model whose expected cost exceeds the cap: refused after the preview, before anything is sent
    rc = cli.main(["check-quality", str(history(tmp_path)), "--candidate", "gpt-4o", "--base-url", base, "--hosted-approved", "--max-usd", "0.0000001",
                   "--api-key-env", "TEST_VALIDATE_KEY", "--yes", "--out", str(tmp_path / "o3")])
    captured = capsys.readouterr()
    assert rc != 0 and "exceeds --max-usd" in captured.err and "HOSTED, leaves this machine" in captured.out
    assert "secret-token" not in captured.out + captured.err and not (tmp_path / "o3").exists()


def test_hosted_preview_shows_cost_from_catalog_prices(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEST_VALIDATE_KEY", "t")
    rc = cli.main(["check-quality", str(history(tmp_path)), "--candidate", "gpt-4o-mini", "--base-url", "https://models.invalid/v1", "--hosted-approved",
                   "--max-usd", "5", "--api-key-env", "TEST_VALIDATE_KEY", "--dry-run", "--workflows", "1"])
    out = capsys.readouterr().out
    assert rc == 0 and re.search(r"expected up to \$0\.\d{4}, worst case \$0\.\d{4}; your cap is \$5\.0000", out)
    assert "only the variable TEST_VALIDATE_KEY is read" in out


class Priced:
    def __init__(self):
        self.calls = 0

    def complete(self, model, messages, temperature, max_tokens):
        self.calls += 1
        return V.Reply("ok", dict(input_tokens=1000, output_tokens=1000, reasoning_tokens=None))


def args(**kw):
    base = dict(candidate="m", max_tokens=100, retries=0, max_minutes=5, seed=0, max_usd=1.0, regex_spec=None, check_argv=None,
                check_timeout=5, judge=None)
    return SimpleNamespace(**{**base, **kw})


def make_calls(n):
    rows = [dict(id=str(i), model="gpt-4o", prompt=SENTIMENT.format(i=i), output="positive", usage=dict(prompt_tokens=1000, completion_tokens=3))
            for i in range(n)]
    return rows


def test_spend_cap_stops_the_run_before_it_is_exceeded(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(make_calls(30)))
    calls, rows = V.read_history([path])
    a = args(workflows=1, sample=20, max_requests=20, max_input_tokens=6000)
    flows, _ = V.plan(calls, rows, a)
    entry = dict(input=10.0, output=10.0)  # USD per million tokens: 0.02 per reply as reported, worst case 0.011 per request
    client = Priced()
    pairs, facts, _ = V.execute(flows, calls, client, args(max_usd=0.05), None, entry)
    assert facts["stopped"] == "spend cap" and not facts["complete"]
    assert facts["cost_usd"] <= 0.05 and client.calls == len(pairs) == 2
    roomy, facts2, _ = V.execute(flows, calls, Priced(), args(max_usd=100), None, entry)
    assert facts2["complete"] and len(roomy) == 20


def test_cancellation_leaves_a_valid_partial_result(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(make_calls(30)))
    calls, rows = V.read_history([path])
    a = args(workflows=1, sample=20, max_requests=20, max_input_tokens=6000)
    flows, _ = V.plan(calls, rows, a)

    class Interrupt(Priced):
        def complete(self, *x):
            if self.calls == 3:
                raise KeyboardInterrupt
            return super().complete(*x)

    pairs, facts, _ = V.execute(flows, calls, Interrupt(), a, None, None)
    assert len(pairs) == 3 and facts["stopped"] == "cancelled" and not facts["complete"]


def test_dead_server_stops_after_repeated_errors(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(make_calls(30)))
    calls, rows = V.read_history([path])
    a = args(workflows=1, sample=20, max_requests=20, max_input_tokens=6000)
    flows, _ = V.plan(calls, rows, a)

    class Dead:
        def complete(self, *x):
            raise ReplayError("down")

    pairs, facts, _ = V.execute(flows, calls, Dead(), a, None, None)
    assert len(pairs) == V.MAX_ERRORS_IN_ROW and facts["stopped"] == "repeated errors" and all(p["error"] for p in pairs)


# ---- planning ------------------------------------------------------------------------------------------------------


def test_workflows_by_template_with_a_seeded_stratified_sample(tmp_path):
    calls, rows = V.read_history([history(tmp_path)])
    a = args(workflows=3, sample=20, max_requests=150, max_input_tokens=6000)
    flows, notes = V.plan(calls, rows, a)
    again, _ = V.plan(calls, rows, a)
    assert [f["requests"] for f in flows] == [f["requests"] for f in again]
    other, _ = V.plan(calls, rows, args(workflows=3, sample=20, max_requests=150, max_input_tokens=6000, seed=9))
    assert [f["requests"] for f in other] != [f["requests"] for f in flows]
    assert {f["basis"] for f in flows} == {"identical template"}
    assert all(len(f["requests"]) == 20 for f in flows)
    sent = {i for f in flows for i in f["requests"]}
    assert not any("example.com" in calls[i].prompt for i in sent)  # sensitive requests are never sampled
    sentiment = next(f for f in flows if f["task"] == "classification")
    lengths = {V._bucket(calls[i].input_tokens) for i in sentiment["requests"]}
    assert len(lengths) >= 2 and sentiment["strata"]  # both length buckets present in the draw


def test_total_request_bound_shrinks_the_per_workflow_sample(tmp_path):
    calls, rows = V.read_history([history(tmp_path)])
    flows, notes = V.plan(calls, rows, args(workflows=2, sample=30, max_requests=24, max_input_tokens=6000))
    assert sum(len(f["requests"]) for f in flows) <= 24 and notes


def test_too_little_repetition_is_refused(tmp_path):
    path = tmp_path / "few.json"
    path.write_text(json.dumps([dict(id=str(i), model="gpt-4o", prompt=f"Summarize topic {w}", output="x", usage=dict(prompt_tokens=9, completion_tokens=1))
                                for i, w in enumerate(["alpha", "beta", "gamma"])]))
    calls, rows = V.read_history([path])
    with pytest.raises(ConfigError, match="No workflow"):
        V.plan(calls, rows, args(workflows=1, sample=10, max_requests=10, max_input_tokens=6000))


# ---- deterministic scoring -----------------------------------------------------------------------------------------


def test_method_choice_and_scoring():
    assert V.choose_method(['{"a": 1}', '[1, 2]'], None, None)[0] == "json_equal"
    assert V.choose_method(["positive", "negative"], None, None)[0] == "exact"
    assert V.choose_method(["x" * 500], None, None)[0] == "none"
    assert V.choose_method(["x" * 500], ("a(.)", 1), None)[0] == "regex"
    assert V.choose_method(["x" * 500], None, ["true"])[0] == "command"
    call = SimpleNamespace(truth=None, output='{"a": 1, "b": [true]}')
    json_flow = dict(method="json_equal", spec=V.normalize_spec("json_equal"))
    a = args()
    assert V.score(json_flow, call, '{"b": [true], "a": 1}', a) == (True, True)       # key order does not matter
    assert V.score(json_flow, call, '{"a": 1, "b": [1]}', a) == (False, True)         # true is not 1
    assert V.score(json_flow, call, "not json", a) == (False, False)                  # invalid JSON fails and is counted as invalid
    exact = dict(method="exact", spec=V.normalize_spec("exact"))
    short = SimpleNamespace(truth=None, output="Positive ")
    assert V.score(exact, short, "  positive", a)[0] is True and V.score(exact, short, "negative", a)[0] is False
    assert V.score(dict(method="none", spec=None), short, "anything", a)[0] is None
    truth = SimpleNamespace(truth="42", output="forty-two")
    assert V.score(exact, truth, "42", a)[0] is True    # a supplied target outranks the logged output
    rx = dict(method="regex", spec=V.normalize_spec(dict(type="regex_extract", pattern=r"answer: (\d+)", group=1)))
    ref = SimpleNamespace(truth=None, output="so, answer: 42.")
    assert V.score(rx, ref, "answer: 42 indeed", a)[0] is True and V.score(rx, ref, "answer: 41", a)[0] is False
    with pytest.raises(ReplayError):
        V.score(rx, SimpleNamespace(truth=None, output="no match"), "answer: 1", a)  # the reference cannot be graded


def test_user_command_runs_without_a_shell_and_sees_only_the_reply(tmp_path):
    script = tmp_path / "check.py"
    marker = tmp_path / "shell-ran"
    script.write_text("import os, sys\n"
                      "text = sys.stdin.read()\n"
                      "assert 'HOME' not in os.environ and 'TEST_VALIDATE_SECRET' not in os.environ\n"
                      "sys.exit(0 if text.strip() == 'ok' else 1)\n")
    argv = [sys.executable, str(script)]
    os.environ["TEST_VALIDATE_SECRET"] = "s"
    try:
        assert V.run_command(argv, "ok", 20) is True
        assert V.run_command(argv, "nope", 20) is False
        # shell syntax is not interpreted: the whole string is one program name
        with pytest.raises(ReplayError):
            V.run_command([f"true; touch {marker}"], "x", 5)
        assert not marker.exists()
        with pytest.raises(ReplayError):
            V.run_command([sys.executable, "-c", "import time; time.sleep(30)"], "x", 0.3)
    finally:
        del os.environ["TEST_VALIDATE_SECRET"]


# ---- end to end ----------------------------------------------------------------------------------------------------


def test_end_to_end_ollama_style(tmp_path, capsys):
    prompts = []
    with fakeserver.serve(respond("ollama", prompts)) as (base, seen):
        assert validate(tmp_path, base, "--sheet-size", "10") == 0
    text = capsys.readouterr().out
    doc = load(tmp_path)
    assert doc["kind"] == V.KIND and doc["complete"] and doc["candidate"]["route"] == "local" and doc["candidate"]["model"] == "qwen3:4b"
    assert len(prompts) == len(doc["pairs"]) == 40 and not any("example.com" in p for p in prompts)
    by = {w["id"]: w for w in V.summarize(doc)}
    expected = {}
    for p in prompts:
        task = "classification" if p.startswith("Classify") else "extraction"
        k, n = expected.get(task, (0, 0))
        expected[task] = (k + (not tricky(number_of(p))), n + 1)
    got = {w["task"]: (w["deterministic"]["k"], w["deterministic"]["n"]) for w in by.values()}
    assert got == expected and {w["method"] for w in by.values()} == {"exact", "json_equal"}
    assert all(0 < w["deterministic"]["k"] < w["deterministic"]["n"] for w in by.values())
    for w in by.values():
        d = w["deterministic"]
        assert d["lower"] == cp_lower(d["k"], d["n"], .025) and d["lower"] < d["rate"] < d["upper"]
    assert doc["outcomes"] and {o["basis"] for o in doc["outcomes"]} == {"deterministic check"}
    # nothing readable from the history is stored: no prompt or output text, only numbers, ids and booleans
    raw = (tmp_path / "out" / "validation.json").read_text()
    for needle in ("review number", "invoice", "positive", "example.com", "Classify", "{broken"):
        assert needle not in raw
    for name in ("validation.json", "spot-check.csv"):
        assert stat.S_IMODE((tmp_path / "out" / name).stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "out").stat().st_mode) == 0o700
    assert "Wrote" in text and "--import-labels" in text and "analyze PATHS --validation" in text
    # the sheet has the text for a person, no automatic verdict, and one row per sent reply up to the size
    rows = list(csv.DictReader((tmp_path / "out" / "spot-check.csv").open(newline="")))
    assert len(rows) == 20 and all(r["verdict"] == "" for r in rows) and "auto" not in ",".join(rows[0])
    assert {r["pair"].split(":")[0] for r in rows} == set(by)


def test_end_to_end_openai_style_with_retry_and_bounds(tmp_path, monkeypatch):
    state = {"n": 0}
    inner = respond("openai")

    def flaky(path, headers, body):
        state["n"] += 1
        if state["n"] == 2:
            return 503, {"error": "busy"}
        assert body["max_tokens"] == 64 and body["temperature"] == 0 and "authorization" not in headers
        return inner(path, headers, body)

    monkeypatch.setattr(V, "_sleep", lambda s: None)
    with fakeserver.serve(flaky) as (base, seen):
        assert validate(tmp_path, base + "/v1", "--api", "openai", "--max-tokens", "64", "--workflows", "1") == 0
    doc = load(tmp_path)
    assert state["n"] == len(doc["pairs"]) + 1 and not any(p["error"] for p in doc["pairs"])


def test_errors_are_counted_apart_and_never_scored(tmp_path, monkeypatch):
    inner = respond()
    state = {"n": 0}

    def sometimes(path, headers, body):
        state["n"] += 1
        return (500, {}) if state["n"] % 4 == 0 else inner(path, headers, body)

    monkeypatch.setattr(V, "_sleep", lambda s: None)
    with fakeserver.serve(sometimes) as (base, seen):
        assert validate(tmp_path, base, "--retries", "0", "--workflows", "1") == 0
    doc = load(tmp_path)
    w = V.summarize(doc)[0]
    assert w["errors"] == 5 and w["deterministic"]["n"] == 15 and w["sent"] == 20


def test_api_key_is_sent_only_from_the_named_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_VALIDATE_KEY", "tok123")
    monkeypatch.setenv("OTHER_KEY", "never")
    headers = []

    def handler(path, h, body):
        headers.append(dict(h))
        return respond()(path, h, body)

    with fakeserver.serve(handler) as (base, seen):
        assert validate(tmp_path, base, "--api-key-env", "TEST_VALIDATE_KEY", "--workflows", "1") == 0
    assert headers and all(h["Authorization"] == "Bearer tok123" for h in headers)
    assert "never" not in json.dumps([dict(h) for h in headers]) and "tok123" not in (tmp_path / "out" / "validation.json").read_text()


def test_redirects_are_not_followed(tmp_path):
    with fakeserver.serve(lambda p, h, b: (302, {"location": "http://models.invalid/"})) as (base, seen):
        assert validate(tmp_path, base, "--workflows", "1") == 0
    doc = load(tmp_path)
    assert doc["pairs"] and all(p["error"] for p in doc["pairs"]) and doc["stopped"] == "repeated errors"


def test_judge_needs_explicit_approval_and_never_counts_as_measured(tmp_path, capsys):
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--judge", "judge-model") != 0
        assert "judge-approved" in capsys.readouterr().err and not seen

    def judged(path, headers, body):
        if "grading one answer" in body["messages"][-1]["content"]:
            return 200, dict(message=dict(content="PASS"))
        return respond()(path, headers, body)

    with fakeserver.serve(judged) as (base, seen):
        assert validate(tmp_path, base, "--judge", "judge-model", "--judge-criteria", "same meaning", "--judge-approved", "--workflows", "1") == 0
    doc = load(tmp_path)
    w = V.summarize(doc)[0]
    assert w["judge"]["n"] == 20 and w["judge"]["k"] == 20
    assert all(o["basis"] == "deterministic check" for o in doc["outcomes"])  # judge verdicts never become evidence


def test_check_command_scores_every_workflow(tmp_path):
    script = tmp_path / "check.py"
    script.write_text("import sys\nsys.exit(0 if sys.stdin.read().strip() else 1)\n")
    cmd = f"{sys.executable} {script}"
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--check-command", cmd, "--workflows", "1") == 0
    w = V.summarize(load(tmp_path))[0]
    assert w["method"] == "command" and w["deterministic"] == dict(k=20, n=20, rate=1.0, lower=cp_lower(20, 20, .025), upper=1.0)


# ---- human verdicts ------------------------------------------------------------------------------------------------


def fill(path, verdict):
    rows = list(csv.DictReader(path.open(newline="")))
    for r in rows:
        r["verdict"] = verdict(r)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def test_human_labels_are_imported_and_replace_the_strict_count_only_with_enough_verdicts(tmp_path, capsys):
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--sheet-size", "20") == 0
    before = {o["task"]: o for o in load(tmp_path)["outcomes"]}
    sheet = tmp_path / "out" / "spot-check.csv"
    # a person accepts everything except the malformed JSON; the candidate's upper-case answers are fine to a person
    fill(sheet, lambda r: "fail" if r["candidate_output"].startswith("{broken") else "pass")
    capsys.readouterr()
    assert cli.main(["check-quality", "--import-labels", str(sheet), "--validation", str(tmp_path / "out" / "validation.json")]) == 0
    assert "Imported 40 human verdict(s)" in capsys.readouterr().out
    doc = load(tmp_path)
    after = {o["task"]: o for o in doc["outcomes"]}
    assert after["classification"]["basis"] == "human verdict" and after["classification"]["successes"] == 20 == after["classification"]["total"]
    assert before["classification"]["successes"] < 20          # the exact check had counted "neutral" and a wrong answer
    assert after["extraction"]["basis"] == "human verdict" and after["extraction"]["successes"] < 20
    assert stat.S_IMODE((tmp_path / "out" / "validation.json").stat().st_mode) == 0o600
    # few verdicts: not enough to replace the deterministic count
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--sheet-size", "6", out="small") == 0
    fill(tmp_path / "small" / "spot-check.csv", lambda r: "pass")
    cli.main(["check-quality", "--import-labels", str(tmp_path / "small" / "spot-check.csv"), "--validation", str(tmp_path / "small" / "validation.json")])
    assert {o["basis"] for o in load(tmp_path, "small")["outcomes"]} == {"deterministic check"}


def test_label_import_is_strict(tmp_path, capsys):
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base, "--workflows", "1") == 0
    doc, sheet = tmp_path / "out" / "validation.json", tmp_path / "out" / "spot-check.csv"
    rows = fill(sheet, lambda r: "maybe")
    assert cli.main(["check-quality", "--import-labels", str(sheet), "--validation", str(doc)]) != 0
    fill(sheet, lambda r: "pass")
    text = sheet.read_text()
    first = rows[0]["pair"]
    sheet.write_text(text.replace(first, "w9:r1", 1))
    assert cli.main(["check-quality", "--import-labels", str(sheet), "--validation", str(doc)]) != 0
    assert "not in this validation file" in capsys.readouterr().err
    assert cli.main(["check-quality", "--import-labels", str(sheet)]) != 0   # needs --validation
    assert not any(p["human"] is not None for p in json.loads(doc.read_text())["pairs"])


def test_sheet_cells_cannot_start_a_spreadsheet_formula():
    assert V._safe("=SUM(A1)").startswith("'=") and V._safe("+1").startswith("'") and V._safe("plain") == "plain"
    assert V._safe("x" * 5000).endswith("[truncated]")


# ---- evidence round trip -------------------------------------------------------------------------------------------


def manual_doc(k, n, task="extraction", model="qwen3:4b", route="local", workflow="w1"):
    pairs = [dict(workflow=workflow, request=i + 1, det=i < k, human=None, judge=None, error=False) for i in range(n)]
    return dict(kind=V.KIND, version=1, created="2026-12-15", seed=0, complete=True,
                candidate=dict(served_as=model, model=model, route=route, endpoint="localhost:1", api="ollama"),
                workflows=[dict(id=workflow, task=task, basis="identical template", requests_in_history=2000, eligible=2000, sampled=n,
                                reference="accepted outputs", method="exact")],
                pairs=pairs, notes=[])


def records(n, task="Extract totals", model="gpt-4o"):
    return [dict(id=str(i), prompt=f"{task} {i}", output="redacted-marker", usage=dict(prompt_tokens=5000, completion_tokens=500), model=model)
            for i in range(n)]


def analyze(tmp_path, profile, docs=(), name="r", extra=()):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(records(2000)))
    prof = tmp_path / f"{name}-profile.json"
    prof.write_text(json.dumps(profile))
    out = tmp_path / name
    vargs = []
    for i, d in enumerate(docs):
        f = tmp_path / f"{name}-v{i}.json"
        f.write_text(json.dumps(d))
        vargs += ["--validation", str(f)]
    assert cli.main(["analyze", str(path), "--profile", str(prof), *vargs, *extra, "--out", str(out)]) == 0
    return json.loads((out / "report.json").read_text())


def routed(report):
    """True when the measured local model decides the work: the verdict owns it, on the strength of the check."""
    w = report["own_or_frontier"]["workflows"][0]
    return w["verdict"].split(" (")[0] in ("own", "split") and any("measured on your own requests" in r for r in w["reasons"])


def test_gate_with_28_of_30_depends_on_the_exact_lower_bound(tmp_path):
    # The synthetic records are undated. State their window to isolate the quality gate.
    profile = dict(GPU, days=30, local_monthly=1, metered=True)
    bound = cp_lower(28, 30, .05)
    assert 0.80 < bound < 0.81
    open_ = analyze(tmp_path, dict(profile, minimum_success=.80), [manual_doc(28, 30)], "ok")
    assert routed(open_)
    assert any(f"at least {bound:.0%} with 95% confidence" in r for r in open_["own_or_frontier"]["workflows"][0]["reasons"])
    shut = analyze(tmp_path, dict(profile, minimum_success=.81), [manual_doc(28, 30)], "shut")
    assert not routed(shut)     # the point estimate 93% is not what is compared: the lower bound is
    assert not routed(analyze(tmp_path, dict(profile, minimum_success=.80), [manual_doc(27, 30)], "fail"))


def test_validation_changes_the_recommendation(tmp_path):
    profile = dict(GPU, days=30, local_monthly=1, metered=True, minimum_success=.8)
    none = analyze(tmp_path, profile, [], "none")
    good = analyze(tmp_path, profile, [manual_doc(30, 30)], "good")
    bad = analyze(tmp_path, profile, [manual_doc(10, 30)], "bad")
    assert not routed(none) and not routed(bad) and routed(good)
    assert good["answer"] != none["answer"]
    block = good["validation"][0]
    assert block["candidate"]["model"] == "qwen3:4b" and block["used"][0]["successes"] == 30 and not block["skipped"]
    assert "validation" not in none
    assert "redacted-marker" not in json.dumps(good)


def test_the_short_answer_says_what_was_measured(tmp_path):
    from onism.advisor_report import plain_summary
    profile = dict(GPU, days=30, local_monthly=1, metered=True, minimum_success=.8)
    end = lambda report: " ".join(plain_summary(report)[-3:])
    assert "not a measured result" in end(analyze(tmp_path, profile, [], "none"))
    bad = end(analyze(tmp_path, profile, [manual_doc(10, 30)], "bad"))
    assert "Measured on your own requests: qwen3:4b passed 10/30 of your extraction requests." in bad
    assert "not a measured result" not in bad


def test_profile_field_names_validation_files_relative_to_the_profile(tmp_path):
    (tmp_path / "v.json").write_text(json.dumps(manual_doc(30, 30)))
    path = tmp_path / "input.json"
    path.write_text(json.dumps(records(2000)))
    prof = tmp_path / "profile.json"
    prof.write_text(json.dumps(dict(GPU, days=30, local_monthly=1, metered=True, minimum_success=.8, validation=["v.json"])))
    assert cli.main(["analyze", str(path), "--profile", str(prof), "--out", str(tmp_path / "o")]) == 0
    report = json.loads((tmp_path / "o" / "report.json").read_text())
    assert routed(report) and report["validation"][0]["used"]


def test_unusable_validation_counts_are_shown_not_applied(tmp_path):
    profile = dict(GPU, local_monthly=1, metered=True)
    unknown = manual_doc(30, 30, model="llama-unlisted")
    unknown["candidate"]["model"] = "llama-unlisted"
    mine = dict(profile, outcomes=[dict(task="extraction", model="qwen3:4b", route="local", successes=5, total=10)])
    report = analyze(tmp_path, mine, [manual_doc(30, 30), unknown], "mine")
    reasons = [s["reason"] for v in report["validation"] for s in v["skipped"]]
    assert any("take precedence" in r for r in reasons) and any("cannot be recommended" in r for r in reasons)
    assert not routed(report)   # your own counts (5 of 10) win over the file's 30 of 30


def test_tampered_or_foreign_files_are_rejected(tmp_path, capsys):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(records(50)))
    bad = tmp_path / "bad.json"
    for doc in ({"kind": "other"}, dict(manual_doc(3, 5), pairs=[dict(workflow="w1", request=1, det="yes", human=None, judge=None, error=False)]),
                dict(manual_doc(3, 5), pairs=[dict(workflow="zz", request=1, det=True, human=None, judge=None, error=False)])):
        bad.write_text(json.dumps(doc))
        assert cli.main(["analyze", str(path), "--validation", str(bad), "--out", str(tmp_path / "nope")]) != 0
        assert "bad.json" in capsys.readouterr().err


def test_stored_outcomes_are_recomputed_not_trusted(tmp_path):
    doc = manual_doc(2, 30)
    doc["outcomes"] = [dict(task="extraction", model="qwen3:4b", route="local", successes=30, total=30)]
    assert V.outcomes_of(V.check_doc(doc))[0]["successes"] == 2


# ---- analyze stays zero-inference ----------------------------------------------------------------------------------


def test_analyze_never_touches_the_validate_path(tmp_path, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("analyze reached the validate path or the network")
    for name in ("run", "plan", "execute", "Client", "read_history", "run_command", "confirm", "import_labels", "merge", "load_many"):
        monkeypatch.setattr(V, name, forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(records(50)))
    assert cli.main(["analyze", str(path), "--monthly", "20", "--out", str(tmp_path / "r")]) == 0
    report = json.loads((tmp_path / "r" / "report.json").read_text())
    assert "validation" not in report


def test_advisor_imports_validate_only_inside_functions_guarded_by_validation_files():
    tree = ast.parse(Path(advisor.__file__).read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names}
    assert "advisor_validate" not in names
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.ImportFrom) and any(a.name == "advisor_validate" for a in node.names):
                guard = [p for p in ast.walk(fn) if isinstance(p, ast.If) and node in ast.walk(p)]
                assert guard, "the import must sit inside an if on validation files"
    for module in ("advisor_policy.py", "advisor_report.py"):
        assert "advisor_validate" not in (Path(advisor.__file__).parent / module).read_text()


def test_results_from_a_fake_backend_are_marked_simulated_everywhere(tmp_path):
    """The repository's own test server announces itself; the file, the evidence and every view then say SIMULATED."""
    from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources, advisor_validate as av
    path = history(tmp_path)
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base) == 0
    doc = json.loads((tmp_path / "out" / "validation.json").read_text())
    assert doc["backend"]["kind"] == "simulated" and av.provenance_of(doc) == "simulated"
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True, days=1, local_monthly=1, minimum_success=.5, validation=av.load_many([tmp_path / "out" / "validation.json"])),
                      dict(GPU, manual=True), hw.MODELS)
    assert r["limitations"][0].startswith("SIMULATED")
    assert r["validation"][0]["provenance"] == "simulated" and av.SIMULATED_NOTE in r["validation"][0]["notes"]
    assert not any("measured on your own requests" in x for w in r["own_or_frontier"]["workflows"] for x in w["reasons"])
    for view in (advisor_report.markdown(r), advisor_report.markdown(r)):
        assert "SIMULATED" in view


def test_a_file_without_a_recorded_backend_is_flagged_as_unverified_provenance(tmp_path):
    from onism import advisor_validate as av
    assert av.provenance_of({}) == "not recorded" and av.provenance_of({"backend": {"kind": "endpoint"}}) == "endpoint"


def test_strip_reasoning_removes_only_a_leading_think_block_before_the_check():
    from onism.advisor_validate import strip_reasoning
    assert strip_reasoning("<think>\n\n</think>\n\ncard_arrival") == "card_arrival"
    assert strip_reasoning("  <think>some thinking\nmore</think>answer") == "answer"
    assert strip_reasoning("answer <think>kept</think>") == "answer <think>kept</think>"
    assert strip_reasoning("card_arrival") == "card_arrival"


def test_strip_reasoning_flag_turns_a_wrapped_exact_answer_into_a_pass(tmp_path):
    hist = history(tmp_path)

    def wrapped(path, headers, body):
        prompt = body["messages"][-1]["content"]
        return 200, dict(message=dict(role="assistant", content="<think>\n\n</think>\n\n" + model_answer(prompt)), prompt_eval_count=11, eval_count=3)

    with fakeserver.serve(wrapped) as (base, seen):
        assert validate(tmp_path, base, hist=hist, out="plain") == 0
        assert validate(tmp_path, base, "--strip-reasoning", hist=hist, out="stripped") == 0
    passes = lambda doc: sum(bool(p["det"]) for p in doc["pairs"])  # noqa: E731
    assert passes(load(tmp_path, "stripped")) > passes(load(tmp_path, "plain"))
    sheet = (tmp_path / "stripped" / "spot-check.csv").read_text()
    assert "<think>" not in sheet


def test_two_files_for_one_task_model_and_route_are_never_dropped_silently(tmp_path):
    """The real pair from the intent case: 40/117 and 45/108 for the same task, model and route, as two files."""
    from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources
    from tests.test_advisor import GPU, records

    def doc(k, n, workflow):
        pairs = [dict(workflow=workflow, request=i + 1, det=i < k, human=None, judge=None, error=False) for i in range(n)]
        return dict(kind="onism-validation", version=1, created="2026-12-15", seed=0, complete=True, stopped=None, cost_usd=None,
                    candidate=dict(served_as="qwen3-1.7b", model="qwen3:4b", route="local", endpoint="localhost:8089", api="openai"),
                    backend=dict(kind="endpoint", location="loopback"), judge=None, notes=[], outcomes=[], pairs=pairs,
                    workflows=[dict(id=workflow, task="summarization", basis="similar wording", requests_in_history=n, eligible=n, sampled=n,
                                    reference="logged outputs", method="exact", median_ms=900.0, p95_ms=1300.0, spend_usd_list_price=None)])

    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps(doc(40, 117, "w1")))
    second.write_text(json.dumps(doc(45, 108, "w1")))
    path = tmp_path / "h.json"
    path.write_text(json.dumps(records(120)))
    calls, stats = advisor_sources.read([path])
    from onism import advisor_validate
    profile = dict(metered=True, local_monthly=1, days=1, validation=advisor_validate.load_many([first, second]))
    r = advisor.build(calls, stats, profile, dict(GPU, manual=True), hw.MODELS)
    used = [u for v in r["validation"] for u in v["used"]]
    assert [(u["successes"], u["total"]) for u in used] == [(40, 117)]   # the larger sample is kept: 117 > 108
    skipped = [(v["file"], sk["successes"], sk["total"]) for v in r["validation"] for sk in v["skipped"]]
    assert skipped == [(2, 45, 108)]
    lines = advisor_report.validation_notes(r)
    assert len(lines) == 1 and "validation file 2" in lines[0] and "45/108" in lines[0] and "never added together" in lines[0]
    flat = lambda text: " ".join(text.split())  # noqa: E731
    for name, text in (("console", advisor_report.summary(r)), ("markdown", advisor_report.markdown(r)), ("html", advisor_report.markdown(r))):
        assert "NOT USED" in flat(text) and "45/108" in flat(text), name
    assert "NOT USED" in json.dumps(advisor_report.validation_notes(r)) and r["validation"][1]["skipped"][0]["total"] == 108
    # the order does not matter: the smaller file loaded first is reported as superseded by the larger
    profile2 = dict(profile, validation=advisor_validate.load_many([second, first]))
    r2 = advisor.build(calls, stats, profile2, dict(GPU, manual=True), hw.MODELS)
    assert [(sk["successes"], sk["total"]) for v in r2["validation"] for sk in v["skipped"]] == [(45, 108)]
    assert "larger sample" in advisor_report.validation_notes(r2)[0] or "has a larger sample" in advisor_report.validation_notes(r2)[0]


def test_grammar_file_is_sent_to_an_openai_style_server_and_shown_in_the_preview(tmp_path, capsys):
    grammar = tmp_path / "labels.gbnf"
    grammar.write_text('root ::= "alpha" | "beta"\n')
    bodies = []

    def handler(path, headers, body):
        bodies.append(body)
        return 200, dict(choices=[dict(message=dict(content=model_answer(body["messages"][-1]["content"])), finish_reason="stop")],
                         usage=dict(prompt_tokens=11, completion_tokens=3))

    with fakeserver.serve(handler) as (base, seen):
        assert validate(tmp_path, base + "/v1", "--api", "openai", "--grammar-file", str(grammar), "--dry-run", yes=False) == 0
        assert "Decoding: the reply is limited by a grammar" in capsys.readouterr().out and not bodies
        assert validate(tmp_path, base + "/v1", "--api", "openai", "--grammar-file", str(grammar)) == 0
        assert bodies and all(b["grammar"] == 'root ::= "alpha" | "beta"\n' for b in bodies)
        assert validate(tmp_path, base, "--grammar-file", str(grammar), out="o2") == 2   # the default api is ollama: refused
    assert load(tmp_path)["pairs"]


def test_a_quality_check_measures_speed_and_the_answer_shows_it(tmp_path, monkeypatch, capsys):
    ticks = iter(range(0, 10_000_000, 2))   # every call takes two seconds of a clock that only moves when asked
    from onism import advisor_validate
    monkeypatch.setattr(advisor_validate, "_clock", lambda: next(ticks))
    with fakeserver.serve(respond()) as (base, seen):
        assert validate(tmp_path, base) == 0
    flows = load(tmp_path)["workflows"]
    assert flows and all(w["speed_calls"] == w["sampled"] for w in flows)
    assert all(w["output_tokens_per_second"] == 1.5 for w in flows)   # 3 reported output tokens in 2 seconds
    capsys.readouterr()
    path = tmp_path / "input.json"
    path.write_text(json.dumps(records(50)))
    assert cli.main(["analyze", str(path), "--monthly", "20", "--details", "--validation", str(tmp_path / "out" / "validation.json")]) == 0
    assert "Speed on this computer" in capsys.readouterr().out


def test_speed_lines_ignore_edited_values():
    from onism.advisor_report import speed_lines
    good = dict(id="w1", output_tokens_per_second=12.5, speed_calls=4, median_ms=900)
    bad = [dict(id="w2", output_tokens_per_second="fast", speed_calls=4), dict(id="w3", output_tokens_per_second=-1, speed_calls=4),
           dict(id="w4", output_tokens_per_second=9.0, speed_calls=True), dict(id="w5")]
    lines = speed_lines(dict(candidate=dict(route="local"), workflows=[good, *bad]))
    assert len(lines) == 1 and "12.5 output tokens a second over 4 calls, median call 0.9 s" in lines[0] and "MEASURED" in lines[0]
    fake = speed_lines(dict(candidate=dict(route="local"), provenance="simulated", workflows=[good]))
    assert "SIMULATED" in fake[0] and "MEASURED" not in fake[0]
