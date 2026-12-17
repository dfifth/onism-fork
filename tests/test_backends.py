"""Backends other than Chat Completions: a templated HTTP API, a local command, retries, and routing per candidate."""

import json
import sys

import pytest

from onism import backends, logs
from onism.errors import ConfigError, ReplayError

import fakeserver


def make_call(messages=None, **over):
    raw = {"id": "c1", "model": "m", "messages": messages or [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q1"}],
           "output": "ref", "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    raw.update(over)
    return logs.parse_line(json.dumps(raw), 1)


@pytest.fixture(autouse=True)
def local_no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "localhost")
    monkeypatch.setenv("NO_PROXY", "localhost")


BODY = {"model": "${model}", "max_tokens": "${max_tokens}", "temperature": "${temperature}", "system": "${system}",
        "messages": "${messages_no_system}", "note": "ask: ${prompt}"}


def http_block(url, **over):
    block = {"type": "http_json", "url": url + "/v1/messages", "headers": {"x-api-key": "${ENV:ONISM_TEST_KEY}", "version": "2023-06-01"},
             "body": BODY, "response_text": "content.0.text", "timeout_seconds": 5}
    block.update(over)
    return block


def test_http_json_renders_the_template_sends_the_headers_and_reads_the_reply(monkeypatch):
    monkeypatch.setenv("ONISM_TEST_KEY", "secret-for-this-test")
    with fakeserver.serve(lambda path, headers, body: (200, {"content": [{"type": "text", "text": "echo:" + body["note"]}]})) as (url, seen):
        backend = backends.build_backend("x", http_block(url))
        assert backend.complete("big-model", make_call(), 0, 32) == "echo:ask: q1"
    sent = seen[0]
    assert sent["path"] == "/v1/messages" and sent["headers"]["x-api-key"] == "secret-for-this-test" and sent["headers"]["version"] == "2023-06-01"
    assert sent["body"] == {"model": "big-model", "max_tokens": 32, "temperature": 0, "system": "Be brief.",
                            "messages": [{"role": "user", "content": "q1"}], "note": "ask: q1"}


def test_the_reply_may_be_a_list_of_text_parts_and_anything_else_is_an_error(monkeypatch):
    monkeypatch.setenv("ONISM_TEST_KEY", "k")
    payloads = iter([{"content": [{"text": "a"}, {"text": "b"}]}, {"content": []}, {"other": 1}, {"content": {"x": 1}}])
    with fakeserver.serve(lambda *a: (200, next(payloads))) as (url, _):
        backend = backends.build_backend("x", http_block(url, response_text="content"))
        assert backend.complete("m", make_call(), 0, 8) == "a\nb"
        for fragment in ("is not text", "nothing at 'content'", "is not text"):
            with pytest.raises(ReplayError, match=fragment):
                backend.complete("m", make_call(), 0, 8)


def test_a_missing_key_an_unknown_placeholder_and_a_splice_of_a_list_stop_before_any_call(monkeypatch):
    monkeypatch.delenv("ONISM_TEST_KEY", raising=False)
    with pytest.raises(ConfigError, match="ONISM_TEST_KEY"):
        backends.build_backend("x", http_block("http://localhost:9"))
    monkeypatch.setenv("ONISM_TEST_KEY", "k")
    with pytest.raises(ConfigError, match=r"unknown placeholder \$\{modle\}"):
        backends.build_backend("x", http_block("http://localhost:9", body={"model": "${modle}"}))
    with pytest.raises(ConfigError, match="can only stand alone"):
        backends.build_backend("x", http_block("http://localhost:9", body={"text": "see ${messages}"}))


def test_the_key_never_reaches_a_result(monkeypatch):
    monkeypatch.setenv("ONISM_TEST_KEY", "secret-for-this-test")
    with fakeserver.serve(lambda *a: (500, {})) as (url, _):
        backend = backends.build_backend("x", http_block(url))
        with pytest.raises(ReplayError) as caught:
            backend.complete("m", make_call(), 0, 8)
    assert "secret-for-this-test" not in str(caught.value) and "HTTP 500" in str(caught.value)


def test_retries_wait_longer_each_time_and_only_for_errors_that_can_pass(monkeypatch):
    monkeypatch.setenv("ONISM_TEST_KEY", "k")
    waits = []
    monkeypatch.setattr(backends, "_sleep", waits.append)
    statuses = iter([429, 503, 200])
    with fakeserver.serve(lambda *a: (lambda s: (s, {"content": [{"text": "ok"}]}))(next(statuses))) as (url, seen):
        backend = backends.build_backend("x", http_block(url, max_retries=3, retry_wait_seconds=2))
        assert backend.complete("m", make_call(), 0, 8) == "ok"
    assert len(seen) == 3 and waits == [2, 4]
    waits.clear()
    with fakeserver.serve(lambda *a: (400, {})) as (url, seen):
        backend = backends.build_backend("x", http_block(url, max_retries=3, retry_wait_seconds=2))
        with pytest.raises(ReplayError, match="HTTP 400"):
            backend.complete("m", make_call(), 0, 8)
    assert len(seen) == 1 and waits == []
    with fakeserver.serve(lambda *a: (500, {})) as (url, seen):
        backend = backends.build_backend("x", http_block(url, max_retries=2, retry_wait_seconds=1))
        with pytest.raises(ReplayError, match="HTTP 500"):
            backend.complete("m", make_call(), 0, 8)
    assert len(seen) == 3 and waits == [1, 2]                    # three attempts, a wait between each pair and none after the last


def test_retry_settings_are_checked():
    for block, fragment in (({"max_retries": -1}, "integer >= 0"), ({"max_retries": 2}, "retry_wait_seconds must be set"),
                            ({"max_retries": 1, "retry_wait_seconds": -1}, "number >= 0")):
        with pytest.raises(ConfigError, match=fragment):
            backends._retry_settings(block, "b")


ECHO = [sys.executable, "-c", "import json,sys; r=json.load(sys.stdin); print(r['model'] + ':' + r['messages'][-1]['content'] + ':' + str(r['max_tokens']))"]


def test_a_command_gets_the_request_on_stdin_and_its_stdout_is_the_reply():
    backend = backends.build_backend("local", {"type": "command", "argv": ECHO, "timeout_seconds": 20})
    assert backend.complete("tiny", make_call(), 0, 7) == "tiny:q1:7"
    assert backend.complete("tiny", make_call([{"role": "user", "content": "q"}, {"role": "assistant", "content": "logged answer"}]), 0, 7) == "tiny:q:7"


def test_a_command_that_fails_times_out_or_is_missing_is_an_error_not_an_answer():
    fail = backends.build_backend("c", {"type": "command", "argv": [sys.executable, "-c", "import sys; sys.exit(3)"], "timeout_seconds": 20})
    with pytest.raises(ReplayError, match="status 3"):
        fail.complete("m", make_call(), 0, 8)
    slow = backends.build_backend("c", {"type": "command", "argv": [sys.executable, "-c", "import time; time.sleep(30)"], "timeout_seconds": 1})
    with pytest.raises(ReplayError, match="timed out"):
        slow.complete("m", make_call(), 0, 8)
    missing = backends.build_backend("c", {"type": "command", "argv": ["/no/such/program"], "timeout_seconds": 5})
    with pytest.raises(ReplayError, match="could not be started"):
        missing.complete("m", make_call(), 0, 8)


def test_an_argument_may_carry_the_model_id_and_no_shell_is_involved():
    argv = [sys.executable, "-c", "import sys; print(sys.argv[1])", "{model};echo injected"]
    backend = backends.build_backend("c", {"type": "command", "argv": argv, "timeout_seconds": 20})
    assert backend.complete("tiny", make_call(), 0, 8) == "tiny;echo injected"


@pytest.mark.parametrize(
    "block,fragment",
    [
        ({"type": "carrier-pigeon"}, "needs a 'type'"),
        ("openai_chat", "needs a 'type'"),
        ({"type": "command", "argv": [], "timeout_seconds": 5}, "non-empty list"),
        ({"type": "command", "argv": ["x"], "timeout_seconds": 5, "url": "u"}, "that a command backend does not use"),
        ({"type": "command", "argv": ["x"]}, "timeout_seconds"),
        ({"type": "http_json", "url": "u", "response_text": "a", "timeout_seconds": 5}, "needs a 'body'"),
        ({"type": "http_json", "url": "u", "body": {}, "response_text": "a", "timeout_seconds": 5, "headers": {"a": 1}}, "object of strings"),
        ({"type": "openai_chat", "base_url": "u", "timeout_seconds": 5}, "api_key_env"),
    ],
)
def test_a_backend_block_that_cannot_work_is_refused(block, fragment):
    with pytest.raises(ConfigError, match=fragment):
        backends.build_backend("b", block)


def test_each_candidate_goes_to_its_own_backend_with_its_own_model_id(monkeypatch):
    monkeypatch.setenv("ONISM_TEST_KEY", "k")
    settings = {
        "backend": {"base_url": "http://localhost:9/v1", "api_key_env": "ONISM_TEST_KEY", "timeout_seconds": 5},
        "backends": {"local": {"type": "command", "argv": ECHO, "timeout_seconds": 20}},
    }
    candidates = [{"name": "tiny-local", "backend": "local", "model": "tiny-v2"}, {"name": "hosted"}]
    router = backends.build_router(settings, candidates)
    assert router.complete("tiny-local", make_call(), 0, 5) == "tiny-v2:q1:5"
    assert isinstance(router.routes["hosted"][0], backends.OpenAICompatibleBackend) and router.routes["hosted"][1] == "hosted"
    with pytest.raises(ConfigError, match="uses backend 'nope'"):
        backends.build_router(settings, [{"name": "x", "backend": "nope"}])
    with pytest.raises(ConfigError, match="both 'backend' and backends.default"):
        backends.build_router({**settings, "backends": {"default": {}}}, candidates)
    with pytest.raises(ConfigError, match="object of backend name"):
        backends.build_router({"backends": []}, candidates)
