"""Where a replayed call goes (stage 3). A backend turns a model id and a logged call into the model's text.

Three kinds, chosen per backend in the settings and per candidate:

    openai_chat   any server that speaks the Chat Completions shape: POST <base_url>/chat/completions with a Bearer key
    http_json     any other HTTP API: you write the request body and the path to the reply text (a template, below)
    command       a program on this machine: the request goes to its stdin as JSON, its stdout is the reply

A backend never returns anything that looks like an answer when it failed: it raises ReplayError, and the replay
records the call as an error that is not counted as scored. Keys are read from environment variables the settings name;
they are never stored, printed or written to a results file.

`http_json` template. The body is JSON in which a string that is exactly `${name}` is replaced by that value (of any
type) and a string that merely contains `${name}` has it spliced in (scalars only). Names: model, messages (all, with
system messages), messages_no_system, system (system messages joined), prompt (the last user message), temperature,
max_tokens. Header values may hold `${ENV:NAME}`, read from the environment when the backend is built. `response_text`
is a path (as in the log mapping) to the reply text, or to a list of parts that have `text`.

Request shapes of vendors other than the Chat Completions one are not built into onism, because onism has not been
checked against their current documentation. Write them as `http_json` and check them on a few calls with
`onism try` before a full run.
"""

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

from . import config as cfg
from . import webclient
from .errors import ConfigError, ReplayError
from .logs import Call

TYPES = ("openai_chat", "http_json", "command")
_KEYS = {
    "openai_chat": {"type", "base_url", "api_key_env", "timeout_seconds", "max_retries", "retry_wait_seconds", "extra_body"},
    "http_json": {"type", "url", "headers", "body", "response_text", "response_usage", "timeout_seconds", "max_retries", "retry_wait_seconds"},
    "command": {"type", "argv", "timeout_seconds"},
}
EXTRA_BODY_RESERVED = {"model", "messages", "temperature", "max_tokens", "stream"}
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_:]*)\}")
_sleep = time.sleep  # replaced in tests


class Reply(str):
    """The text of a model's reply, with the token counts the server reported for it (`usage`: None when it reported none).

    `usage` is {"input_tokens", "output_tokens", "reasoning_tokens"}: `output_tokens` is what the server bills as output
    and includes reasoning tokens; the other two are None when not reported. Nothing is estimated here."""

    usage = None

    def __new__(cls, text, usage=None):
        reply = super().__new__(cls, text)
        reply.usage = usage
        return reply


def _count(value, upper=None):
    """A reported token count, or None when it is not a non-negative whole number (or is above `upper`)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (upper is not None and value > upper):
        return None
    return value


def reported_usage(input_tokens, output_tokens, reasoning_tokens):
    """The usage of one reply from what the server reported, or None when it did not report the output tokens."""
    out = _count(output_tokens)
    if out is None:
        return None
    return {"input_tokens": _count(input_tokens), "output_tokens": out, "reasoning_tokens": _count(reasoning_tokens, upper=out)}


def replayed_messages(call):
    """The conversation as the model saw it: every logged message except assistant messages at the very end.

    Earlier assistant turns are part of the task, so a multi-turn call is replayed with them. A trailing assistant
    message is the logged answer itself, which some gateways append to the request; it is dropped so that no
    candidate is shown the answer it is graded against.
    """
    messages = list(call.messages)
    while messages and messages[-1][0] == "assistant":
        messages.pop()
    return [{"role": role, "content": content} for role, content in messages]


def _retry_settings(block, where):
    retries = block.get("max_retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ConfigError(f"{where}.max_retries must be an integer >= 0")
    wait = block.get("retry_wait_seconds", 0)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0:
        raise ConfigError(f"{where}.retry_wait_seconds must be a number >= 0")
    if retries and "retry_wait_seconds" not in block:
        raise ConfigError(f"{where}: with max_retries set, retry_wait_seconds must be set too")
    return retries, float(wait)


def _post_json(url, headers, payload, timeout, retries, wait):
    """POST JSON, parse the JSON reply. Retries a 429, a 5xx, a timeout or a refused connection, waiting
    `wait * 2**attempt` seconds; any other failure is final."""
    body = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=body, headers=webclient.with_user_agent({"Content-Type": "application/json", **headers}), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            reason = webclient.refusal_reason(exc)
            last = ReplayError(f"HTTP {exc.code} from the model server" + (f": {reason}" if reason else ""))
            if not (exc.code == 429 or 500 <= exc.code <= 599):
                raise last from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = ReplayError(f"model call failed: {type(exc).__name__}")
        except ValueError as exc:
            raise ReplayError("the model server's reply is not valid JSON") from exc
        if attempt < retries:
            _sleep(wait * 2**attempt)
    raise last


class OpenAICompatibleBackend:
    """Chat Completions over HTTP with the standard library. Point it at any server that speaks that API."""

    def __init__(self, base_url, api_key_env, timeout_seconds, max_retries=0, retry_wait_seconds=0, extra_body=None):
        key = os.environ.get(api_key_env, "")
        if not key:
            raise ConfigError(f"environment variable {api_key_env} is not set; replay needs a key for {base_url}")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = key
        self.timeout = timeout_seconds
        self.retries = max_retries
        self.wait = retry_wait_seconds
        self.extra_body = dict(extra_body or {})

    def complete(self, model, call, temperature, max_tokens):
        payload = {**self.extra_body, "model": model, "messages": replayed_messages(call), "temperature": temperature, "max_tokens": max_tokens}
        reply = _post_json(self.url, {"Authorization": "Bearer " + self._key}, payload, self.timeout, self.retries, self.wait)
        try:
            text = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ReplayError("the model server's reply has no choices[0].message.content") from exc
        if not isinstance(text, str):
            raise ReplayError("the model server's reply content is not text")
        if not text.strip():
            # nothing to compare: a model that spent its whole budget on reasoning, or one that called a tool in its own format
            reason = reply["choices"][0].get("finish_reason")
            hint = "; a reasoning model may have spent all of max_tokens on reasoning: raise replay.max_tokens" if reason == "length" else ""
            raise ReplayError(f"the model server's reply is empty (finish_reason {reason}){hint}")
        usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
        details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        return Reply(text, reported_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"), details.get("reasoning_tokens")))


def _render(node, values, where):
    if isinstance(node, str):
        whole = _PLACEHOLDER.fullmatch(node)
        if whole:
            return _value(whole.group(1), values, where)

        def splice(match):
            value = _value(match.group(1), values, where)
            if isinstance(value, (dict, list)):
                raise ConfigError(f"{where}: ${{{match.group(1)}}} is not text, so it can only stand alone as a whole value")
            return str(value)

        return _PLACEHOLDER.sub(splice, node)
    if isinstance(node, dict):
        return {key: _render(value, values, f"{where}.{key}") for key, value in node.items()}
    if isinstance(node, list):
        return [_render(value, values, where) for value in node]
    return node


def _value(name, values, where):
    if name not in values:
        raise ConfigError(f"{where}: unknown placeholder ${{{name}}}; known: {', '.join('${' + k + '}' for k in sorted(values))}")
    return values[name]


def _values(model, call, temperature, max_tokens):
    messages = replayed_messages(call)
    return {
        "model": model,
        "messages": messages,
        "messages_no_system": [m for m in messages if m["role"] != "system"],
        "system": "\n".join(m["content"] for m in messages if m["role"] == "system"),
        "prompt": call.prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def env_headers(headers):
    """Header values with every `${ENV:NAME}` replaced by that environment variable, read now. A missing or empty one stops the run."""
    out = {}
    for name, value in headers.items():
        def env(match, name=name):
            var = match.group(1)[4:]
            if not os.environ.get(var):
                raise ConfigError(f"environment variable {var} is not set; header {name!r} needs it")
            return os.environ[var]

        out[name] = re.sub(r"\$\{(ENV:[A-Za-z_][A-Za-z0-9_]*)\}", env, value)
    return out


class HttpJsonBackend:
    def __init__(self, url, headers, body, response_text, timeout_seconds, max_retries=0, retry_wait_seconds=0, response_usage=None):
        self.url, self.timeout, self.retries, self.wait = url, timeout_seconds, max_retries, retry_wait_seconds
        self.body, self.response_text = body, response_text
        self.response_usage = response_usage
        self.headers = env_headers(headers)
        # render once with stand-in values so an unknown placeholder stops the run before any call is made
        stand_in = Call("x", "m", "", "x", (("user", "x"),), "", 0, 0, None, "", None)
        _render(self.body, _values("m", stand_in, 0, 1), "body")

    def complete(self, model, call, temperature, max_tokens):
        from .ingest import get_path

        payload = _render(self.body, _values(model, call, temperature, max_tokens), "body")
        reply = _post_json(self.url, self.headers, payload, self.timeout, self.retries, self.wait)
        found, value = get_path(reply, self.response_text)
        if not found or value is None:
            raise ReplayError(f"the reply has nothing at '{self.response_text}'")
        if isinstance(value, list) and value and all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in value):
            value = "\n".join(p["text"] for p in value)
        if not isinstance(value, str):
            raise ReplayError(f"the value at '{self.response_text}' is not text")
        if self.response_usage is None:
            return value
        got = {}
        for name in ("input_tokens", "output_tokens", "reasoning_tokens"):
            path = self.response_usage.get(name)
            found, number = get_path(reply, path) if path else (False, None)
            got[name] = number if found else None
        return Reply(value, reported_usage(got["input_tokens"], got["output_tokens"], got["reasoning_tokens"]))


class CommandBackend:
    """A local program. It reads `{"model", "messages", "temperature", "max_tokens"}` as JSON on stdin and writes the
    reply on stdout (one trailing newline is removed). `{model}` in an argument is replaced by the model id. No shell
    is involved."""

    def __init__(self, argv, timeout_seconds):
        self.argv, self.timeout = list(argv), timeout_seconds

    def complete(self, model, call, temperature, max_tokens):
        request = json.dumps({"model": model, "messages": replayed_messages(call), "temperature": temperature, "max_tokens": max_tokens})
        argv = [a.replace("{model}", model) for a in self.argv]
        try:
            done = subprocess.run(argv, input=request, capture_output=True, text=True, timeout=self.timeout, encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            raise ReplayError("the command timed out") from exc
        except OSError as exc:
            raise ReplayError(f"the command could not be started ({type(exc).__name__})") from exc
        if done.returncode != 0:
            raise ReplayError(f"the command exited with status {done.returncode}")
        text = done.stdout
        return text[:-1] if text.endswith("\n") else text


def build_backend(name, block):
    """One backend from its settings block. Nothing is sent."""
    where = f"backends.{name}"
    if not isinstance(block, dict) or block.get("type") not in TYPES:
        raise ConfigError(f"{where} needs a 'type': one of {', '.join(TYPES)}")
    kind = block["type"]
    unknown = sorted(set(block) - _KEYS[kind])
    if unknown:
        raise ConfigError(f"{where} has keys {unknown} that a {kind} backend does not use; known: {', '.join(sorted(_KEYS[kind]))}")
    timeout = cfg.get_number({"b": block}, "b.timeout_seconds", low=1)
    if kind == "command":
        argv = block.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise ConfigError(f"{where}.argv must be a non-empty list of strings")
        return CommandBackend(argv, timeout)
    retries, wait = _retry_settings(block, where)
    if kind == "openai_chat":
        extra = block.get("extra_body", {})
        if not isinstance(extra, dict):
            raise ConfigError(f"{where}.extra_body must be an object")
        taken = sorted(set(extra) & EXTRA_BODY_RESERVED)
        if taken:
            raise ConfigError(f"{where}.extra_body sets {taken}, which onism sets itself from the replay settings")
        return OpenAICompatibleBackend(cfg.get({"b": block}, "b.base_url", str), cfg.get({"b": block}, "b.api_key_env", str), timeout, retries, wait, extra)
    headers = block.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ConfigError(f"{where}.headers must be an object of strings")
    if "body" not in block:
        raise ConfigError(f"{where} needs a 'body' template")
    usage = block.get("response_usage")
    if usage is not None:
        if not isinstance(usage, dict) or "output_tokens" not in usage or not set(usage) <= {"input_tokens", "output_tokens", "reasoning_tokens"}:
            raise ConfigError(f"{where}.response_usage must be an object with 'output_tokens' (a path in the reply) and optionally 'input_tokens' and 'reasoning_tokens'")
        for key, path in usage.items():
            if not isinstance(path, str) or not path:
                raise ConfigError(f"{where}.response_usage.{key} must be a path in the reply")
    return HttpJsonBackend(cfg.get({"b": block}, "b.url", str), headers, block["body"], cfg.get({"b": block}, "b.response_text", str), timeout, retries, wait, usage)


class Router:
    """Sends each candidate's calls to its own backend, with the model id the settings give it."""

    def __init__(self, routes):
        self.routes = routes  # candidate name -> (backend, model id)

    def complete(self, candidate, call, temperature, max_tokens):
        backend, model = self.routes[candidate]
        return backend.complete(model, call, temperature, max_tokens)


def backend_blocks(settings):
    """{backend name: settings block}: the `backends` object plus, when present, the older single `backend` block as
    'default' (type openai_chat)."""
    blocks = dict(settings.get("backends", {})) if isinstance(settings.get("backends", {}), dict) else None
    if blocks is None:
        raise ConfigError("setting 'backends' must be an object of backend name to settings")
    if "backend" in settings:
        if "default" in blocks:
            raise ConfigError("both 'backend' and backends.default are set; keep one")
        blocks["default"] = {"type": "openai_chat", **cfg.get(settings, "backend", dict)}
    return blocks


def backend_name_for(candidate, blocks):
    name = candidate.get("backend", "default")
    if name not in blocks:
        raise ConfigError(f"candidate {candidate['name']!r} uses backend {name!r}, which the settings do not define")
    return name


def build_router(settings, candidates):
    """A Router for these candidates. Builds each needed backend once; stops on a missing key before any call."""
    blocks = backend_blocks(settings)
    built, routes = {}, {}
    for cand in candidates:
        name = backend_name_for(cand, blocks)
        if name not in built:
            built[name] = build_backend(name, blocks[name])
        routes[cand["name"]] = (built[name], cand.get("model", cand["name"]))
    return Router(routes)


def build_named(settings, backend_name):
    """One backend by name (for the judge)."""
    blocks = backend_blocks(settings)
    if backend_name not in blocks:
        raise ConfigError(f"backend {backend_name!r} is not defined in the settings")
    return build_backend(backend_name, blocks[backend_name])
