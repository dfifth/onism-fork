"""Pull sessions from where they live into a folder (`onism collect`, and the first step of `onism auto`).

A session that lives in the cloud is not a file yet. A source in the settings says how to get it:

    http_json   GET or POST a URL that answers with JSON, optionally page by page
    command     a program on this machine that prints the sessions as JSON or JSON Lines

Whatever a source returns is written, record by record and as it came, to `<folder>/<source name>/<hash>.jsonl`. The
name is the hash of the content, so pulling again writes nothing new when nothing changed, and a file that was
written is never touched again (it is made read-only). A line of the pull is added to `<folder>/.collect/<name>.jsonl`:
when, from where (host and path, never the query), how many records, which file. Folders that start with a dot are not
read as logs. Header values with `${ENV:NAME}` are read from the environment when the pull starts and are never written
anywhere.

Nothing is cut short quietly. More pages than `max_pages`, an empty answer, a reply that is not JSON, a record that is
not an object: each stops the run and names the source. Nothing is written for a source that failed.

onism does not know any vendor's API. The shape of a source's answer is whatever it is; `records_path` says where the
list of records is in it, and the reader recognises each file's shape afterwards.
"""

import hashlib
import ipaddress
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg
from . import ingest
from . import webclient
from .backends import env_headers
from .errors import CollectError, ConfigError, IntegrityError

TYPES = ("http_json", "command")
KEYS = {
    "http_json": {"type", "name", "url", "method", "headers", "params", "body", "records_path", "pagination", "timeout_seconds", "max_retries", "retry_wait_seconds"},
    "command": {"type", "name", "argv", "format", "records_path", "timeout_seconds"},
}
PAGINATION = {
    "none": {"type"},
    "cursor": {"type", "cursor_param", "next_cursor_path", "max_pages"},
    "page": {"type", "page_param", "first_page", "max_pages"},
}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
WHOLE_REPLY = "$"
_sleep = time.sleep  # replaced in tests


def load_sources(settings):
    """The validated source blocks, in order. Nothing is contacted."""
    sources = cfg.get(settings, "sources", list)
    if not sources:
        raise ConfigError("sources is an empty list; leave it out when there is nothing to pull")
    seen, out = set(), []
    for i, block in enumerate(sources):
        where = f"sources[{i}]"
        if not isinstance(block, dict):
            raise ConfigError(f"{where} must be an object")
        for key, value in block.items():
            if value is None:
                raise ConfigError(f"{where}.{key} is not filled in (it is null)")
        name = cfg.get({where: block}, f"{where}.name", str)
        if not NAME.match(name):
            raise ConfigError(f"{where}.name {name!r} must be letters, digits, '.', '_' or '-' (it becomes a folder name)")
        if name in seen:
            raise ConfigError(f"two sources are called {name!r}")
        seen.add(name)
        kind = block.get("type")
        if kind not in TYPES:
            raise ConfigError(f"{where} ({name}) needs a 'type': one of {', '.join(TYPES)}")
        unknown = sorted(set(block) - KEYS[kind])
        if unknown:
            raise ConfigError(f"{where} ({name}) has keys {unknown} that a {kind} source does not use; known: {', '.join(sorted(KEYS[kind]))}")
        cfg.get_number({where: block}, f"{where}.timeout_seconds", low=1)
        _check_records_path(block, where, required=kind == "http_json" or block.get("format") == "json")
        (_check_http if kind == "http_json" else _check_command)(block, where)
        out.append(block)
    return out


def _is_this_machine(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_records_path(block, where, required):
    if "records_path" not in block:
        if required:
            raise ConfigError(f"{where} lacks 'records_path': the path to the list of records in the answer, or '{WHOLE_REPLY}' when the answer is the list")
        return
    path = block["records_path"]
    if path != WHOLE_REPLY:
        ingest._check_path(path, f"{where}.records_path")


def _check_command(block, where):
    argv = block.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise ConfigError(f"{where}.argv must be a non-empty list of strings")
    if cfg.get({where: block}, f"{where}.format", str) not in ("json", "jsonl"):
        raise ConfigError(f"{where}.format must be 'json' or 'jsonl'")


def _check_http(block, where):
    url = cfg.get({where: block}, f"{where}.url", str)
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(f"{where}.url must start with https:// (or http:// for this machine)")
    if parts.query:
        raise ConfigError(f"{where}.url must not carry a query; put it in 'params', so that nothing secret is written to the manifest")
    headers = block.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
        raise ConfigError(f"{where}.headers must be an object of strings")
    if headers and parts.scheme == "http" and not _is_this_machine(parts.hostname):
        raise ConfigError(f"{where}: headers (usually a key) would be sent in the clear over http; use https")
    if cfg.get({where: block}, f"{where}.method", str) not in ("GET", "POST"):
        raise ConfigError(f"{where}.method must be 'GET' or 'POST'")
    params = block.get("params", {})
    if not isinstance(params, dict) or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in params.values()):
        raise ConfigError(f"{where}.params must be an object of strings and numbers")
    if "body" in block and block["method"] != "POST":
        raise ConfigError(f"{where}.body is for method 'POST'")
    retries = block.get("max_retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ConfigError(f"{where}.max_retries must be an integer >= 0")
    if retries and "retry_wait_seconds" not in block:
        raise ConfigError(f"{where}: with max_retries set, retry_wait_seconds must be set too")
    wait = block.get("retry_wait_seconds", 0)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0:
        raise ConfigError(f"{where}.retry_wait_seconds must be a number >= 0")
    pagination = cfg.get({where: block}, f"{where}.pagination", dict)
    kind = pagination.get("type")
    if kind not in PAGINATION:
        raise ConfigError(f"{where}.pagination.type must be one of {', '.join(PAGINATION)}")
    unknown = sorted(set(pagination) - PAGINATION[kind])
    if unknown:
        raise ConfigError(f"{where}.pagination has keys {unknown} that '{kind}' does not use; known: {', '.join(sorted(PAGINATION[kind]))}")
    for key in sorted(PAGINATION[kind] - {"type"}):
        cfg.get({where: block}, f"{where}.pagination.{key}", (int, float) if key in ("max_pages", "first_page") else str)
    if kind != "none":
        cfg.get_number({where: block}, f"{where}.pagination.max_pages", low=1)
        if kind == "cursor":
            ingest._check_path(pagination["next_cursor_path"], f"{where}.pagination.next_cursor_path")
        else:
            first = pagination["first_page"]
            if isinstance(first, bool) or first not in (0, 1):
                raise ConfigError(f"{where}.pagination.first_page must be 0 or 1")


# ---- fetching ---------------------------------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key in the headers to an address nobody wrote in the settings."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _request(block, query, headers, budget=None, trace=None):
    """One request; the parsed JSON of the answer. Retries a 429, a 5xx, a timeout or a refused connection."""
    name = block["name"]
    url = block["url"]
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = json.dumps(block["body"]).encode("utf-8") if "body" in block else None
    retries, wait = block.get("max_retries", 0), block.get("retry_wait_seconds", 0)
    last = None
    for attempt in range(retries + 1):
        if trace is not None:
            trace["requests"] = trace.get("requests", 0) + 1
        request = urllib.request.Request(url, data=data, headers=webclient.with_user_agent({"Accept": "application/json", **({"Content-Type": "application/json"} if data else {}), **headers}), method=block["method"])
        try:
            with _OPENER.open(request, timeout=block["timeout_seconds"]) as response:
                if budget is None:
                    return json.load(response)
                raw = response.read(budget[0] + 1)
                budget[0] -= len(raw)
                if budget[0] < 0:
                    raise CollectError("Source exceeds the analysis byte limit. Narrow the export window.")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            hint = " (onism does not follow redirects: a key in the headers would go to the new address; put the final url in the settings)" if 300 <= exc.code < 400 else ""
            reason = webclient.refusal_reason(exc)
            last = CollectError(f"{name}: HTTP {exc.code} from the source" + (f": {reason}" if reason else "") + hint)
            if not (exc.code == 429 or 500 <= exc.code <= 599):
                raise last from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = CollectError(f"{name}: the request failed ({type(exc).__name__})")
        except ValueError as exc:
            raise CollectError(f"{name}: the answer is not valid JSON") from exc
        if attempt < retries:
            _sleep(wait * 2**attempt)
    raise last


def _records(reply, path, name):
    if path == WHOLE_REPLY:
        found, value = True, reply
    else:
        found, value = ingest.get_path(reply, path)
    if not found or not isinstance(value, list):
        raise CollectError(f"{name}: there is no list of records at '{path}' in the answer")
    for n, record in enumerate(value, start=1):
        if not isinstance(record, dict):
            raise CollectError(f"{name}: record {n} is not a JSON object")
    return value


def _fetch_http(block, max_bytes=None, trace=None):
    budget = [max_bytes] if max_bytes is not None else None
    name, pagination = block["name"], block["pagination"]
    headers = env_headers(block.get("headers", {}))
    params = dict(block.get("params", {}))
    records, kind = [], pagination["type"]
    limit = 1 if kind == "none" else int(pagination["max_pages"])
    cursor, page = None, pagination.get("first_page")
    more = False
    for _ in range(limit):
        query = dict(params)
        if kind == "cursor" and cursor is not None:
            query[pagination["cursor_param"]] = cursor
        if kind == "page":
            query[pagination["page_param"]] = page
        reply = _request(block, query, headers, budget, trace)
        got = _records(reply, block["records_path"], name)
        records.extend(got)
        if kind == "cursor":
            found, nxt = ingest.get_path(reply, pagination["next_cursor_path"])
            more = bool(found and nxt not in (None, ""))
            if isinstance(nxt, (dict, list, bool)):
                raise CollectError(f"{name}: the next cursor at '{pagination['next_cursor_path']}' is not a string or a number")
            cursor = nxt
        elif kind == "page":
            more = bool(got)
            page += 1
        if not more:
            break
    if more:
        raise CollectError(
            f"{name}: there are more pages after max_pages={limit}. Raise max_pages or narrow the query with 'params'; "
            "onism will not write part of what a source holds as if it were all of it"
        )
    return records


def _fetch_command(block):
    name = block["name"]
    try:
        done = subprocess.run(block["argv"], capture_output=True, text=True, timeout=block["timeout_seconds"], encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        raise CollectError(f"{name}: the command timed out") from exc
    except OSError as exc:
        raise CollectError(f"{name}: the command could not be started ({type(exc).__name__})") from exc
    if done.returncode != 0:
        raise CollectError(f"{name}: the command exited with status {done.returncode}")
    try:
        if block["format"] == "jsonl":
            return _records([json.loads(line) for line in done.stdout.splitlines() if line.strip()], WHOLE_REPLY, name)
        return _records(json.loads(done.stdout), block["records_path"], name)
    except ValueError as exc:
        raise CollectError(f"{name}: the command's output is not valid {block['format']}") from exc


def origin(block):
    """scheme://host[:port] of an HTTP source and nothing else: no user, path, query or header."""
    parts = urllib.parse.urlsplit(block["url"])
    host = parts.hostname or ""
    host = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{parts.scheme}://{host}" + (f":{port}" if port else "")


def fetch(block, *, max_bytes=None, trace=None):
    """The records a source holds now, as parsed JSON objects. Raises CollectError when it cannot say.

    `trace`, when given, receives the number of HTTP requests made (retries included)."""
    records = _fetch_http(block, max_bytes, trace) if block["type"] == "http_json" else _fetch_command(block)
    if not records:
        raise CollectError(f"{block['name']}: the source returned no records. If that is true, there is nothing to analyse; if not, check records_path and params")
    return records


# ---- writing ----------------------------------------------------------------------------------------------------


def _where(block):
    if block["type"] == "command":
        return block["argv"][0]
    parts = urllib.parse.urlsplit(block["url"])
    return f"{parts.hostname}{parts.path}"


def write_pull(block, records, folder, now=None):
    """Write one pull. Returns {"source", "file", "records", "sha256", "status": "written" | "unchanged"}."""
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in records)
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    name = block["name"]
    target_dir = Path(folder) / name
    if target_dir.exists() and not target_dir.is_dir():
        raise CollectError(f"{target_dir} exists and is not a folder; a source writes into a folder of its own name")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{digest[:16]}.jsonl"
    if target.exists():
        if target.read_bytes() != raw:
            raise IntegrityError(f"{target} exists and differs from what the source returned now; two contents with one hash name should not exist")
        status = "unchanged"
    else:
        partial = target.with_suffix(".part")
        partial.write_bytes(raw)
        os.chmod(partial, 0o444)
        os.replace(partial, target)
        status = "written"
    manifest = Path(folder) / ".collect"
    manifest.mkdir(exist_ok=True)
    line = {
        "pulled_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": name, "type": block["type"], "from": _where(block),
        "file": f"{name}/{target.name}", "records": len(records), "sha256": digest, "status": status,
    }
    with open(manifest / f"{name}.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
    return {"source": name, "file": line["file"], "records": len(records), "sha256": digest, "status": status}


def collect_all(settings, folder, only=None):
    """Pull every source (or the named ones) into `folder`. Every source is fetched before any is written, so a failure
    in the second leaves the folder as the first run left it."""
    blocks = load_sources(settings)
    if only:
        missing = sorted(set(only) - {b["name"] for b in blocks})
        if missing:
            raise ConfigError(f"no source named {', '.join(missing)}; the settings have: {', '.join(b['name'] for b in blocks)}")
        blocks = [b for b in blocks if b["name"] in only]
    Path(folder).mkdir(parents=True, exist_ok=True)
    fetched = [(block, fetch(block)) for block in blocks]
    return [write_pull(block, records, folder) for block, records in fetched]
