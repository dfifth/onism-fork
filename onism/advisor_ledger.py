"""A counts-only request ledger: one row per request, with what the analysis needs and none of the text.

`onism ledger add PATHS --ledger DIR` reads histories the way `onism analyze` does (masking credential-like text), works out
each request's task signals while the text is still in memory, and appends one row per new request to `DIR/ledger.jsonl`.
`onism analyze DIR` then reads the ledger like any other history, so a history of any size gives an answer in seconds, and
adding to it later reads only what is new.

What a row keeps
    keyed digests of the request id, the session, the request's template and its answer (HMAC-SHA256 with a random key kept in
    `DIR/.key`, so the digests cannot be matched against guessed text without that file); the model id; the time; the token
    counts; the workflow label; whether credential-like text was masked; the tool name of a tool call; and the task signals:
    labels, cue, difficulty and flags. No prompt, answer, path, title or argument is written.

What it cannot keep
    Similarity clusters, per-request explanations (`--explain-labels`) and exact-match comparisons need the text, so a report
    read from a ledger has none. A request whose context was read in pieces (pages read a few at a time) is classified from the
    context in that piece.

Pages of cloud sessions, one at a time
    `onism ledger page FILE --session ID --ledger DIR` takes one event page as a session listing tool returned it (newest page
    first, then older ones), holds it in `DIR.pages/ID/` (beside the ledger, never inside it), and every few pages adds the held
    pages and deletes them, keeping only the oldest as context for the next, older page. It prints the cursor of the next older
    page, so an agent with a session listing tool can page a whole history into the ledger without holding it.

Saved pages of cloud sessions
    `add` also records, for every cloud session it reads pages of, the oldest and newest event id seen and whether older events
    remain (`DIR/cursors.json`), so the next page to read is known. That file holds session and event ids, never text, and stays
    in the ledger folder.
"""
import hashlib
import hmac
import json
import os
import secrets
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import advisor_tasks, advisor_webevents
from .errors import ConfigError
from .logs import Call
from .sessions import TOOL_CALL

VERSION = 1
MARK = "onism_ledger"
ROWS, KEY, CURSORS, RUNS, TURNS = "ledger.jsonl", ".key", "cursors.json", "runs.jsonl", "turns.jsonl"
SIDECARS = (KEY, CURSORS, RUNS, TURNS, CURSORS[:-5] + ".tmp")
SIGNAL_FIELDS = ("task", "labels", "cue", "difficulty", "reason", "routine", "sensitive", "tool_context", "correction", "external")
EXTRA_FIELDS = ("guess", "followup", "complex_steps", "harder")


def is_ledger(rows):
    return bool(rows) and isinstance(rows[0], dict) and rows[0].get(MARK) == VERSION


def _key(folder):
    path = folder / KEY
    if path.exists():
        value = bytes.fromhex(path.read_text().strip())
        if len(value) != 32:
            raise ConfigError(f"{path} is not a ledger key")
        return value
    value = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value.hex() + "\n")
    return value


def _digest(key, *parts):
    return hmac.new(key, "\x1f".join(map(str, parts)).encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:32]


def _tool(output):
    """The name of the first tool call in a turn (a sentence may come before it), or None."""
    if TOOL_CALL not in output:
        return None
    for line in output.splitlines():
        if line.startswith(TOOL_CALL):
            head = line[len(TOOL_CALL):].split(None, 1)
            return head[0][:120] if head else None
    return None


def row(call, sid, key):
    """The ledger row of one request. The text is read here and nowhere kept."""
    signals = advisor_tasks._signals(call, None)
    extra = signals.pop("_extra")
    template = advisor_tasks._template(call, signals["task"])
    tool = _tool(call.output)
    return {MARK: VERSION, "id": _digest(key, "id", sid, call.call_id), "session": _digest(key, "session", sid),
            "model": call.model, "ts": call.timestamp, "input": call.input_tokens, "output": call.output_tokens,
            "cached": call.cached_tokens, "write": call.cache_write_tokens, "write_1h": call.cache_write_1h_tokens,
            "estimated": call.tokens_estimated, "workflow": call.workflow, "accepted": call.accepted, "masked": call.masked,
            "tool": tool, "answer": _digest(key, "answer", call.output),
            "template": _digest(key, "template", json.dumps(template[1:], ensure_ascii=False)),
            "signals": {k: signals[k] for k in SIGNAL_FIELDS},
            "extra": {k: list(extra[k]) if k == "guess" and extra[k] else extra[k] for k in EXTRA_FIELDS}}


def to_call(r):
    """A Call that carries a row's counts and signals. Its text fields are stand-ins (digests), so it can never be replayed:
    its prompt is empty, which check-quality refuses."""
    answer = f"{TOOL_CALL}{r['tool']} #{r['answer']}" if r.get("tool") else f"#{r['answer']}"
    extra = dict(r["extra"], guess=tuple(r["extra"]["guess"]) if r["extra"].get("guess") else None)
    return Call(call_id=r["id"], model=r["model"], system="", prompt="", messages=(("user", "#" + r["template"]),), output=answer,
                input_tokens=r["input"], output_tokens=r["output"], timestamp=r["ts"], workflow=r["workflow"], accepted=r["accepted"],
                tokens_estimated=r["estimated"], cached_tokens=r["cached"], cache_write_tokens=r["write"],
                cache_write_1h_tokens=r["write_1h"], masked=r["masked"],
                signals=dict(row=dict(r["signals"]), extra=extra, template=r["template"], final=r.get("final", True)))


def _valid(r):
    ints = ("input", "output", "cached", "write", "write_1h")
    return (isinstance(r, dict) and r.get(MARK) == VERSION and isinstance(r.get("id"), str) and isinstance(r.get("session"), str)
            and isinstance(r.get("model"), str) and all(type(r.get(k)) is int and r[k] >= 0 for k in ints)
            and (r.get("ts") is None or isinstance(r["ts"], (int, float))) and isinstance(r.get("signals"), dict)
            and isinstance(r["signals"].get("task"), str) and r["signals"]["task"] in advisor_tasks._LABELS
            and isinstance(r.get("extra"), dict) and isinstance(r.get("template"), str) and isinstance(r.get("answer"), str))


def iter_rows(path, counts, limit):
    """The parsed lines of a ledger file; a line that is not JSON is counted as malformed. More than `limit` rows stop the read."""
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n >= limit:
                counts["limit_reached"] += 1
                return
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError:
                counts["malformed"] += 1


def read_rows(rows, counts):
    """(calls, session digests) of ledger rows; a row that is not a valid ledger row is counted as malformed and skipped."""
    calls, sids = [], []
    for r in rows:
        if not _valid(r):
            counts["malformed"] += 1
            continue
        calls.append(to_call(r))
        sids.append(r["session"])
    return calls, sids


def _add_turns(folder, key, turns):
    """Append the turn records not yet in DIR/turns.jsonl (counts only: time, output per model, keyed digests)."""
    path = folder / TURNS
    have = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            have = {json.loads(line)["id"] for line in f if line.strip()}
    new = []
    for t in turns:
        tid = _digest(key, "turn", t["session"], t["uuid"])
        if tid in have:
            continue
        have.add(tid)
        new.append(dict(id=tid, session=_digest(key, "session", t["session"]), uuid=tid, ts=t["ts"], since=t["since"],
                        cumulative=t["cumulative"]))
    with path.open("a", encoding="utf-8") as f:
        for t in new:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    os.chmod(path, 0o600)
    return len(new)


def corrected(calls, sids, folder):
    """The calls of a ledger with the output of every request that is not final taken from its turn's total (see
    advisor_webevents.apportion), using every turn the ledger holds."""
    path = Path(folder) / TURNS
    if not path.exists():
        return [replace(c, signals=dict(c.signals, snapshot=True)) if not c.signals.get("final", True) else c for c in calls]
    with path.open(encoding="utf-8") as f:
        turns = [json.loads(line) for line in f if line.strip()]
    fixed = advisor_webevents.apportion(
        [dict(session=s, ts=c.timestamp, model=c.model, output=c.output_tokens, final=c.signals.get("final", True))
         for c, s in zip(calls, sids)], turns)
    return [replace(c, output_tokens=f[0], tokens_estimated=True) if f else
            replace(c, signals=dict(c.signals, snapshot=True)) if not c.signals.get("final", True) else c
            for c, f in zip(calls, fixed)]


def _existing(folder):
    path = folder / ROWS
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def _pages(paths):
    """Per cloud session: (oldest event time, its page's first_id), (newest, last_id), and whether the oldest page said more remain."""
    found = {}
    for root in paths:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            for line in text.splitlines() or [text]:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    doc = json.loads(line)
                except ValueError:
                    continue
                page = doc.get("ccr") if isinstance(doc, dict) and isinstance(doc.get("ccr"), dict) else doc
                if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                    continue
                stamps = []
                sid = None
                for event in page["data"]:
                    _, body = advisor_webevents._kind(event) if isinstance(event, dict) else (None, None)
                    inner = (body or {}).get(advisor_webevents.CATCH) or {}
                    found_sid = inner.get("session_id")
                    # The service's id (on user events) names the session; assistant events carry the container's own.
                    if isinstance(found_sid, str) and (sid is None or (found_sid.startswith("session_") and not sid.startswith("session_"))):
                        sid = found_sid
                    stamp = inner.get("timestamp") or (event.get("created_at") if isinstance(event, dict) else None)
                    if isinstance(stamp, str):
                        stamps.append(stamp)
                if not sid or not stamps:
                    continue
                entry = found.setdefault(str(sid), dict(oldest=None, newest=None))
                low, high = min(stamps), max(stamps)
                if entry["oldest"] is None or low < entry["oldest"][0]:
                    entry["oldest"] = (low, page.get("first_id"), bool(page.get("has_more")))
                if entry["newest"] is None or high > entry["newest"][0]:
                    entry["newest"] = (high, page.get("last_id"))
    return found


def _update_cursors(folder, found):
    path = folder / CURSORS
    state = json.loads(path.read_text()) if path.exists() else {}
    for sid, entry in found.items():
        old = state.get(sid, {})
        if not old or entry["oldest"][0] < old.get("oldest_time", "~"):
            old.update(oldest_time=entry["oldest"][0], oldest_id=entry["oldest"][1], older_remaining=entry["oldest"][2])
        if entry["newest"][0] > old.get("newest_time", ""):
            old.update(newest_time=entry["newest"][0], newest_id=entry["newest"][1])
        state[sid] = old
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return state


def add(paths, folder):
    """Append the new requests of `paths` to the ledger in `folder` (created when missing). Returns the run's counts."""
    from . import advisor_sources
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = _key(folder)
    calls, stats = advisor_sources.read(paths)
    sids = stats.pop("_sessions")
    turns, finals, snapshots = stats.pop("_web_turns", []), stats.pop("_web_final", set()), stats.pop("_web_snapshots", {})
    web_ids = stats.pop("_web_ids", set())
    have = _existing(folder)
    new, run = [], Counter()
    for call, sid in zip(calls, sids):
        if call.signals is not None:   # a ledger read as input is already counted
            run["already_in_a_ledger"] += 1
            continue
        if call.call_id in snapshots:   # corrected from the turns of this read only; the ledger corrects it with all of them
            call = replace(call, output_tokens=snapshots[call.call_id], tokens_estimated=False)
        r = row(call, sid, key)
        # Only a request from cloud pages whose turn did not itemize it holds a snapshot output, to be corrected when read.
        r["final"] = call.call_id in finals or call.call_id not in web_ids
        if r["id"] in have:
            run["already_recorded"] += 1
            continue
        have.add(r["id"])
        new.append(r)
    with (folder / ROWS).open("a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    os.chmod(folder / ROWS, 0o600)
    run["turns_added"] = _add_turns(folder, key, turns)
    state = _update_cursors(folder, _pages([Path(p) for p in paths]))
    run.update(added=len(new), requests_read=len(calls), masked=sum(r["masked"] for r in new), sessions=len(set(sids)),
               not_read=stats.get("excluded", 0), ledger_rows=len(have))
    with (folder / RUNS).open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(run), sort_keys=True) + "\n")
    return dict(run), state


RESULTS = "final-usage.json"
CHUNK = 8   # pages held before they are added: enough context for a turn that spans a page edge, little memory


def _page_line(text):
    """The page JSON in a saved tool result: the whole text, or the line that starts with {"ccr"."""
    text = text.strip()
    if text.startswith("{"):
        try:
            doc = json.loads(text)
            if isinstance(doc, dict) and isinstance(doc.get("ccr"), dict):
                return doc
        except ValueError:
            pass
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith('{"ccr"'):
            return _joined(lines, i)
    raise ConfigError("no event page found (a JSON object with a 'ccr' page, or a line that starts with {\"ccr\")")


def _joined(lines, start):
    """The page that starts on line `start`. A tool may print a page whose text values hold raw line breaks over several lines,
    each indented like the first; they are joined back, and the indent of the first line is taken off every one."""
    indent = lines[start][:len(lines[start]) - len(lines[start].lstrip())]
    decoder = json.JSONDecoder(strict=False)
    parts = []
    for line in lines[start:]:
        parts.append(line[len(indent):] if indent and line.startswith(indent) else line)
        try:
            doc, end = decoder.raw_decode("\n".join(parts))
        except ValueError:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("ccr"), dict):
            return doc
    raise ConfigError("the event page is cut off: its JSON does not end")


def take_page(text, session, folder):
    """Hold one event page of `session` under `folder/pages/`, and add the held pages to the ledger every CHUNK pages and when
    the session has no older page. The oldest page stays held as context for the next, older one. Returns counts and the
    cursor for the next older page (None when there is none)."""
    folder = Path(folder)
    if not isinstance(session, str) or not session or "/" in session or session.startswith("."):
        raise ConfigError("--session must be the session id the page was listed for")
    doc = _page_line(text)
    page = doc["ccr"]
    if not isinstance(page.get("data"), list):
        raise ConfigError("the page has no event list")
    for event in page["data"]:
        for kind in (*advisor_webevents.KINDS, "result"):
            inner = (event.get(kind) or {}).get(advisor_webevents.CATCH) if isinstance(event, dict) else None
            if isinstance(inner, dict):
                inner["session_id"] = session   # the page was listed for this one session
    # Held pages hold the text, so they live beside the ledger (DIR.pages), never inside it, and are deleted once added.
    base = folder.parent / (folder.name + ".pages")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    held_dir = base / session
    held_dir.mkdir(mode=0o700, exist_ok=True)
    count = len(list(held_dir.glob("page-*.json")))
    stamp = max([p.stem for p in held_dir.glob("page-*.json")] or ["page-00000"])
    number = int(stamp.split("-")[1]) + (1 if count else 0)
    path = held_dir / f"page-{number:05d}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"ccr": page}, f)
    # A turn's result event holds the final usage of its requests and comes after them, so, paging newest first, it is read
    # pages before the requests it counts. Its usage (no text) is kept for the whole session and read with every chunk.
    results = [r for r in map(advisor_webevents.usage_only, page["data"]) if r]
    if results:
        kept = held_dir / RESULTS
        known = json.loads(kept.read_text())["ccr"]["data"] if kept.exists() else []
        fd = os.open(kept.with_suffix(".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"ccr": {"data": known + results}}, f)
        kept.with_suffix(".tmp").replace(kept)
    more = bool(page.get("has_more"))
    held = sorted(held_dir.glob("page-*.json"))
    run = None
    if not more or len(held) >= CHUNK:
        run, _ = add([held_dir], folder)
        keep = held[-1] if more else None
        for p in held:
            if p != keep:
                p.unlink()
        if not more:
            (held_dir / RESULTS).unlink(missing_ok=True)
            held_dir.rmdir()
    return dict(next_before=page.get("first_id") if more else None, done=not more, events=len(page["data"]),
                added=None if run is None else run["added"], pages_held=0 if not more else len(list(held_dir.glob("page-*.json"))))


def flush_held(session, folder):
    """Add what is held for `session` now, without waiting for a full chunk: an import ends here, and a sampled session may
    never reach its first event. The oldest page stays held as context for an older one read later; an event already added
    is never counted twice."""
    folder = Path(folder)
    held_dir = folder.parent / (folder.name + ".pages") / session
    held = sorted(held_dir.glob("page-*.json")) if held_dir.is_dir() else []
    if not held:
        return None
    run, _ = add([held_dir], folder)
    for p in held[:-1]:
        p.unlink()
    return run


def precomputed(call, override):
    """advisor_tasks' row for a ledger call: the stored signals, with a manual correction applied the same way."""
    stored = call.signals
    row = dict(stored["row"], labels=list(stored["row"]["labels"]))
    row["_extra"] = dict(stored["extra"])
    if override is not None:
        row.update(task=override, labels=[override], cue="manual correction",
                   reason=f"{override} (manual correction) · " + row["reason"].split(" · ", 1)[-1])
    return row


def register(sub):
    p = sub.add_parser("ledger", help="keep a counts-only ledger of your requests (no text), for fast analysis of a large history")
    ledger_sub = p.add_subparsers(dest="ledger_command", required=True)
    a = ledger_sub.add_parser("add", help="read histories offline and append one counts-only row per new request")
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--ledger", type=Path, required=True, help="the ledger folder (created when missing)")
    a.set_defaults(func=_cmd_add)
    g = ledger_sub.add_parser("page", help="hold one saved event page of a cloud session and add held pages to the ledger in chunks")
    g.add_argument("page", help="a file holding the page as the session tool returned it, or - for standard input")
    g.add_argument("--session", required=True, help="the session id the page was listed for")
    g.add_argument("--ledger", type=Path, required=True)
    g.add_argument("--delete", action="store_true", help="delete the page file once it is held (it holds the conversation text)")
    g.set_defaults(func=_cmd_page)
    i = ledger_sub.add_parser("import", help="add every saved event page in a folder: one subfolder per cloud session, named by "
                              "its session id, holding that session's page files")
    i.add_argument("folder", type=Path)
    i.add_argument("--ledger", type=Path, required=True)
    i.add_argument("--delete", action="store_true", help="delete each page file once it is held (they hold the conversation text)")
    i.set_defaults(func=_cmd_import)
    s = ledger_sub.add_parser("status", help="show the ledger's size and which cloud sessions have older events left to read")
    s.add_argument("--ledger", type=Path, required=True)
    s.set_defaults(func=_cmd_status)
    c = ledger_sub.add_parser("clean", help="delete the pages held beside the ledger as context (they hold conversation text)")
    c.add_argument("--ledger", type=Path, required=True)
    c.set_defaults(func=_cmd_clean)


def _cmd_add(a):
    missing = [str(x) for x in a.paths if not x.exists()]
    if missing:
        raise ConfigError("does not exist: " + ", ".join(missing[:3]))
    run, _ = add(a.paths, a.ledger)
    print(f"Requests added: {run['added']:,} of {run['requests_read']:,} read, from {run['sessions']:,} sessions"
          + (f"; {run['masked']:,} with credential-like text masked" if run.get("masked") else "") + ".")
    print(f"Ledger rows: {run['ledger_rows']:,}" + (f"; {run['not_read']:,} records could not be read" if run.get("not_read") else ""))
    return 0


def _cmd_page(a):
    if a.page == "-":
        text = sys.stdin.read()
    else:
        source = Path(a.page)
        if not source.is_file():
            raise ConfigError(f"does not exist: {a.page}")
        text = source.read_text(encoding="utf-8")
    result = take_page(text, a.session, a.ledger)
    if a.page != "-" and a.delete:
        Path(a.page).unlink()
    print(json.dumps(result, sort_keys=True))
    return 0


def _newest(path):
    """When a saved page was written, from its events: the latest event time on it, so pages are read newest first."""
    try:
        events = _page_line(path.read_text(encoding="utf-8"))["ccr"].get("data") or []
    except (ConfigError, ValueError, OSError, KeyError, TypeError):
        return ""
    return max((str(e.get("created_at") or "") for e in events if isinstance(e, dict)), default="")


def import_folder(folder, ledger, delete=False):
    """Every session's saved pages, newest first, through take_page. `folder` holds one subfolder per session (its name is
    the session id the pages were listed for). Returns one summary per session."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ConfigError(f"not a folder: {folder}")
    out = {}
    for session in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        pages = sorted((p for p in session.iterdir() if p.is_file() and p.suffix in (".json", ".txt")), key=_newest, reverse=True)
        added, last = 0, None
        for page in pages:
            last = take_page(page.read_text(encoding="utf-8"), session.name, ledger)
            added += last["added"] or 0
            if delete:
                page.unlink()
        if last and not last["done"]:
            flushed = flush_held(session.name, ledger)
            added += (flushed or {}).get("added") or 0
        if delete and session.exists() and not any(session.iterdir()):
            session.rmdir()
        out[session.name] = dict(pages=len(pages), added=added, done=bool(last and last["done"]),
                                 next_before=last["next_before"] if last else None)
    if not out:
        raise ConfigError(f"no session subfolders in {folder}: put each session's pages in a folder named by its session id")
    return out


def _cmd_import(a):
    result = import_folder(a.folder, a.ledger, a.delete)
    done = sum(r["done"] for r in result.values())
    print(f"Sessions imported: {len(result)}; read to their first event: {done}; with older pages still to save: "
          f"{len(result) - done}")
    print(f"Requests added: {sum(r['added'] for r in result.values()):,}")
    for sid, r in result.items():
        if not r["done"]:
            print(f"  {sid}: older events remain; for them, save the page before event {r['next_before']} and import again")
    return 0


def _cmd_clean(a):
    """Delete DIR.pages: the newest-read oldest page of each sampled session, kept only as context for an older page. The
    ledger keeps every count; an older page read later still adds, without the context for a turn at the page edge."""
    held = a.ledger.parent / (a.ledger.name + ".pages")
    if not held.is_dir():
        print("No held pages.")
        return 0
    files = [p for p in held.rglob("*") if p.is_file()]
    for p in files:
        p.unlink()
    for d in sorted((p for p in held.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        d.rmdir()
    held.rmdir()
    print(f"Deleted {len(files)} held page files.")
    return 0


def _cmd_status(a):
    folder = a.ledger
    if not (folder / ROWS).exists():
        raise ConfigError(f"no ledger in {folder}")
    rows = len(_existing(folder))
    state = json.loads((folder / CURSORS).read_text()) if (folder / CURSORS).exists() else {}
    print(f"Ledger rows: {rows:,}")
    print(f"Cloud sessions with pages read: {len(state)}; with older events still to read: "
          f"{sum(bool(v.get('older_remaining')) for v in state.values())}")
    return 0
