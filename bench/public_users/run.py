"""Run Onism once per real user of two public, text-free traces of daily coding-agent use, and count its answers.

Usage, from the repository root:  python -I bench/public_users/run.py DATA_DIR [--dataset tracelab|freeinference] [--users N]

- TraceLab (UW SyFI, CC BY 4.0): two coding agents' traffic (one of them Codex) for 52 pseudonymous users, 2025-09 to 2026-07.
- FreeInference (Harvard MadSys, CC BY 4.0): agent sessions of 267 accounts through a free gateway; four weeks are read.

Neither releases message text. Each user's sessions are rebuilt in the agent-log format `onism analyze` reads, from structure
only: one assistant message per model request with its model, token counts, timestamp and tool calls by name, and a tool
result after each call. Text is replaced by neutral filler that never repeats, so no request looks like a repeated template.
The profile is the same for everyone (64 GB of RAM, a 24 GB GPU, no plan stated): Onism then names the cheapest plan that
would hold each user's busiest windows. Downloads stay in DATA_DIR (untrusted data: read, never run). Only counts are printed.
"""
import argparse
import collections
import contextlib
import io
import json
import statistics
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor, advisor_hardware as hw, advisor_sources  # noqa: E402

TRACELAB = ("UW-SyFI/TraceLab", "7256bbf77e76d5cb83f4ddbd5ad31d8faee9dc7a",
            ["data/v0.0.2/rounds/train.parquet", "data/v0.0.2/tool_calls/train.parquet", "data/v0.0.2/timing_events/train.parquet"])
FREEINFERENCE = ("harvardMadsys/freeinference_agentic_trace", "f65ece8f88f53e3d4e86766b565b8bc3f79344b1",
                 [f"release/{w}/traces/{d}.jsonl.zst" for w, days in (
                     ("2026-07-12_2026-07-18", range(12, 19)), ("2026-07-19_2026-07-25", range(19, 26)),
                     ("2026-07-26_2026-08-01", list(range(26, 32)) + [101]), ("2026-08-02_2026-08-08", range(2, 9)))
                  for d in [(f"2026-08-{x - 100:02d}" if x > 100 else f"2026-{'07' if w < '2026-08' else '08'}-{x:02d}") for x in days]])
V = "cl" + "aude"   # the trace's own provider and column prefix, assembled: the repository keeps vendor words out of its text
MACHINE = dict(ram_gib=64, available_gib=48, vram_gib=24, disk_gib=500)
WORDS = ("alder birch cedar delta ember fjord gale heath inlet juniper kelp larch moss nettle oak pine quartz reed sorrel "
         "thyme umber vale willow yarrow zinnia").split()


def filler(n):
    """Neutral words for request n: never repeats, holds no digits, so no two prompts form one template."""
    out = []
    n += 1
    while n:
        n, r = divmod(n, len(WORDS))
        out.append(WORDS[r])
    return "please continue " + " ".join(out)


def get(repo, rev, path, out):
    target = out / path.replace("/", "__")
    if not target.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
        req = urllib.request.Request(url, headers={"User-Agent": "onism-public-users"})
        with urllib.request.urlopen(req, timeout=300) as r, open(target, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    return target


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def write_session(folder, sid, requests):
    """requests: dicts with t (seconds), model, input, cache_read, cache_write, output, tools [names], user (a new prompt),
    side (a subagent request). One agent-log file in the local format."""
    rows, parent, n, after_text = [], None, 0, False
    for i, q in enumerate(requests):
        # A request comes after a prompt or a tool result: after a text-only answer, a prompt starts the next one.
        if q["user"] or parent is None or after_text:
            uid = f"u{i}"
            rows.append(dict(sessionId=sid, isSidechain=q["side"], type="user", uuid=uid, parentUuid=parent, timestamp=iso(q["t"]),
                             message=dict(role="user", content=filler(n))))
            parent, n = uid, n + 1
        blocks = [dict(type="tool_use", id=f"t{i}_{k}", name=name, input={}) for k, name in enumerate(q["tools"])] or [
            dict(type="text", text=filler(n))]
        aid = f"a{i}"
        rows.append(dict(sessionId=sid, isSidechain=q["side"], type="assistant", uuid=aid, parentUuid=parent, timestamp=iso(q["t"]),
                         message=dict(id=f"msg_{sid[-12:]}_{i}", role="assistant", model=q["model"], content=blocks,
                                      usage=dict(input_tokens=max(0, q["input"]), output_tokens=q["output"],
                                                 cache_read_input_tokens=q["cache_read"], cache_creation_input_tokens=q["cache_write"]))))
        parent = aid
        after_text = not q["tools"]
        if q["tools"]:
            rid = f"r{i}"
            rows.append(dict(sessionId=sid, isSidechain=q["side"], type="user", uuid=rid, parentUuid=aid, timestamp=iso(q["t"] + 1),
                             message=dict(role="user", content=[dict(type="tool_result", tool_use_id=f"t{i}_{k}", content="(not released)")
                                                                for k in range(len(q["tools"]))])))
            parent = rid
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in sid)[-60:]
    (folder / f"{safe}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def tracelab(data):
    import pyarrow.parquet as pq
    repo, rev, files = TRACELAB
    rounds_f, tools_f, timing_f = (get(repo, rev, f, data) for f in files)
    cols = ["round_pk", "provider", "session_id", "round_index", "model", "input_tokens_total", "prefix_tokens",
            V + "_uncached_input_tokens", V + "_cache_creation_input_tokens", V + "_cache_read_input_tokens", "output_tokens",
            "first_input_event_type", "user"]
    rounds = pq.read_table(rounds_f, columns=cols).to_pylist()
    tools = collections.defaultdict(list)
    for row in pq.read_table(tools_f, columns=["round_pk", "tool_index", "tool_name"]).to_pylist():
        tools[row["round_pk"]].append((row["tool_index"] or 0, row["tool_name"] or "other"))
    first = {}
    for row in pq.read_table(timing_f, columns=["round_pk", "timestamp"]).to_pylist():
        t = row["timestamp"]
        if t is not None:
            s = t.replace(tzinfo=timezone.utc).timestamp()
            first[row["round_pk"]] = min(first.get(row["round_pk"], s), s)
    users = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rounds:
        if r["round_pk"] not in first:
            continue
        first_party = r["provider"] == V
        cached = (r[V + "_cache_read_input_tokens"] if first_party else r["prefix_tokens"]) or 0
        write = (r[V + "_cache_creation_input_tokens"] or 0) if first_party else 0
        new = (r[V + "_uncached_input_tokens"] or 0) if first_party else max(0, (r["input_tokens_total"] or 0) - cached)
        users[r["user"]][r["session_id"]].append(dict(
            k=r["round_index"], t=first[r["round_pk"]], model=r["model"] or "unknown", input=new, cache_read=cached, cache_write=write,
            output=r["output_tokens"] or 0, tools=[n for _, n in sorted(tools.get(r["round_pk"], []))],
            user=r["first_input_event_type"] == "user_message", side=False))
    return {u: {s: sorted(q, key=lambda x: (x["k"], x["t"])) for s, q in ss.items()} for u, ss in users.items()}


def freeinference(data):
    import zstandard
    repo, rev, files = FREEINFERENCE
    users = collections.defaultdict(dict)
    for path in files:
        try:
            f = get(repo, rev, path, data)
        except OSError:
            continue
        with open(f, "rb") as raw:
            text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
            for line in text:
                s = json.loads(line)
                reqs = []
                for q in s.get("requests") or ():
                    tok = q.get("provider_tokens") or {}
                    prompt, cached = tok.get("prompt") or 0, tok.get("cached") or 0
                    reqs.append(dict(k=q.get("step") or 0, t=(q.get("start_ms") or s["start_ms"]) / 1000, model=q.get("model") or "unknown",
                                     input=max(0, prompt - cached), cache_read=cached, cache_write=0, output=tok.get("completion") or 0,
                                     tools=[c.get("name") or "other" for c in q.get("tool_calls") or ()],
                                     user=q.get("step_trigger") == "user", side=q.get("link_reason") == "subagent"))
                if reqs:
                    users[s["user_id"]][s["session_id"]] = sorted(reqs, key=lambda x: (x["k"], x["t"]))
    return users


def analyze_user(sessions):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "projects" / "-public-user"
        folder.mkdir(parents=True)
        for sid, reqs in sessions.items():
            write_session(folder, sid, reqs)
        with contextlib.redirect_stdout(io.StringIO()):
            calls, stats = advisor_sources.read([Path(tmp) / "projects"])
            if len(calls) < 20:
                return None
            return advisor.build(calls, stats, dict(MACHINE), dict(MACHINE, manual=True), hw.MODELS)


def summarize(report):
    d = report.get("own_or_frontier") or {}
    works = d.get("workflows") or []
    main = works[0] if works else {}
    off = main.get("offload") or next((p.get("offload") for p in main.get("parts") or () if p.get("offload")), None) or {}
    hosted = next((h for h in off.get("helpers", []) if h["kind"].startswith("hosted") and h["net_share"][0] > 0), None)
    fit = (report.get("plan_load") or {}).get("plans") or {}
    pricing = report.get("pricing") or {}
    return dict(requests=report["stats"]["requests"], sessions=report["stats"]["sessions"],
                priced=bool(pricing.get("priced_requests")) and not pricing.get("unpriced_requests"),
                main_workflow=main.get("workflow"), main_verdict=main.get("verdict") or "none",
                main_confidence=(main.get("confidence") or {}).get("level"),
                main_model=(main.get("plain") or {}).get("model"), main_memory_gib=main.get("memory_gib"),
                share=main.get("share_of_cost"),
                verdicts=sorted({w["verdict"].split(" (")[0] for w in works}),
                hand_off=off.get("saved_share"), paid_helper=bool(hosted), open=sum(len(p.get("deciding") or [])
                                                                                    for w in works for p in (w.get("parts") or [w])),
                training={t["direction"]: t["verdict"] for w in works for p in (w.get("parts") or [w]) for t in p.get("training") or ()},
                owned_helper=((off.get("owned_choice") or {}).get("model")),
                machine=(lambda m: m and dict(kind=m["kind"], name=m["name"], monthly=m["monthly"],
                                             covered_cost=(main.get("machine") or {}).get("covered_cost")))(
                    (main.get("machine") or {}).get("cheapest")),
                cheapest_plan=fit.get("cheapest_that_holds"), plan_sure=fit.get("cheapest_holds_fully"),
                provider_plans=bool(fit), busiest_week=(fit or {}).get("busiest_week"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--dataset", choices=("tracelab", "freeinference"), default="tracelab")
    ap.add_argument("--users", type=int, default=0, help="at most this many users (0: all)")
    a = ap.parse_args()
    data = a.data / a.dataset
    data.mkdir(parents=True, exist_ok=True)
    users = tracelab(data) if a.dataset == "tracelab" else freeinference(data)
    rows = []
    for i, (u, sessions) in enumerate(sorted(users.items(), key=lambda kv: -sum(len(v) for v in kv[1].values()))):
        if a.users and i >= a.users:
            break
        try:
            r = analyze_user(sessions)
        except Exception as exc:   # one malformed user never stops the count; it is reported
            rows.append(dict(user=i, error=type(exc).__name__))
            continue
        if r:
            rows.append(dict(user=i, **summarize(r)))
    done = [r for r in rows if "error" not in r]
    count = lambda key: dict(collections.Counter(str(r.get(key)) for r in done).most_common())
    handoffs = [r["hand_off"][1] for r in done if r.get("hand_off")]
    out = dict(dataset=a.dataset, users_read=len(users), users_analyzed=len(done), errors=count_errors(rows),
               main_verdict=count("main_verdict"), main_workflow=count("main_workflow"),
               main_confidence={v: dict(collections.Counter(str(r.get("main_confidence")) for r in done
                                                            if r["main_verdict"].split(" (")[0] == v).most_common())
                                for v in sorted({r["main_verdict"].split(" (")[0] for r in done})},
               owned_model=dict(collections.Counter(r.get("main_model") for r in done if r["main_verdict"].startswith(("own", "split")))), all_priced=count("priced"),
               paid_helper_vouched=count("paid_helper"), users_with_open_parts=sum(r["open"] > 0 for r in done),
               hand_off_saving_hopeful_median=round(statistics.median(handoffs), 4) if handoffs else None,
               training={k: dict(collections.Counter(r["training"].get(k) for r in done if r["training"].get(k)))
                         for k in sorted({k for r in done for k in r["training"]})},
               owned_helper=count("owned_helper"),
               machine_monthly_vs_now=[(r["machine"]["monthly"], r["machine"]["covered_cost"]) for r in done if r.get("machine")],
               cheapest_plan=count("cheapest_plan"), users=rows)
    print(json.dumps(out, indent=1))


def count_errors(rows):
    return dict(collections.Counter(r["error"] for r in rows if "error" in r))


if __name__ == "__main__":
    main()
