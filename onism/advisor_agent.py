"""Agent-traffic profile built from structure only: no prompt, answer or tool-argument text is stored or used.

A coding agent's turns are mostly tool calls whose content decides little about which model could do them, so the task
labels (written for chat prompts) say almost nothing here. This profile describes the shape of the traffic instead:
how many requests are tool calls, how long a tool loop runs before the model speaks, how often an edit is followed by
a run, how much context grows, and what each turn costs in tokens. It routes nothing: agent work stays on the
original model unless a measured quality check (onism check-quality) says otherwise.
"""
import hashlib
import re
import statistics
from collections import Counter, defaultdict

CALL = "[tool call] "
RESULT = "[tool result]"
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,40}")
EDIT = re.compile(r"(?i)(edit|write|patch|replace|create|insert|notebook)")
RUN = re.compile(r"(?i)(bash|shell|exec|run|command|terminal|test)")
MIN_REQUESTS = 20
MIN_SHARE = 0.5


def _tool(output):
    """The tool name of the first tool call in a replayed turn, or None. Agents often write a sentence before the call, so
    the call is looked for on every line, not only the first. Only the name is read, never the arguments."""
    if CALL not in output:
        return None
    for line in output.splitlines():
        if line.startswith(CALL):
            head = line[len(CALL):].split(None, 1)
            return head[0] if head and NAME.fullmatch(head[0]) else "other"
    return None


def _pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def profile(calls, session_ids, sidechain_requests=0, left_out=()):
    """The profile, or None when the traffic is not mostly tool calls (or has fewer than 20 requests).

    `left_out` are requests that were not analyzed (their text looks like a credential): dicts with only structure and counts
    (sid, ts, tool, agentic, inp, cached, out). They count like any other request here; no text of theirs exists."""
    turns = [dict(sid=sid, ts=c.timestamp, tool=_tool(c.output), agentic=_tool(c.output) is not None or c.workflow == "agent-tool",
                  inp=c.input_tokens, cached=c.cached_tokens or 0, out=c.output_tokens, order=i)
             for i, (c, sid) in enumerate(zip(calls, session_ids))]
    turns += [dict(t, order=len(turns) + j) for j, t in enumerate(left_out)]
    n = len(turns)
    called = sum(t["tool"] is not None for t in turns)
    # A request is agentic when it is a tool call or a turn that used tools ("agent-tool"). "agent-text" is only the default
    # label of any turn without tools, so plain chat is not agentic.
    agentic = sum(t["agentic"] for t in turns)
    if n < MIN_REQUESTS or agentic / n < MIN_SHARE:
        return None
    by_session = defaultdict(list)
    for t in turns:
        by_session[t["sid"]].append(t)
    loops, growth, edit_runs, re_edits, repeats = [], [], 0, 0, 0
    for index in by_session.values():
        if all(t["ts"] is not None for t in index):
            index = sorted(index, key=lambda t: (t["ts"], t["order"]))
        run = 0
        previous = None
        sizes = [t["inp"] for t in index]
        for t in index:
            tool = t["tool"]
            if tool is None:
                if run:
                    loops.append(run)
                run, previous = 0, None
                continue
            run += 1
            if previous is not None:
                if EDIT.search(previous) and RUN.search(tool) and not EDIT.search(tool):
                    edit_runs += 1
                if EDIT.search(tool) and RUN.search(previous) and not EDIT.search(previous):
                    re_edits += 1
            previous = tool
        if run:
            loops.append(run)
        if len(sizes) >= 3 and sizes[0] > 0:
            growth.append(sizes[-1] / sizes[0])
    # Identical repeated calls need the call text, which a left-out request does not keep: counted on analyzed requests only.
    seen = set()
    for call, sid in zip(calls, session_ids):
        if _tool(call.output) is not None:
            digest = (sid, hashlib.sha256(call.output.encode("utf-8", "ignore")).hexdigest())
            repeats += digest in seen
            seen.add(digest)
    inputs = [t["inp"] for t in turns]
    outputs = [t["out"] for t in turns]
    cached = sum(t["cached"] for t in turns)
    total_in = sum(inputs)
    tools = [t["tool"] for t in turns]
    names = Counter(t for t in tools if t)
    caveats = []
    if left_out:
        caveats.append(f"{len(left_out):,} requests left out as credential-like are included by their structure and token counts only. "
                       "Repeated identical calls and the subagent share count analyzed requests only.")
    if sidechain_requests and len(by_session) <= 2:
        caveats.append("Subagent transcripts share their parent's session id here, so loop lengths and context growth "
                       "mix interleaved streams and are rough.")
    return dict(
        basis="structure only (tool-call shape, token counts and order); no text is read or stored",
        requests=n, left_out_requests=len(left_out), sessions=len(by_session), agentic_requests=agentic, agentic_share=round(agentic / n, 4),
        tool_call_requests=called, tool_call_share=round(called / n, 4),
        subagent_requests=sidechain_requests, subagent_share=round(sidechain_requests / n, 4),
        tool_types=[dict(tool=k, requests=v) for k, v in names.most_common(10)], distinct_tools=len(names),
        tool_loops=dict(count=len(loops), median_length=statistics.median(loops) if loops else None,
                        p90_length=_pct(loops, .9), longest=max(loops) if loops else None),
        edit_run_cycles=dict(edit_then_run=edit_runs, run_then_edit=re_edits),
        repeated_identical_calls=repeats,
        tokens_per_turn=dict(input_median=statistics.median(inputs), input_p90=_pct(inputs, .9),
                             output_median=statistics.median(outputs), output_p90=_pct(outputs, .9)),
        cache_read_share=round(cached / total_in, 4) if total_in else None,
        context_growth=dict(sessions_measured=len(growth),
                            last_over_first_median=round(statistics.median(growth), 2) if growth else None,
                            last_over_first_max=round(max(growth), 2) if growth else None),
        caveats=caveats,
        routing="Agent turns are not routed by label. They stay on the original model (HEURISTIC, quality unverified) "
                "unless a measured check on your own requests says otherwise.",
        cannot_decide=[
            "Whether a smaller model could finish the same tool loop: that needs a measured check, not structure.",
            "Whether a tool call succeeded or was wrong: results are not read.",
            "Which turns are hard reasoning and which are routine file reads.",
            "Subagent versus main-agent work is counted from the source files, not from what each did."])
