"""Source coverage for the advisor: which histories were found, analyzed, deduplicated or excluded, and why.

The summary is a plain JSON-serializable dict with counts only. It never carries prompts, answers, paths or IDs.
`ADAPTERS` records, for every parser, which kind of source it reads and how its shape was established:
"documented" means the field names were checked against the producing application's own documentation or source
code. "implementation" means they were checked against several independent open-source readers of the format, but
the producer publishes no schema. "inferred" means the shape was reconstructed from a few observed files, so a new
release may change it without notice. A synthetic fixture mirrors each shape. The advisor claims no more than that.
"""

ADAPTERS = {
    # name: (application label, source kind, evidence)
    "codex": ("codex", "local-history", "implementation"),
    "session-events": ("code", "local-history", "implementation"),
    "session-events-web": ("code-web-export", "export", "implementation"),
    "session-usage": ("session-usage", "metadata", "implementation"),
    "usage-totals": ("usage-totals", "metadata", "inferred"),
    "ledger": ("ledger", "ledger", "implementation"),
    "pi": ("pi", "local-history", "implementation"),
    "gemini": ("gemini", "local-history", "documented"),
    "chatgpt": ("chatgpt-export", "export", "implementation"),
    "conversation-export": ("chat-assistant-export", "export", "implementation"),
    "opencode": ("opencode", "local-history", "documented"),
    "opencode-storage": ("opencode", "local-history", "documented"),
    "opencode-db": ("opencode", "local-history", "implementation"),
    "copilot-chat": ("copilot-chat", "local-history", "implementation"),
    "continue-dev-data": ("continue", "local-history", "documented"),
    "continue-session": ("continue", "local-history", "implementation"),
    "cline-usage": ("cline", "local-history", "documented"),
    "aider": ("aider", "local-history", "implementation"),
    "aider-analytics": ("aider", "metadata", "documented"),
    "lmstudio": ("lmstudio", "local-history", "inferred"),
    "ollama-log": ("ollama", "metadata", "implementation"),
    "takeout-gemini": ("gemini-takeout", "export", "inferred"),
    "mlflow": ("mlflow", "api-log", "documented"),
    "otel": ("opentelemetry", "api-log", "documented"),
    "chat-completions": ("api-log", "api-log", "documented"),
    "responses": ("api-log", "api-log", "documented"),
    "ollama": ("api-log", "api-log", "documented"),
    "native": ("api-log", "api-log", "documented"),
    "langfuse": ("api-log", "api-log", "documented"),
    "conversation-log": ("conversation-log", "dataset", "implementation"),
    "messages": ("generic-transcript", "manual", "inferred"),
    "history": ("generic-transcript", "manual", "inferred"),
}

# How far each reader was checked against REAL application files (results/advisor-sources-v1.json, -v2.json).
VALIDATED, SMALL, UNTESTED = "validated on real data", "small real sample", "untested on real data"
REAL_DATA = {
    "codex": VALIDATED, "session-events": VALIDATED, "session-events-web": SMALL, "session-usage": UNTESTED, "usage-totals": SMALL, "ledger": UNTESTED, "pi": VALIDATED, "gemini": VALIDATED, "chatgpt": VALIDATED,
    "opencode": VALIDATED, "opencode-storage": UNTESTED, "opencode-db": UNTESTED, "copilot-chat": VALIDATED,
    "continue-dev-data": SMALL, "continue-session": SMALL, "cline-usage": SMALL, "aider": VALIDATED,
    "aider-analytics": SMALL, "lmstudio": SMALL, "ollama-log": VALIDATED, "takeout-gemini": UNTESTED,
    "mlflow": VALIDATED, "otel": VALIDATED, "chat-completions": VALIDATED, "responses": VALIDATED, "ollama": VALIDATED,
    "native": VALIDATED, "langfuse": VALIDATED, "conversation-export": SMALL, "conversation-log": VALIDATED,
    "messages": UNTESTED, "history": UNTESTED,
}
_RANK = {VALIDATED: 0, SMALL: 1, UNTESTED: 2}

# Counter name -> reason shown to the reader. Anything not listed is reported under its own name.
REASONS = {
    "malformed": "unreadable or partial records and files",
    "unsupported": "records in a shape the adapters do not read",
    "incomplete_sessions": "sessions without an assistant answer or without a prior user message",
    "oversized_files": "files above the per-file size limit",
    "oversized_members": "archive members above the per-member size limit",
    "oversized_documents": "documents above the row limit",
    "oversized_sessions": "sessions with more links than the safety limit",
    "truncated_sessions": "sessions cut at the message limit: only their first messages are analyzed",
    "limit_reached": "input stopped by a file-count or total-size limit",
    "credentials": "records skipped because they look like they contain a credential",
    "failed_requests": "requests that the log marks as failed",
    "synthetic_responses": "client-generated placeholder responses without a billed model",
    "unrecognized_logs": "log files with no recognizable request lines",
    "unsupported_database": "databases whose schema generation is not supported",
}

# Counters that describe the run but are not exclusions.
INFORMATIONAL = ("duplicates", "read_files", "source_records", "unrecognized_tables", "metadata_reports")


def summarize(stats, info=None, apps=None):
    """Readable coverage summary from `advisor_sources.read` statistics.

    `info` holds the extra counters kept apart from the legacy statistics. `apps` is
    {"found": {app: files}, "analyzed": {app: requests}, "metadata": {app: records}}. Both are optional so the
    function also works on statistics from an older run, from which it reports what it can.
    """
    info = dict(info or {})
    apps = apps or {}
    analyzed = dict(apps.get("analyzed") or {})
    if not analyzed:
        for adapter, n in (stats.get("adapters") or {}).items():
            label = ADAPTERS.get(adapter, (adapter,))[0]
            analyzed[label] = analyzed.get(label, 0) + n
    excluded = [dict(reason=REASONS.get(k, k.replace("_", " ")), code=k, count=n)
                for k, n in sorted(stats.items())
                if k in REASONS and isinstance(n, int) and n]
    evidence = {a: ADAPTERS[a][2] for a in (stats.get("adapters") or {}) if a in ADAPTERS}
    real = {}
    for a in (stats.get("adapters") or {}):
        if a in ADAPTERS:
            label, status = ADAPTERS[a][0], REAL_DATA.get(a, UNTESTED)
            if label not in real or _RANK[status] > _RANK[real[label]]:
                real[label] = status
    ambiguity = {k: info[k] for k in ("possible_api_log_overlap", "usage_unmatched_requests",
                                      "approximate_timestamps", "multiple_accounts_possible",
                                      "takeout_non_prompt_entries", "takeout_without_response",
                                      "hidden_messages", "omitted_tool_results", "skipped_subagent_messages", "non_request_observations", "non_text_blocks", "same_id_different_content",
                                      "token_count_mismatch") if info.get(k)}
    dedup = {k: info[k] for k in ("replayed_across_sessions", "streamed_parts_merged") if info.get(k)}
    dedup["exact_duplicates"] = stats.get("duplicates", 0)
    for key, label in (("matched_to_conversations", "metadata_matched_to_calls"), ("duplicates", "metadata_duplicates")):
        if (stats.get("metadata_dedup") or {}).get(key):
            dedup[label] = stats["metadata_dedup"][key]
    out = dict(
        version=1,
        sources_found=dict(sorted((apps.get("found") or {}).items())),
        analyzed=dict(sorted(analyzed.items())),
        metadata_only=dict(sorted((apps.get("metadata") or {}).items())),
        deduplicated=dedup,
        excluded=excluded,
        ambiguity=ambiguity,
        branches={k: info[k] for k in ("branch_points", "alternate_branches", "sidechain_requests") if info.get(k)},
        adapter_evidence=dict(sorted(evidence.items())),
        real_data_validation=dict(sorted(real.items())),
        skipped_sidecars=info.get("sidecar_files", 0),
    )
    if isinstance(info.get("attribution"), dict):
        # How many calls each distinct account, organization or user identifier holds. Identifiers are never kept.
        out["attribution"] = info["attribution"]
    return out


def needed(stats, info, apps):
    """True when the run holds something the legacy statistics cannot show."""
    new = {a for a in (stats.get("adapters") or {}) if a not in ("codex", "session-events", "gemini", "chatgpt",
           "conversation-export", "opencode", "chat-completions", "responses", "ollama", "native", "langfuse",
           "messages", "history")}
    extra = any(n for n in info.values()) or "usage-totals" in (apps.get("metadata") or {})
    return bool(new or extra or any(stats.get(k) for k in ("synthetic_responses", "unrecognized_logs", "unsupported_database", "truncated_sessions")))
