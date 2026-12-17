"""Metadata-only usage and spending evidence for the offline advisor.

Records here never contain prompts or answers. They are kept apart from conversation
evidence and are never turned into invented calls, sessions or task labels.

Evidence kinds, from strongest to weakest for request counts:
  request_metadata   one record per request (Langfuse, LiteLLM, OpenTelemetry, CSV with IDs)
  assessment_report  an `onism assess` report: per workflow and model counts and observed USD
  aggregate_usage    provider usage buckets: tokens and request counts, no money
  billing_record     provider cost lines: money, usually no request counts
Amounts that a source reports are "observed". Token counts priced at list prices are
"API-equivalent estimates" and are never added to observed spending.
"""
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone

from . import costs

KINDS = ("request_metadata", "assessment_report", "aggregate_usage", "billing_record", "usage_totals")
LABELS = {"request_metadata": "Request-level metadata", "assessment_report": "Workflow assessment report",
          "aggregate_usage": "Aggregated provider usage", "billing_record": "Billing records",
          "usage_totals": "Lifetime usage totals per session"}
CONTENT = ("input", "output", "choices", "messages", "chat_messages", "history", "mapping",
           "request", "response", "info", "payload", "completion", "tool_calls")
MAX_USD = 1e9
MAX_TOKENS = 10**13


def _num(value, integer=False, limit=MAX_TOKENS):
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip().replace(",", "").lstrip("$"))
        except ValueError:
            return None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > limit:
        return None
    return int(value) if integer else float(value)


def _ts(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = None
        if isinstance(value, (int, float)):
            number = float(value)
        elif isinstance(value, str) and value.strip().replace(".", "", 1).isdigit():
            number = float(value)
        if number is not None:
            seconds = number / 1e9 if number > 1e17 else number / 1e3 if number > 1e11 else number
        else:
            when = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
            seconds = (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
        return seconds if math.isfinite(seconds) and 0 < seconds < 4e9 else None
    except (ValueError, OverflowError, OSError):
        return None


def _record(kind, adapter, **fields):
    base = dict(kind=kind, adapter=adapter, workflow=None, model=None, requests=None, priced_requests=None,
                usd=None, currency="USD", input_tokens=None, output_tokens=None, cached_tokens=None,
                start=None, end=None, rid=None)
    base.update(fields)
    return base


def _label(value, default):
    return value.strip()[:160] if isinstance(value, str) and value.strip() else default


def _assessment(row):
    out = []
    for group in row["groups"]:
        calls = _num(group.get("calls"), True)
        priced = _num(group.get("priced"), True) or 0
        usd = _num(group.get("observed_usd"), limit=MAX_USD) if priced else None
        if calls is None:
            continue
        out.append(_record("assessment_report", "onism-assess/" + str(row.get("source", "unknown"))[:20],
                           workflow=_label(group.get("workflow"), "(unnamed)"),
                           model=_label(group.get("model"), "(unknown)"), requests=calls,
                           priced_requests=min(priced, calls), usd=usd))
    return out


def _request(row):
    """Langfuse, LiteLLM and similar per-request rows without prompt or answer text."""
    rid = row.get("request_id") or row.get("id")
    model = row.get("model") or row.get("model_id")
    if not isinstance(rid, (str, int)) or not isinstance(model, str):
        return None
    if row.get("type", "GENERATION") != "GENERATION":
        return None
    usage = row.get("usageDetails") or row.get("usage") or {}
    usage = usage if isinstance(usage, dict) else {}
    tin = usage.get("input", usage.get("prompt_tokens", row.get("prompt_tokens")))
    tout = usage.get("output", usage.get("completion_tokens", row.get("completion_tokens")))
    cached = usage.get("input_cached_tokens", usage.get("cache_read_input_tokens"))
    cost = next((row[k] for k in ("totalCost", "calculatedTotalCost", "spend", "cost_usd") if row.get(k) is not None),
                (row.get("costDetails") or {}).get("total") if isinstance(row.get("costDetails"), dict) else None)
    usd, tin, tout = _num(cost, limit=MAX_USD), _num(tin, True), _num(tout, True)
    if usd is None and tin is None and tout is None and row.get("type") != "GENERATION":
        return None  # a bare id and model is not evidence of a request
    return _record("request_metadata", "langfuse" if "usageDetails" in row or "totalCost" in row else
                   "litellm" if "request_id" in row else "request-log", rid=str(rid)[:200],
                   workflow=_label(row.get("promptName") or row.get("name") or row.get("call_type"), "(unnamed)"),
                   model=_label(model, "(unknown)"), requests=1, priced_requests=int(usd is not None),
                   usd=usd, input_tokens=tin, output_tokens=tout, cached_tokens=_num(cached, True),
                   start=_ts(row.get("startTime") or row.get("start_time") or row.get("created_at") or row.get("timestamp")))


def _otel(row):
    out = []
    for resource in row["resourceSpans"]:
        for scope in resource["scopeSpans"]:
            for span in scope["spans"]:
                attrs = {a["key"]: next(iter(a["value"].values())) for a in span.get("attributes", [])}
                model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
                if not isinstance(model, str):
                    continue
                tin = _num(attrs.get("gen_ai.usage.input_tokens", attrs.get("gen_ai.usage.prompt_tokens")), True)
                tout = _num(attrs.get("gen_ai.usage.output_tokens", attrs.get("gen_ai.usage.completion_tokens")), True)
                usd = _num(attrs.get("onism.cost_usd"), limit=MAX_USD)
                if usd is None and tin is None and tout is None:
                    continue
                out.append(_record("request_metadata", "opentelemetry", rid=f"{span.get('traceId')}/{span.get('spanId')}",
                                   workflow=_label(attrs.get("gen_ai.prompt.name") or span.get("name"), "(unnamed)"),
                                   model=_label(model, "(unknown)"), requests=1, priced_requests=int(usd is not None),
                                   usd=usd, input_tokens=tin, output_tokens=tout,
                                   start=_ts(span.get("startTimeUnixNano"))))
    return out


def _bucket(row):
    """Provider organization usage and cost buckets (documented OpenAI shape and split-cache usage reports)."""
    out = []
    start = _ts(row.get("start_time") or row.get("starting_at"))
    end = _ts(row.get("end_time") or row.get("ending_at"))
    for res in row["results"]:
        if not isinstance(res, dict):
            continue
        amount = res.get("amount")
        if isinstance(amount, dict) and "value" in amount:
            currency = str(amount.get("currency", "usd")).upper()[:8]
            usd = _num(amount["value"], limit=MAX_USD)
            if usd is not None:
                label = _label(res.get("line_item"), "(unspecified line item)")
                out.append(_record("billing_record", "provider-costs", model=label.split(",")[0].strip() or None,
                                   workflow=label, usd=usd, currency=currency, start=start, end=end))
            continue
        tin = res.get("input_tokens", res.get("uncached_input_tokens"))
        tout = res.get("output_tokens")
        tin, tout = _num(tin, True), _num(tout, True)
        if tin is None and tout is None:
            continue
        cached = _num(res.get("input_cached_tokens", res.get("cache_read_input_tokens")), True)
        if "uncached_input_tokens" in res:  # some reports split uncached, cache-read and cache-write input
            written = res.get("cache_creation")
            tin = (tin or 0) + (cached or 0) + sum(_num(v, True) or 0 for v in written.values()) \
                if isinstance(written, dict) else (tin or 0) + (cached or 0)
        out.append(_record("aggregate_usage", "provider-usage-split-cache" if "uncached_input_tokens" in res else "provider-usage",
                           model=_label(res.get("model"), "(all models in bucket)"), workflow=None,
                           requests=_num(res.get("num_model_requests"), True), input_tokens=tin,
                           output_tokens=tout, cached_tokens=cached, start=start, end=end))
    return out


def split(rows, counts):
    """Separate metadata records from conversation rows. Rows are never both."""
    meta, rest = [], []
    for row in rows:
        try:
            if not isinstance(row, dict):
                rest.append(row)
            elif isinstance(row.get("groups"), list) and "window" in row and "skipped" in row:
                found = _assessment(row)
                counts["metadata_reports"] += 1
                meta.extend(found)
            elif isinstance(row.get("resourceSpans"), list):
                meta.extend(_otel(row))
            elif isinstance(row.get("results"), list) and ("start_time" in row or "starting_at" in row):
                meta.extend(_bucket(row))
            elif not any(k in row for k in CONTENT) and (row.get("type") not in ("SPAN", "EVENT") or "model" in row):
                found = _request(row)
                if found:
                    meta.append(found)
                else:
                    rest.append(row)
            else:
                rest.append(row)
        except (KeyError, TypeError, ValueError, AttributeError, StopIteration):
            counts["malformed"] += 1
    return meta, rest


_COLUMNS = dict(
    model=("model", "model_name", "model_id", "snapshot"),
    when=("date", "day", "timestamp", "start_time", "start", "created_at", "time", "usage_date"),
    cost=("cost", "cost_usd", "amount", "amount_usd", "spend", "total_cost", "usd", "charge"),
    tin=("input_tokens", "prompt_tokens", "tokens_in", "input"),
    tout=("output_tokens", "completion_tokens", "tokens_out", "output"),
    requests=("requests", "num_requests", "request_count", "count", "num_model_requests", "n_requests"),
    rid=("id", "request_id", "generation_id", "trace_id"),
    workflow=("workflow", "name", "project", "project_id", "line_item", "description", "call_type"),
)


def from_csv(raw, counts, max_rows):
    """Header-matched CSV. Returns None when the table is not recognizably usage or billing."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None
    reader = csv.DictReader(io.StringIO(text))
    names = {(n or "").strip().lower(): n for n in reader.fieldnames or []}
    cols = {k: next((names[c] for c in options if c in names), None) for k, options in _COLUMNS.items()}
    if not cols["model"] or not (cols["cost"] or cols["tin"] or cols["tout"] or cols["requests"]):
        return None
    out = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            counts["oversized_documents"] += 1
            break
        get = lambda k: (row.get(cols[k]) if cols[k] else None)
        usd = _num(get("cost"), limit=MAX_USD)
        tin, tout = _num(get("tin"), True), _num(get("tout"), True)
        requests = _num(get("requests"), True)
        if usd is None and tin is None and tout is None and requests is None:
            counts["malformed"] += 1
            continue
        when = _ts(get("when"))
        kind = ("request_metadata" if cols["rid"] and get("rid") else
                "billing_record" if usd is not None else "aggregate_usage")
        out.append(_record(kind, "csv", model=_label(get("model"), "(unknown)"),
                           workflow=_label(get("workflow"), None) if cols["workflow"] else None,
                           requests=1 if kind == "request_metadata" else requests,
                           priced_requests=(int(usd is not None) if kind == "request_metadata" else None),
                           usd=usd, input_tokens=tin, output_tokens=tout, start=when, rid=get("rid") or None))
    return out


_TOTALS_REQUIRED = ("session", "created_at", "updated_at")
_TOTALS_FORMULA = ("=", "+", "@", "\t", "\r")


def _bump(counts, key):
    counts[key] = counts.get(key, 0) + 1


def _formula_like(text):
    text = (text or "").lstrip()
    return text.startswith(_TOTALS_FORMULA) or (text.startswith("-") and not text[1:2].isdigit())


def usage_totals_from_csv(raw, counts, max_rows):
    """A table with one LIFETIME total per session: session, created_at, updated_at, optional configured_model, cost_usd and token
    columns. Returns None when the header is not that table. Nothing is spread over time: a row is one total, dated by its
    creation and last update. Rows that cannot be trusted (bad date, update before creation, negative or absurd numbers, a
    formula-like cell) are counted in `usage_totals_rejected` and never summed. The session label is used only to tell rows
    apart (as a short hash) and is never kept."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None
    reader = csv.DictReader(io.StringIO(text))
    names = {(n or "").strip().lower(): n for n in reader.fieldnames or []}
    if not all(c in names for c in _TOTALS_REQUIRED):
        return None
    col = lambda *options: next((names[c] for c in options if c in names), None)
    cost, tin, tout = col("cost_usd", "cost"), col("input_tokens"), col("output_tokens")
    cread, cwrite, model = col("cache_read_tokens"), col("cache_write_tokens"), col("configured_model", "model")
    if not (cost or tin or tout):
        return None
    out = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            _bump(counts, "oversized_documents")
            break
        try:
            if any(_formula_like(str(v)) for k, v in row.items() if v and k not in (cost, tin, tout, cread, cwrite)):
                raise ValueError("formula-like cell")
            numbers = {}
            for key, name, integer, limit in (("usd", cost, False, MAX_USD), ("in", tin, True, MAX_TOKENS), ("out", tout, True, MAX_TOKENS),
                                              ("read", cread, True, MAX_TOKENS), ("write", cwrite, True, MAX_TOKENS)):
                cell = (row.get(name) or "").strip() if name else ""
                if not cell:
                    numbers[key] = None
                    continue
                value = _num(cell, integer, limit)
                if value is None or cell.lstrip().startswith(("+", "=")):
                    raise ValueError("bad number")
                numbers[key] = value
            start, end = _ts(row.get(names["created_at"])), _ts(row.get(names["updated_at"]))
            if start is None or end is None or end < start:
                raise ValueError("bad dates")
        except (ValueError, TypeError, AttributeError):
            _bump(counts, "malformed")
            _bump(counts, "usage_totals_rejected")
            continue
        record = _record("usage_totals", "usage-totals", model=_label(row.get(model), None) if model else None,
                         usd=numbers["usd"], input_tokens=numbers["in"], output_tokens=numbers["out"], cached_tokens=numbers["read"],
                         start=start, end=end, rid=hashlib.sha256(str(row.get(names["session"])).encode()).hexdigest()[:12])
        record["cache_write_tokens"] = numbers["write"]
        out.append(record)
    return out


def _fingerprint(record):
    keys = ("kind", "adapter", "workflow", "model", "requests", "usd", "input_tokens", "output_tokens", "start", "end", "currency")
    if record["kind"] == "usage_totals":
        keys += ("rid",)
    return hashlib.sha256(repr([record[k] for k in keys]).encode()).hexdigest()


def dedupe(records, call_ids=()):
    """Remove exact duplicates and request IDs already present as conversation calls."""
    seen_ids, seen_prints, kept = set(), set(), []
    stats = Counter()
    call_ids = set(call_ids)
    for r in records:
        if r["kind"] == "request_metadata" and r["rid"]:
            if r["rid"] in call_ids:
                stats["matched_to_conversations"] += 1
                continue
            if r["rid"] in seen_ids:
                stats["duplicates"] += 1
                continue
            seen_ids.add(r["rid"])
        else:
            fp = _fingerprint(r)
            if fp in seen_prints:
                stats["duplicates"] += 1
                continue
            seen_prints.add(fp)
        kept.append(r)
    return kept, dict(stats)


def _sum(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) if values else None


def _api_equivalent(records, catalog):
    """List-price estimate from logged tokens only. Never added to observed spending."""
    total, covered, uncovered = 0.0, 0, 0
    for r in records:
        spec = catalog.get(r["model"]) if r["model"] else None
        if r["input_tokens"] is None or r["output_tokens"] is None or not spec or spec.get("input") is None:
            if r["input_tokens"] is not None or r["output_tokens"] is not None:
                uncovered += 1
            continue
        cached = min(r["cached_tokens"] or 0, r["input_tokens"])
        if cached and spec.get("cached") is None:
            uncovered += 1
            continue
        total += costs.api_monthly_cost_cached(1, r["input_tokens"], cached, r["output_tokens"],
                                               spec["input"], spec.get("cached") or 0, spec["output"])
        covered += 1
    return dict(usd=total if covered else None, records_priced=covered, records_unpriced=uncovered)


def _usage_totals(records):
    """Window, sums and concentration of the lifetime totals. None without such records. Nothing is spread over time."""
    group = [r for r in records if r["kind"] == "usage_totals"]
    if not group:
        return None
    usd = sorted((r["usd"] for r in group if r["usd"] is not None), reverse=True)
    start, end = min(r["start"] for r in group), max(r["end"] for r in group)
    days = (end - start) / 86400
    total = math.fsum(usd) if usd else None
    scale = (lambda v: v * 30 / days) if days >= 28 else (lambda v: None)
    tokens = lambda k: _sum(r[k] for r in group)
    out = dict(label="AS RECORDED BY THE SOURCE", sessions=len(group), sessions_with_cost=len(usd), total_usd=total, window_days=days,
               first=start, last=end, per_30_days=scale(total) if total is not None else None,
               input_tokens=tokens("input_tokens"), output_tokens=tokens("output_tokens"), cache_read_tokens=tokens("cached_tokens"),
               cache_write_tokens=tokens("cache_write_tokens"), largest_usd=None, largest_share=None,
               without_largest_per_30_days=None, without_top3_per_30_days=None, rejected_rows=0)
    if usd and total:
        out["largest_usd"], out["largest_share"] = usd[0], usd[0] / total
        out["without_largest_per_30_days"] = scale(total - usd[0])
        if len(usd) > 3:
            out["without_top3_per_30_days"] = scale(total - sum(usd[:3]))
    read, write, fresh = out["cache_read_tokens"], out["cache_write_tokens"], out["input_tokens"]
    if None not in (read, write, fresh) and read + write + fresh:
        out["cache_read_share"] = read / (read + write + fresh)
    return out


def summarize(records, call_models, catalog, dedup=None):
    """Aggregate by evidence kind with explicit overlap ambiguity. Totals are never silently merged."""
    kinds = {}
    for kind in KINDS:
        group = [r for r in records if r["kind"] == kind]
        if not group:
            continue
        usd = [r for r in group if r["currency"] == "USD"]
        stamps = [t for r in group for t in (r["start"], r["end"]) if t]
        kinds[kind] = dict(
            label=LABELS[kind], records=len(group), requests=_sum(r["requests"] for r in group),
            requests_known=sum(r["requests"] is not None for r in group),
            observed_usd=_sum(r["usd"] for r in usd),
            usd_records=sum(r["usd"] is not None for r in usd),
            non_usd_records=sum(r["currency"] != "USD" and r["usd"] is not None for r in group),
            input_tokens=_sum(r["input_tokens"] for r in group), output_tokens=_sum(r["output_tokens"] for r in group),
            first=min(stamps) if stamps else None, last=max(stamps) if stamps else None,
            adapters=sorted({r["adapter"] for r in group}))
    by_model = defaultdict(lambda: dict(requests=0, usd=None, input_tokens=0, output_tokens=0, kinds=set()))
    for r in records:
        if not r["model"] or r["currency"] != "USD" or r["kind"] == "usage_totals":
            continue  # a stored model label on a lifetime total says nothing reliable about which model ran
        m = by_model[r["model"]]
        m["kinds"].add(r["kind"])
        m["requests"] += r["requests"] or 0
        if r["usd"] is not None:
            m["usd"] = (m["usd"] or 0) + r["usd"]
        m["input_tokens"] += r["input_tokens"] or 0
        m["output_tokens"] += r["output_tokens"] or 0
    models = [dict(model=k, requests=v["requests"], observed_usd=v["usd"], input_tokens=v["input_tokens"],
                   output_tokens=v["output_tokens"], kinds=sorted(v["kinds"]))
              for k, v in sorted(by_model.items(), key=lambda kv: -(kv[1]["usd"] or 0))]
    workflows = Counter()
    for r in records:
        if r["workflow"] and r["usd"] is not None and r["currency"] == "USD":
            workflows[r["workflow"]] += r["usd"]
    timeline = Counter()
    for r in records:
        if r["start"] and r["usd"] is not None and r["currency"] == "USD" and r["kind"] != "usage_totals":
            timeline[datetime.fromtimestamp(r["start"], timezone.utc).strftime("%Y-%m")] += r["usd"]
    # Overlap: kinds that can describe the same activity cannot be proven disjoint without shared IDs.
    money_kinds = [k for k in ("request_metadata", "assessment_report", "billing_record", "usage_totals")
                   if k in kinds and kinds[k]["observed_usd"] is not None]
    ambiguities = []
    if len(money_kinds) > 1:
        ambiguities.append("Spending appears in several kinds of records (" + ", ".join(LABELS[k] for k in money_kinds)
                           + "). They may describe the same activity. Their totals are shown separately and combined "
                           "only as a range.")
    if "assessment_report" in kinds and "request_metadata" in kinds:
        ambiguities.append("An assessment report and request-level records are both present. The report has no request "
                           "IDs, so overlap cannot be ruled out.")
    shared = sorted(set(call_models) & {r["model"] for r in records if r["model"]})
    if shared and records:
        ambiguities.append("Conversation history and metadata both mention " + ", ".join(shared[:5])
                           + ". Matching request IDs were removed, but unlabeled overlap cannot be excluded.")
    totals = _usage_totals(records)
    amounts = [kinds[k]["observed_usd"] for k in money_kinds]
    window = [t for k in kinds.values() for t in (k["first"], k["last"]) if t]
    days = (max(window) - min(window)) / 86400 + 1 if window else None
    total = dict(low=max(amounts) if amounts else None, high=math.fsum(amounts) if amounts else None)
    monthly = None
    if totals and set(kinds) == {"usage_totals"}:
        days = totals["window_days"]  # one continuous window from the first creation to the last update
    if total["low"] is not None and days is not None and days >= 28:
        monthly = dict(low=total["low"] * 30 / days, high=total["high"] * 30 / days)
    token_records = [r for r in records if r["kind"] in ("request_metadata", "aggregate_usage")
                    or (r["input_tokens"] is not None)]
    equivalent = {}
    for kind in ("request_metadata", "aggregate_usage"):
        group = [r for r in token_records if r["kind"] == kind]
        if group:
            equivalent[kind] = _api_equivalent(group, catalog)
    return dict(kinds=kinds, models=models[:25], top_workflows=[dict(workflow=k, observed_usd=v)
                                                              for k, v in workflows.most_common(10)],
                timeline={k: v for k, v in sorted(timeline.items())}, ambiguities=ambiguities,
                observed_usd_range=total, window_days=days, monthly_equivalent=monthly,
                api_equivalent=equivalent, dedup=dedup or {}, usage_totals=totals,
                incomplete=any(r["usd"] is None for r in records if r["kind"] != "aggregate_usage"),
                records=len(records))
