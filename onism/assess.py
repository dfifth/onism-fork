"""Read-only workload inventory. No replay, telemetry or training."""
import base64
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib import parse, request, error

from .errors import ConfigError


def register(sub):
    p = sub.add_parser("assess", help="inventory generation costs without replaying calls")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--langfuse", metavar="HTTPS_ORIGIN", help="Langfuse v2 observations API")
    source.add_argument("--file", type=Path, help="JSON or JSONL export, whole file")
    p.add_argument("--format", choices=["langfuse", "litellm", "otel"], default="langfuse")
    p.add_argument("--days", type=int, help="live lookback, default 30")
    p.add_argument("--max-pages", type=int, default=100)
    p.add_argument("--include-content", action="store_true", help="export supported Langfuse calls for local review")
    p.add_argument("--out", type=Path, required=True, help="new private directory")
    p.set_defaults(func=run)


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(origin, start, end, pages, content):
    url = parse.urlsplit(origin)
    if (url.scheme != "https" or not url.hostname or url.username is not None or
            url.path not in ("", "/") or url.query or url.fragment or "\\" in origin):
        raise ConfigError("Use a trusted HTTPS origin without a path or credentials")
    keys = [os.getenv("LANGFUSE_" + k + "_KEY") for k in ("PUBLIC", "SECRET")]
    if not all(keys):
        raise ConfigError("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    auth = base64.b64encode(":".join(keys).encode()).decode()
    query = dict(type="GENERATION", fields="core,basic,model,usage,prompt" + (",io" if content else ""),
                 fromStartTime=start, toStartTime=end, limit=500)
    client = request.build_opener(NoRedirect())
    seen = set()
    for _ in range(pages):
        endpoint = origin.rstrip("/") + "/api/public/v2/observations?" + parse.urlencode(query)
        req = request.Request(endpoint, headers={"Authorization": "Basic " + auth})
        try:
            with client.open(req, timeout=45) as response:
                result = json.load(response)
        except error.HTTPError as exc:
            raise ConfigError(f"Langfuse HTTP {exc.code}. Check access, region and API version.") from None
        if not isinstance(result.get("data"), list) or not isinstance(result.get("meta"), dict):
            raise ConfigError("Unexpected Langfuse response")
        yield from result["data"]
        cursor = result["meta"].get("cursor")
        if not cursor:
            return
        if cursor in seen:
            raise ConfigError("Repeated cursor. No partial report written.")
        seen.add(cursor)
        query["cursor"] = cursor
    raise ConfigError("Page limit exceeded. Reduce --days or raise --max-pages.")


def records(path, fmt):
    with path.open(encoding="utf-8") as src:
        items = (json.loads(line) for line in src if line.strip()) if path.suffix in (".jsonl", ".ndjson") else [json.load(src)]
        for item in items:
            if fmt == "otel":
                for resource in item["resourceSpans"]:
                    for scope in resource["scopeSpans"]:
                        for span in scope["spans"]:
                            attrs = {a["key"]: next(iter(a["value"].values())) for a in span.get("attributes", [])}
                            if "gen_ai.request.model" in attrs:
                                yield dict(id=span["traceId"] + "/" + span["spanId"],
                                           name=attrs.get("gen_ai.prompt.name") or span.get("name"),
                                           model=attrs["gen_ai.request.model"], totalCost=attrs.get("onism.cost_usd"))
                continue
            rows = item if isinstance(item, list) else item.get("data", [item])
            if not isinstance(rows, list):
                raise ConfigError("Expected a list of observations")
            for row in rows:
                if fmt == "litellm":
                    yield dict(id=row["request_id"], name=row.get("workflow") or row.get("call_type"),
                               model=row["model"], totalCost=row.get("spend"))
                else:
                    yield row


def decode(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def call(row, workflow, model):
    inputs = decode(row.get("input"))
    if isinstance(inputs, dict):
        inputs = inputs.get("messages")
    output = row.get("output")
    decoded = decode(output)
    if isinstance(decoded, dict) and decoded.get("role") == "assistant":
        if decoded.get("tool_calls") or decoded.get("function_call"):
            return
        output = decoded.get("content")
    elif isinstance(decoded, str):
        output = decoded
    if not isinstance(inputs, list) or not inputs or not isinstance(output, str) or not output.strip():
        return
    messages = []
    for msg in inputs:
        if (not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant")
                or not isinstance(msg.get("content"), str) or set(msg) - {"role", "content"}):
            return
        messages.append(msg)
    if model == "(unknown)":
        return
    usage = row.get("usageDetails") or {}
    counts = {}
    for key, field in (("input", "prompt_tokens"), ("output", "completion_tokens")):
        if type(usage.get(key)) is int and usage[key] >= 0:
            counts[field] = usage[key]
    if len(counts) != 2:
        return
    return dict(id=row["id"], workflow=workflow, model=model, messages=messages,
                output=output, usage=counts, timestamp=row.get("startTime"))


def summarize(rows, content):
    groups, calls, seen = {}, [], set()
    skipped = 0
    for row in rows:
        if row.get("type", "GENERATION") != "GENERATION":
            skipped += 1
            continue
        uid = row["id"]
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ConfigError("Missing or duplicate call ID")
        seen.add(uid)
        workflow = row.get("promptName") or row.get("name") or "(unnamed)"
        model = row.get("model") or "(unknown)"
        if not all(isinstance(s, str) for s in (workflow, model)):
            raise ConfigError("Invalid workflow or model label")
        g = groups.setdefault((workflow, model), dict(workflow=workflow, model=model, calls=0,
                                                     priced=0, observed_usd=None))
        g["calls"] += 1
        cost = row.get("totalCost")
        if cost is None:
            cost = (row.get("costDetails") or {}).get("total")
        if cost is not None:
            if type(cost) not in (float, int) or not math.isfinite(cost) or cost < 0:
                raise ConfigError("Expected finite nonnegative numeric USD costs")
            g["priced"] += 1
            g["observed_usd"] = (g["observed_usd"] or 0) + cost
        if content:
            native = call(row, workflow, model)
            if native:
                calls.append(native)
    if not groups:
        raise ConfigError("No matching generations")
    return sorted(groups.values(), key=lambda r: (r["observed_usd"] or 0, r["calls"]), reverse=True), calls, skipped


def markdown(report):
    lines = ["# Workflow inventory", "", report["window"], "",
             "Observed USD only. Missing prices are excluded. No savings or quality claims.",
             "Review workflow labels before sharing. Names may contain sensitive information.", "",
             "| Workflow | Model | Calls | Priced | Observed USD |",
             "|---|---|---:|---:|---:|"]
    for g in report["groups"]:
        labels = [re.sub(r"[^a-zA-Z0-9 ._:/()-]", "?", g[k]) for k in ("workflow", "model")]
        cost = "unknown" if not g["priced"] else f'{g["observed_usd"]:.6f}'
        lines.append(f'| {labels[0]} | {labels[1]} | {g["calls"]} | {g["priced"]} | {cost} |')
    lines += ["", f'Other observation types skipped: {report["skipped"]}.',
              "Check coverage and grouping, then choose a repeated task with verified answers for a held-out test."]
    if "exported" in report:
        lines.append(f'Exported {report["exported"]} text calls. Unsupported or missing content: {report["unsupported"]}.')
    return "\n".join(lines) + "\n"


def run(a):
    if a.format != "langfuse" and (a.langfuse or a.include_content):
        raise ConfigError("Live access and content export require Langfuse")
    if a.file and a.days is not None:
        raise ConfigError("--days applies only to live reads")
    if a.max_pages < 1 or a.days is not None and not 1 <= a.days <= 3650:
        raise ConfigError("Use positive page counts and 1–3650 days")
    if a.out.exists():
        raise ConfigError("Choose a new output directory")
    try:
        window = "Whole local export"
        if a.langfuse:
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=a.days or 30)
            window = f"{start.isoformat()} to {end.isoformat()} (exclusive)"
            rows = fetch(a.langfuse, start.isoformat(), end.isoformat(), a.max_pages, a.include_content)
        else:
            rows = records(a.file, a.format)
        groups, calls, skipped = summarize(rows, a.include_content)
        report = dict(source=a.format, window=window, groups=groups, skipped=skipped)
        if a.include_content:
            report.update(exported=len(calls), unsupported=sum(g["calls"] for g in groups)-len(calls))
        a.out.mkdir(mode=0o700, parents=True)
        if calls:
            (a.out / "calls.jsonl").write_text("".join(json.dumps(c)+"\n" for c in calls), encoding="utf-8")
        (a.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (a.out / "report.md").write_text(markdown(report), encoding="utf-8")
    except (ValueError, OSError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ConfigError(f"Assessment failed ({type(exc).__name__}). Check input schema, connection and output path.") from None
    print(f"Saved {len(groups)} workflow/model groups to {a.out}/report.md")
