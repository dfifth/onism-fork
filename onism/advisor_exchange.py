"""One-way integrations. Companion files add context only, never evidence for routing."""
from datetime import date
import json
import math
from pathlib import Path
import re
import urllib.parse

from . import advisor_confidence
from .errors import ConfigError


def register(parser):
    parser.add_argument("--ccusage", type=Path, help="compare against a saved ccusage daily JSON export")
    parser.add_argument("--llmfit", type=Path, help="cross-check candidates with a saved llmfit recommend JSON export")
    parser.add_argument("--share", action="store_true", help="print only broad request count and decision categories")


def check_options(args):
    if args.share and (args.list_sources or args.ask or args.out or args.details or args.show_next or args.band or
                       args.explain_labels or args.ccusage or args.llmfit or args.cloud or args.all or args.settings):
        raise ConfigError("--share is a standalone output mode for local histories. Omit other output flags and cloud imports.")


RESULT_FORM = "https://github.com/nmayp/onism/issues/new?template=result.yml&summary="


def share(report, demo=False):
    """Only print fixed phrases, never data-derived strings, identifiers or exact figures. The last line is a link to the
    project's result form with those phrases filled in, so reporting a result takes one step and holds nothing else."""
    count = report["stats"]["requests"]
    bucket = next((name for limit, name in [(1, "none"), (10, "1-9"), (100, "10-99"),
                                           (1000, "100-999"), (10000, "1,000-9,999")]
                   if count < limit), "10,000+")
    workflows = (report.get("own_or_frontier") or {}).get("workflows", [])
    verdicts = {w["verdict"].split(" (")[0] for w in workflows}
    phrases = {"frontier": "keep hosted", "own": "consider self-hosting", "split": "split by task",
               "hybrid": "consider a helper", "measure first": "measure first"}
    kinds = [phrase for key, phrase in phrases.items() if key in verdicts]
    # How sure, as the fixed level names only: never the reason, which names models and figures.
    levels = {(w.get("confidence") or {}).get("level") for w in workflows}
    sure = [level for level in advisor_confidence.LEVELS if level in levels]
    lines = ["DEMO  /  invented data"] if demo else []
    lines += ["ONISM  /  local analysis", f"Requests: {bucket}", "Suggestions: " + (", ".join(kinds) or "insufficient evidence")]
    lines += ["How sure: " + ", ".join(sure)] if sure else []
    lines += ["Estimates only. Check costs and quality before switching."]
    print("\n".join(lines))
    print("github.com/nmayp/onism")
    print("\nReport this result in one step. The link fills in only the lines above, and nothing is sent until you submit:")
    print(RESULT_FORM + urllib.parse.quote("\n".join(lines), safe=""))
    return 0


def _load(path, tool):
    try:
        with path.open("rb") as f:
            data = f.read((16 << 20) + 1)
        if len(data) <= (16 << 20):
            obj = json.loads(data.decode("utf-8-sig"))
            if isinstance(obj, dict):
                return obj
    except (OSError, ValueError, RecursionError):
        pass
    raise ConfigError(f"Provide a readable {tool} JSON object up to 16 MiB")


def _number(value):
    return type(value) in (float, int) and 0 <= value <= 1e15 and math.isfinite(value)


def ccusage(path):
    daily = _load(path, "ccusage").get("daily")
    if not isinstance(daily, list) or not daily:
        raise ConfigError("Expected a non-empty daily array from ccusage daily --json")
    days = set()
    costs = []
    for row in daily:
        try:
            day = date.fromisoformat(row["date"])
        except (KeyError, ValueError, TypeError):
            raise ConfigError("Expected ISO dates in ccusage daily rows") from None
        if day in days:
            raise ConfigError("Duplicate ccusage dates. Use a single ungrouped daily export")
        days.add(day)
        value = row.get("totalCost")
        if value is not None:
            if not _number(value):
                raise ConfigError("Invalid daily totalCost in ccusage export")
            costs.append(value)
    value = f"${math.fsum(costs):,.4f}" if costs else "unknown"
    return (f"ccusage  /  {min(days)} to {max(days)}  /  {len(costs)} of {len(days)} rows priced\n"
            f"Reported cost for priced rows: {value}. Check dates, source and discounts before comparing.\n"
            "This estimate is separate from your bill and is never added to it.")


def fits(path):
    models = _load(path, "llmfit").get("models")
    if not isinstance(models, list):
        raise ConfigError("Expected a models array from llmfit recommend")
    results = {}
    for model in models:
        if not isinstance(model, dict):
            raise ConfigError("Expected llmfit model records")
        name, level = model.get("name"), model.get("fit_level")
        if not isinstance(name, str) or not name.strip() or not isinstance(level, str):
            raise ConfigError("Expected llmfit name and fit_level")
        level = level.lower().replace(" ", "_")
        if level not in ("perfect", "good", "marginal", "too_tight"):
            raise ConfigError("Unknown llmfit fit level")
        results.setdefault(name.casefold(), set()).add(level)
    return results


def fit_summary(models, report):
    workflows = (report.get("own_or_frontier") or {}).get("workflows", [])
    candidates = set()
    for workflow in workflows:
        for w in workflow.get("parts") or [workflow]:
            candidates.update(w.get("tasks", {}).values())
            candidates.add(w.get("owned_candidate"))
            candidates.add((w.get("plain") or {}).get("model"))
    names = sorted(n for n in candidates if n and re.fullmatch(r"[a-zA-Z0-9._:/+-]{1,160}", n))
    matches = [f"  {n}  /  {', '.join(sorted(models[n.casefold()]))}" for n in names if n.casefold() in models]
    return "\n".join([f"llmfit  /  {len(matches)} exact candidate matches across {len(models)} listed models",
                      *matches, "A missing ID is inconclusive. Hardware fit does not measure task quality."])


def context(args):
    # Parse before reading any sessions so a malformed companion fails early.
    return (ccusage(args.ccusage) if args.ccusage else None,
            fits(args.llmfit) if args.llmfit else None)
