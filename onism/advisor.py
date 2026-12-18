"""One-command local advisor. No connection to replay or training backends."""
import copy
import json
import re
import shlex
from dataclasses import replace
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import advisor_bench, advisor_catalog, advisor_onboarding, advisor_hardware as hardware, advisor_metadata, advisor_sources, advisor_tasks, advisor_report, advisor_agent
from . import advisor_coverage, advisor_exchange, advisor_ledger, collect, config, portfolio, advisor_economics, advisor_policy as policy
from .errors import ConfigError, CollectError

def register(sub):
    a = sub.add_parser("analyze", help="analyze a personal history offline, without inference")
    a.add_argument("paths", nargs="*", type=Path)
    a.add_argument("--source", action="append", default=[], help="named application, repeatable")
    a.add_argument("--list-sources", action="store_true", help="show discovered file counts and stop")
    cloud = a.add_mutually_exclusive_group()
    cloud.add_argument("--cloud", action="store_true", help="include configured HTTP sources")
    cloud.add_argument("--all", action="store_true", help="include known local apps and configured HTTP sources")
    a.add_argument("--settings", type=Path, help="trusted cloud source settings for --cloud or --all")
    a.add_argument("--explain-labels", action="store_true", default=None,
                   help="show task labels and cues per request, also included in an optional JSON export")
    a.add_argument("--labels", type=Path, help="JSON map of request number to corrected task label (see tasks.requests in a report)")
    a.add_argument("--profile", type=Path, help="advisor economics, hardware and category corrections (JSON)")
    a.add_argument("--prices", type=Path, help="use a saved price snapshot")
    a.add_argument("--catalog", type=Path, help="use a saved model catalog snapshot (see refresh-catalog)")
    a.add_argument("--validation", type=Path, action="append", default=[],
                   help="validation file written by `onism check-quality` (counts only); repeatable. Reading it makes no network connection")
    a.add_argument("--helper-check", type=Path, help="helper.json written by `onism check-helper`: measured report sizes for the hand-off plan")
    a.add_argument("--benchmarks", type=Path, help="use a newer public benchmark table file instead of the bundled one (validated, read-only)")
    a.add_argument("--monthly", type=float, action="append", help="retained subscription USD, repeat for each")
    a.add_argument("--annual", type=float, action="append", help="retained annual subscription USD")
    a.add_argument("--metered", action="store_true", default=None, help="model every call as pay-per-token")
    a.add_argument("--local-monthly", type=float, help="incremental monthly electricity and upkeep USD")
    a.add_argument("--days", type=float, help="days represented by these requests")
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--ask", action="store_true", help="ask a few optional billing questions")
    mode.add_argument("--non-interactive", action="store_true", help="default")
    a.add_argument("--out", type=Path, help="optionally export Markdown and JSON to a new folder (default is terminal only)")
    a.add_argument("--band", type=Path, help="also save the answer for `onism band` to this file, replacing an earlier one")
    a.add_argument("--details", action="store_true", help="print every section in the terminal, not only the plain summary")
    a.add_argument("--next", action="store_true", dest="show_next", help="show what would settle open decisions in this run")
    advisor_exchange.register(a)
    a.set_defaults(func=run)
    refresh = sub.add_parser("refresh-prices", help="fetch public list prices only, without session access")
    refresh.add_argument("--out", type=Path, required=True)
    refresh.set_defaults(func=refresh_prices)
    models = sub.add_parser("refresh-catalog", help="fetch the public model catalog only, without session access")
    models.add_argument("--out", type=Path, required=True, help="new snapshot file")
    models.add_argument("--compare", action="store_true", help="print changes against the bundled snapshot")
    models.set_defaults(func=refresh_catalog)


def _write(path, text):
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def refresh_prices(args):
    snapshot = hardware.refresh()
    try:
        _write(args.out, json.dumps(snapshot, indent=2) + "\n")
    except OSError as exc:
        raise ConfigError("Provide a new writable price filename") from exc
    print("Review changes before using --prices. Differences from bundled prices", snapshot["conflicts"])
    return 0


def refresh_catalog(args):
    """Public hosts only (model list and model cards). No history, profile or path leaves the machine."""
    try:
        payload = advisor_catalog._get(advisor_catalog.OPENROUTER)
    except (OSError, ValueError, ConfigError) as exc:
        raise ConfigError("Could not download the public model list") from exc
    snapshot = advisor_catalog.build(payload, datetime.now(timezone.utc).date().isoformat())
    try:
        _write(args.out, json.dumps(snapshot, indent=1, sort_keys=True) + "\n")
    except OSError as exc:
        raise ConfigError("Provide a new writable snapshot filename") from exc
    print(f"Saved {len(snapshot['hosted'])} hosted and {len(snapshot['open_weights'])} open-weight records to {args.out}")
    if args.compare:
        delta = advisor_catalog.diff(advisor_catalog.load(), snapshot)
        print({k: len(v) for k, v in delta.items()}, "against the bundled snapshot")
    print("Review the file before use. Pass it to analyze with --catalog.")
    return 0


def _number(text):
    value = float(text.replace(",", "").lstrip("$"))
    if value < 0 or value != value or value > 1e9:
        raise ValueError
    return value


def _ask(p, stats, hw, ask=None):
    """Only questions the analysis could not answer. Every answer is optional and nothing is saved."""
    asked = advisor_onboarding.questions(stats, hw, p)
    if not asked:
        return p
    ask = ask or input
    print(f"{len(asked)} optional question(s). Press Enter to skip any of them.")
    p = dict(p)
    try:
        for q in asked:
            answer = ask(f"{q['text']} ").strip()
            if not answer:
                continue
            kind = q["id"]
            if kind == "subscriptions":
                p["monthly"] = [_number(answer)]
            elif kind == "api" and answer.lower() == "free":
                if "monthly" not in p and "annual" not in p:
                    p["monthly"] = [0]
            elif kind == "api" and answer.lower().startswith("y"):
                p["metered"] = True
            elif kind == "power":
                p["local_monthly"] = _number(answer)
            elif kind == "hardware":
                ram, _, gpu = answer.replace("GB", "").replace("GiB", "").partition(",")
                p["ram_gib"] = _number(ram)
                if gpu.strip():
                    p["vram_gib"] = _number(gpu)
    except EOFError:
        print("No more input. Continuing without the remaining answers.")
    except ValueError as exc:
        raise ConfigError("Use plain numbers (hardware as RAM, GPU memory) or leave answers blank") from exc
    portfolio.validate(p)
    return p


def _profile(a):
    p = config.load_json(a.profile) if a.profile else {}
    if not isinstance(p, dict):
        raise ConfigError("Use a JSON object for --profile")
    if a.labels:
        labels = config.load_json(a.labels)
        labels = labels.get("overrides", labels) if isinstance(labels, dict) else None
        if not isinstance(labels, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items()):
            raise ConfigError("--labels needs a JSON object mapping request numbers to task labels")
        p["overrides"] = {**p.get("overrides", {}), **labels}
    for key in ("monthly", "annual", "metered", "local_monthly", "days", "explain_labels"):
        if getattr(a, key) is not None:
            p[key] = getattr(a, key)
    portfolio.validate(p)
    return p


def _window(calls, p):
    dates = [datetime.fromtimestamp(c.timestamp, timezone.utc).date() for c in calls if c.timestamp is not None]
    timeline = dict(sorted(Counter(d.isoformat()[:7] for d in dates).items()))
    span = (max(dates) - min(dates)).days + 1 if dates else 0
    period = f"{min(dates)} to {max(dates)} UTC" if dates else "Dates unavailable"
    days = p.get("days", max(30, span) if len(dates) == len(calls) else 30)
    return days, period, timeline


def build(calls, stats, p, hw, catalog, models=None, table=None):
    """One answer: own, rent a frontier model, or mix, per workflow (advisor_decide), with the figures it rests on."""
    portfolio.validate(p)
    p = p.copy()
    try:
        snapshot = models or advisor_catalog.load()
    except ConfigError:
        snapshot = None  # a missing optional snapshot never blocks the analysis
    catalog = {**(hardware.extended(snapshot) if snapshot else {}), **catalog}
    name_index = hardware.index_of(catalog)
    aliases = {}
    for i, (name, rates) in enumerate(p.get("rates", {}).items(), 1):
        key = hardware.canonical(name)
        if key in aliases or key in hardware.LOCALS:
            raise ConfigError("Duplicate contract model or unsupported local token pricing")
        label = key if key in catalog else f"Contract model {i}"
        aliases[key] = label
        spec = dict(catalog.get(label, {}), cached=None, write_1h=None, url="User profile", retrieved=None,
                    license="Verify contract", evidence="User-supplied rates")
        spec.update(rates)
        spec.pop("tier_start", None)
        spec.pop("price_date", None)
        catalog[label] = spec

    def priced_id(name):
        key = hardware.canonical(name)
        if isinstance(key, str) and key not in catalog and key not in aliases:
            key = hardware.resolve(key, name_index) or key
        if key in aliases:
            return aliases[key]
        # An arbitrary unlisted ID must never be able to claim another contract's rates.
        return "Unlisted " + key if key.startswith("Contract model ") else key

    p["included_models"] = [priced_id(m) for m in p.get("included_models", [])]
    validation = None
    if p.get("validation"):
        from . import advisor_validate  # only when you pass validation files; analyze never imports it otherwise
        p["outcomes"], validation = advisor_validate.merge(p, priced_id, catalog, advisor_tasks._LABELS)
    p, _ = policy.prepare(p, priced_id, catalog, advisor_tasks._LABELS)
    calls = [replace(c, model=priced_id(c.model)) for c in calls]
    hw = hardware.apply_machine(hw.copy(), p.get("machine"))
    for field in ("ram_gib", "available_gib", "vram_gib", "disk_gib"):
        if field in p:
            if field == "ram_gib":
                hw["available_gib"] = None
            if field == "vram_gib":
                hw["free_vram_gib"] = None
            hw[field] = p[field]
    if p.get("unified"):
        hw["unified"] = True  # CPU and GPU share one memory pool (for example Apple silicon)
    stats = dict(stats, requests=len(calls))
    metadata = stats.pop("_metadata", [])
    for key in ("_web_turns", "_web_final", "_web_snapshots", "_web_ids"):
        stats.pop(key, None)
    stats["dated_requests"] = sum(c.timestamp is not None for c in calls)
    stats["priced_requests"] = sum(portfolio.price(c, catalog.get(c.model), True) is not None for c in calls)
    session_ids = stats.pop("_sessions")
    left_out = stats.pop("left_out_turns", [])
    agent = advisor_agent.profile(calls, session_ids, (stats.get("coverage") or {}).get("branches", {}).get("sidechain_requests", 0), left_out)
    rows, tasks = advisor_tasks.analyze(calls, session_ids, p.get("overrides"), detail=bool(p.get("explain_labels")))
    if not p.get("explain_labels"):
        tasks.pop("requests", None)  # one row per request: only with --explain-labels, to check and correct labels
    days, period, timeline = _window(calls, p)
    result = dict(period=period, days=days, timeline=timeline, stats=stats, tasks=tasks, hardware=hw,
                  models=dict(Counter(c.model if c.model in catalog else "unlisted" for c in calls)))
    if agent:
        result["agent_profile"] = agent
    if "supplied_paths" in stats:
        record = stats.get("record_provenance", {})
        result["provenance"] = dict(
            note="Origins are scheme and host only. No path, query, key, token or header value is recorded.",
            supplied_paths=stats["supplied_paths"], authorized_http_sources=stats.get("cloud_sources", []),
            requests_from_files=record.get("file", 0),
            requests_from_authorized_api=sum(n for k, n in record.items() if k != "file"))
    stamps = [c.timestamp for c in calls if c.timestamp is not None]
    result["pricing"] = advisor_economics.pricing_status(
        calls, catalog, int((max(stamps) - min(stamps)) // 86400) + 1 if stamps else None,
        [dict(m, model=priced_id(m["model"])) for m in stats.get("excluded_usage", ())],
        int(max(stamps) - min(stamps)) if stamps else None, p.get("days"))
    from . import advisor_workflows
    found_workflows = advisor_workflows.analyze(calls, session_ids, catalog)
    if found_workflows:
        result["workflow_types"] = found_workflows
    if agent:
        from . import advisor_agentcost
        costs_of_agent_work = advisor_agentcost.breakdown(calls, catalog)
        if costs_of_agent_work:
            result["agent_costs"] = costs_of_agent_work
    current = portfolio.current_cost(calls, catalog, p, days)
    result["current"] = current
    meta = advisor_metadata.summarize(metadata, {c.model for c in calls}, catalog, stats.get("metadata_dedup")) if metadata else None
    if meta:
        if meta.get("usage_totals"):
            meta["usage_totals"]["rejected_rows"] = stats.get("usage_totals_rejected", 0)
            if not calls:
                day = lambda t: datetime.fromtimestamp(t, timezone.utc).date().isoformat()
                result["period"] = f"{day(meta['usage_totals']['first'])} to {day(meta['usage_totals']['last'])} UTC"
        result["metadata"] = meta
    if validation:
        result["validation"] = validation
    bench_table = table if table is not None else advisor_bench.load()
    if found_workflows:
        from . import advisor_decide
        costs = {w["workflow"]: w for w in found_workflows["workflows"]}
        decision = advisor_decide.decide(calls, session_ids, rows, snapshot, bench_table, p, days, costs, catalog, hw)
        if decision:
            result["own_or_frontier"] = decision
            if calls:
                from . import advisor_sensitivity
                again = lambda: advisor_decide.decide(calls, session_ids, rows, snapshot, bench_table, p, days, costs, catalog, hw)
                result["sensitivity"] = advisor_sensitivity.check(again, decision)
    result["answer"] = _answer(result, calls, meta)
    result["data_dates"] = dict(catalog=(snapshot or {}).get("retrieved"), benchmarks=(bench_table or {}).get("retrieved"))
    if calls and not p.get("metered"):
        from . import advisor_planload
        main = ((result.get("own_or_frontier") or {}).get("workflows") or [{}])[0]
        mix = main.get("offload") or next((x.get("offload") for x in main.get("parts") or () if x.get("offload")), None) or {}
        helper = next((h for h in mix.get("helpers", []) if h["kind"].startswith("hosted") and h["net_share"][0] > 0), None)
        share = main.get("share_of_cost") or 0
        change = [x * share for x in (helper["net_share"] if helper else mix.get("saved_share") or [])] or None
        load = advisor_planload.plan_load(calls, catalog, change)
        if load:
            load["change_by"] = (helper or {}).get("model") if helper else ("an owned helper" if change else None)
            fit = advisor_planload.plan_fit(load, calls, catalog, p.get("monthly")) if current["fixed"] != 0 else None
            if fit:
                load["plans"] = fit
            result["plan_load"] = load
    active = len({int(c.timestamp // 86400) for c in calls if c.timestamp is not None}) if calls else None
    totals = (meta or {}).get("usage_totals")
    if totals and not calls:
        result["plan_comparison"] = advisor_economics.totals_plan_comparison(p, current, totals)
        result["plan_comparison_hidden"] = bool(not p.get("metered") and current.get("fixed") and totals["per_30_days"] is None)
    else:
        result["plan_comparison"] = advisor_economics.plan_comparison(p, current, result["pricing"], active)
        result["plan_comparison_hidden"] = advisor_economics.plan_comparison_hidden(p, current, result["pricing"])
    result["hardware_notes"] = advisor_hardware_notes(hw, p)
    result["limitations"] = _limitations(calls, stats, catalog, meta, validation)
    return result


def _answer(result, calls, meta):
    """The one answer in a sentence: the decision's summary, or why there is none."""
    decision = result.get("own_or_frontier")
    if decision and decision.get("workflows"):
        return decision["summary"]
    if not calls and meta:
        return metadata_advice(meta)
    if not calls:
        limits = size_limit_notes(result.get("stats") or {})
        if limits:
            return "No usable requests: " + " ".join(limits)
        return "No usable requests. Supply a supported conversation export, an application history folder or a ledger."
    return ("Keep what you use now: these requests are not agent sessions or conversations Onism can type, so it has no basis "
            "for a change.")


def _limitations(calls, stats, catalog, meta, validation):
    out = ["The answer is a best guess from public benchmarks and the structure of your logs. Nothing was run on your requests "
           "unless you passed a check-helper or check-quality file.",
           "Costs are list prices for the tokens in your logs. A flat plan is not billed this way."]
    if stats["priced_requests"] < len(calls):
        out.append(f"Only {stats['priced_requests']:,} of {len(calls):,} requests have complete list prices. Unpriced requests are not "
                   "counted as free: set rates in the profile or run onism refresh-catalog.")
    from_list = sorted({c.model for c in calls if catalog.get(c.model, {}).get("from_catalog")})
    if from_list:
        out.append("Prices for " + ", ".join(from_list[:5]) + (" and others" if len(from_list) > 5 else "")
                   + " come from the public model list. Long-context tiers, regional prices and contract discounts are not verified.")
    if stats["dated_requests"] < len(calls):
        out.append(f"Dates cover {stats['dated_requests']:,} of {len(calls):,} requests. Use --days for the true period.")
    snapshots = sum(bool(c.signals and c.signals.get("snapshot")) for c in calls)
    if snapshots:
        out.append(f"{snapshots:,} requests from cloud session pages keep the output count they had when their answer began to "
                   "stream, because the turn that holds their final count was not read: their output, and its cost, is a lower bound.")
    from_ledger = sum(c.signals is not None for c in calls)
    if from_ledger:
        out.append(f"{from_ledger:,} requests were read from a counts-only ledger, which keeps no text: their task signals were "
                   "worked out when they were recorded.")
    if stats.get("masked_requests"):
        n = stats["masked_requests"]
        out.append(f"{n:,} {'request' if n == 1 else 'requests'} had credential-like text masked, in the request or earlier in its "
                   "conversation, and were analyzed without it; check-quality never sends them to a model.")
    out.extend(size_limit_notes(stats))
    if stats.get("excluded"):
        n = stats["excluded"]
        reasons = [advisor_coverage.REASONS[k] for k in advisor_coverage.REASONS if stats.get(k)]
        out.append(f"{n:,} {'record was' if n == 1 else 'records were'} left out ("
                   + ("; ".join(reasons) if reasons else "unsupported records or unreadable files") + "). See the coverage counts.")
    if meta:
        out.append("Metadata records carry no prompts. They are not used for task typing, and no calls or sessions were inferred from them.")
        out.extend(meta["ambiguities"])
        if meta["incomplete"]:
            out.append("Some metadata records have no recorded cost. Observed totals are lower bounds.")
    if validation and any(v.get("provenance") == "simulated" for v in validation):
        out.insert(0, "SIMULATED: a validation file from a fake backend was supplied. Its counts are test fixtures, not measurements.")
    return out


def with_paths(report, paths):
    """A copy of `report` for the terminal, whose test commands name the paths just analyzed in place of LOGS. Saved reports keep
    the placeholders, so they never hold a path. A ledger keeps no text, so check-helper's SESSION_LOGS stays a placeholder."""
    if not paths:
        return report
    logs = " ".join(shlex.quote(str(p) if not str(p).startswith("-") else f"./{p}") for p in paths)   # never read as an option
    ledger = any((Path(p) / advisor_ledger.KEY).is_file() for p in paths)
    shown = copy.deepcopy(report)
    tests = [item.get("test") for _, item in advisor_report.open_items(shown)] + [t for _, t in advisor_report.verify_items(shown)]
    for test in tests:
        for key in ("command", "then"):
            if test and isinstance(test.get(key), str):
                text = re.sub(r"(?<=^onism )((?:check-quality|analyze) )LOGS\b", lambda m: m.group(1) + logs, test[key])
                if not ledger:
                    text = re.sub(r"(?<=^onism check-helper )SESSION_LOGS\b", lambda m: logs, text)
                test[key] = text
    return shown


def size_limit_notes(stats):
    """Input left out by a size or count limit, named with the limit: otherwise a large history reads as an empty one."""
    def files(n):
        return f"{n:,} {'file' if n == 1 else 'files'}"
    mib = advisor_sources.MAX_FILE >> 20
    out = []
    if stats.get("oversized_files"):
        n = stats["oversized_files"]
        out.append(f"{files(n)} over the {mib} MiB per-file limit {'was' if n == 1 else 'were'} not read. JSON Lines files "
                   "of any size are read, but a JSON file is read whole. If it holds a list of records, such as a chat export, "
                   "write it as JSON Lines, one record a line, and analyze that: `python3 -c \"import json,sys; d=json.load(open("
                   "sys.argv[1])); [print(json.dumps(r)) for r in (d if isinstance(d, list) else [d])]\" big.json > big.jsonl`.")
    if stats.get("oversized_members"):
        out.append(f"{files(stats['oversized_members'])} inside an archive over the {mib} MiB limit were not read. "
                   "Unpack the archive and analyze the folder.")
    if stats.get("limit_reached"):
        out.append(f"Reading stopped at the limit of {advisor_sources.MAX_FILES:,} files or "
                   f"{advisor_sources.MAX_TOTAL >> 20} MiB in all, so the rest was not read and the answer covers only what was. "
                   "Analyze fewer folders, or a shorter stretch of a long log, at a time.")
    return out


VALIDATE_COMMAND = "onism check-quality"


def advisor_hardware_notes(hw, p):
    """What was and was not checked about this computer, and how to enter it by hand."""
    notes = []
    if hw.get("manual"):
        notes.append("Hardware was entered by hand. Nothing was detected.")
    else:
        vendors = sorted({str(g.get("vendor") or "").lower() for g in hw.get("gpus") or [] if g.get("vendor")})
        if hw.get("os") == "Linux":
            notes.append("Detector status: memory and processor count come from the operating system's own files and were checked on a real Linux machine.")
        elif hw.get("os"):
            notes.append(f"Detector status: unverified on real {hw['os']} hardware. It was tested only on fixtures written from documented formats.")
        if vendors:
            notes.append("GPU detection for " + ", ".join(vendors) + " is unverified on real hardware: the readers were tested only on "
                         "fixtures written from documented command formats. Check the detected memory below.")
        elif hw.get("gpus") == []:
            notes.append("No GPU was detected. If you have one, detection may have missed it, so enter it by hand.")
    notes.append("To override any of this, set ram_gib and vram_gib in a profile, or machine ({\"gpus\": [{\"model\": \"...\", \"vram_gib\": 24}]}).")
    return notes


def metadata_advice(meta):
    low, high = meta["observed_usd_range"]["low"], meta["observed_usd_range"]["high"]
    if low is None:
        spend = "The records contain usage but no recorded charges."
    elif abs(high - low) < 5e-7:
        spend = f"Recorded spending in these files is ${low:,.4f}."
    else:
        spend = f"Recorded spending is between ${low:,.4f} and ${high:,.4f} because the sources may overlap."
    why = (" These are one lifetime total per session, with no per-request or per-day breakdown, so they can support no routing or "
           "model change." if meta.get("usage_totals") else "")
    return (spend + " Without conversation contents Onism cannot classify tasks or test replacements, so it makes no "
            "savings claim." + why + " Add a conversation export or application history to get routing advice.")


def run(a):
    advisor_exchange.check_options(a)
    costs, fits = advisor_exchange.context(a)
    found = {}
    blocks, cloud, roots = [], [], {}
    paths = list(a.paths)
    missing = [str(x) for x in paths if not Path(x).exists()]
    if missing:
        raise ConfigError("does not exist: " + ", ".join(missing[:3]) + ("" if len(missing) < 4 else " and more")
                          + ". Check the spelling, or run `onism analyze` with no path to find your AI apps automatically.")
    if a.source or a.all or (not paths and (not a.cloud or a.list_sources)):
        found = advisor_sources.discover(a.source)
        if not a.share:
            print("Discovered local files", {k: len(v) for k, v in found.items()})
        paths.extend(path for group in found.values() for path in group)
    if a.list_sources:
        print("Also read when you supply it: a usage totals table (CSV: session, created_at, updated_at, cost_usd and token columns), one lifetime total per session")
        print("Supplied files or folders", len(a.paths))
        return 0
    p = _profile(a)
    files = [*p.get("validation", []), *a.validation]
    if files:
        from . import advisor_validate
        base = a.profile.parent if a.profile else Path()
        p["validation"] = advisor_validate.load_many([f if isinstance(f, Path) else base / f for f in files])
    if a.helper_check:
        from . import advisor_helper
        p["helper_check"] = advisor_helper.load(a.helper_check)
        if p["helper_check"].get("simulated"):
            raise ConfigError("This helper check came from a test double (--simulated): it is a fixture, not a measurement")
    catalog = hardware.load_prices(a.prices) if a.prices else hardware.MODELS
    with tempfile.TemporaryDirectory() as folder:
        if a.cloud or (a.all and a.settings):
            if not a.settings:
                raise ConfigError("--cloud needs --settings with trusted HTTP sources")
            settings = config.load_json(a.settings)
            blocks = collect.load_sources(settings)
            if any(b["type"] != "http_json" for b in blocks):
                raise ConfigError("Use HTTP sources only. For trusted commands run collect separately.")
            for block in blocks:
                try:
                    trace = {}
                    records = collect.fetch(block, max_bytes=advisor_sources.MAX_FILE, trace=trace)
                    pull = collect.write_pull(block, records, folder)
                    roots[Path(folder) / block["name"]] = block["name"]
                    cloud.append(dict(source=block["name"], origin=collect.origin(block), requests=trace.get("requests", 0),
                                      records_returned=len(records), content_fetched=True))
                except (CollectError, OSError, UnicodeError, RecursionError) as exc:
                    # Do not echo server-provided error bodies into the user's terminal.
                    raise ConfigError("Cloud import failed. Check access, pagination and the 32 MiB source limit.") from exc
                paths.append(Path(folder) / pull["file"])
        elif a.settings:
            raise ConfigError("Use --cloud or --all to authorize configured HTTP sources")
        calls, stats = advisor_sources.read(paths, roots)
    stats["discovered_apps"] = {k: len(v) for k, v in found.items()}
    stats["configured_http_sources"] = len(blocks)
    stats["cloud_sources"] = [dict(c, calls_analyzed=stats.get("record_provenance", {}).get(c["source"], 0)) for c in cloud]
    stats["supplied_paths"] = len(a.paths)
    manual = {"ram_gib", "available_gib", "vram_gib", "disk_gib"}.issubset(p)
    machine = {"manual": True} if manual else hardware.detect()
    if a.ask and (calls or stats.get("_metadata")):
        p = _ask(p, stats, machine)
    report = build(calls, stats, p, machine, catalog,
                   advisor_catalog.load(a.catalog) if a.catalog else None,
                   advisor_bench.load(a.benchmarks) if a.benchmarks else None)
    if a.share:
        return advisor_exchange.share(report)
    saved, report = report, with_paths(report, a.paths)   # the terminal names your paths; the files written below do not
    plain = advisor_report.plain_summary(report)
    if not calls and not report.get("metadata") and not a.details:
        print(report["answer"])
        print("Try onism demo, onism analyze --list-sources, or onism analyze ./my-logs --ask.")
    else:
        print(advisor_report.summary(report) if a.details or not plain else "\n".join(plain) + "\n")
    if costs:
        print(costs)
    if fits is not None:
        print(advisor_exchange.fit_summary(fits, report))
    if a.explain_labels and a.out is None and report["tasks"].get("requests"):
        print("REQUEST LABELS")
        for row in report["tasks"]["requests"]:
            print(advisor_report._plain(f"#{row['request']}  {row['task']}  ({row['cue']})  {row['reason']}"))
    if a.show_next:
        from . import advisor_next
        print()
        advisor_next.show(report)
    if a.band:
        from . import advisor_band
        advisor_band.save(a.band, advisor_band.summarize(saved))
        whole = advisor_band.save_report(a.band, advisor_report.markdown(saved))
        print("Band written to", a.band, "and its report to", whole)
    if a.out is None:
        return 0
    out = a.out
    try:
        out.mkdir(mode=0o700, parents=True)
        _write(out / "report.md", advisor_report.markdown(saved))
        _write(out / "report.json", json.dumps(advisor_report.for_json(saved), indent=2, allow_nan=False) + "\n")
    except OSError as exc:
        raise ConfigError("Choose a new writable output directory with --out") from exc
    print("Reports written to", out)
    return 0
