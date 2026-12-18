"""Private, offline views over the advisor's aggregate fields only."""

import re
import textwrap
from decimal import Decimal, ROUND_HALF_UP
from html import escape

from . import advisor_confidence, advisor_machines, advisor_sensitivity, advisor_speed


def short_span(report):
    """'about 15 hours' or '5 days' when the history is under 28 days (amounts are for that span, not a month), else None."""
    pr = report.get("pricing") or {}
    if pr.get("days_stated") is not None:
        return None  # the user stated the window: amounts are scaled from it and say so (pricing basis), not "observed"
    return pr.get("observed_span") if observed_days(report) is not None else None


SHORT_HIDDEN = ("plan_comparison",)


def for_json(report):
    """The report as written to report.json. A history under 28 days hides the plan comparison in the console and the
    Markdown, so the JSON carries null for it too, with a note."""
    if not short_span(report):
        return report

    def walk(value):
        if isinstance(value, dict):
            return {k: (None if k in SHORT_HIDDEN else walk(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value
    out = walk(report)
    out["hidden_for_short_history"] = dict(
        fields=list(SHORT_HIDDEN), observed_span=(report.get("pricing") or {}).get("observed_span"),
        note="These fields are null because the history is under 28 days; a rate from a window this short is not a "
             "month of use. Provide `days` in the profile to scale from a stated window.")
    return out


def plan_lines(report):
    """The plan comparison as plain sentences: the sentence and its caveat, or a note that it is not shown for a short history."""
    c = report.get("plan_comparison")
    if isinstance(c, dict):
        return [c["sentence"], c["caveat"]]
    if report.get("plan_comparison_hidden"):
        return ["Plan comparison is not shown: the history is under 28 days, so the API-equivalent is not scaled to a month and "
                "a flat plan cannot be compared with it."]
    return []


def unit(report, monthly=" / month"):
    """' / month', or for a history under 28 days the span observed (the amounts are not a monthly rate)."""
    span = short_span(report)
    return f" ({span} observed)" if span else monthly


def observed_days(report):
    """The span of a history shorter than 28 days (amounts are for that span, not a month), else None."""
    days = (report.get("pricing") or {}).get("observed_days")
    return days if isinstance(days, int) and days < 28 else None


def pricing_note(report):
    """One plain sentence when some requests have no list price, naming the model ids (public strings)."""
    pr = report.get("pricing") or {}
    extra = pr.get("excluded_credential_like")
    left = (f" Not included: {extra['requests']:,} requests left out as credential-like would add "
            f"{_money(extra['api_equivalent_usd'])} at list prices (token counts only)." if extra and extra["models"] else "")
    if not pr.get("unpriced_requests"):
        return ((pr.get("basis") or "") + left).strip() if (pr.get("basis") or left) else None
    names = ", ".join(f"{m['model']} ({m['requests']:,} requests)" for m in pr["unpriced"][:5])
    reason = pr["unpriced"][0]["reason"]
    return (f"No list price for {pr['unpriced_requests']:,} of {pr['priced_requests'] + pr['unpriced_requests']:,} requests ({reason}): "
            f"{names}. They are not counted as free. Set rates in the profile or run onism refresh-catalog.")


def _money(amount):
    if amount is None:
        return "Unknown"
    if 0 < abs(amount) < .005:
        return (">−" if amount < 0 else "<") + "$0.005"
    return f"-${abs(amount):,.2f}" if amount < 0 else f"${amount:,.2f}"


def _usd(amount):
    """Small observed charges keep their precision. Never round a real charge to zero."""
    if amount is None:
        return "Unknown"
    return f"${amount:,.2f}" if abs(amount) >= 1 else f"${amount:,.4f}"


def _share(count, total):
    if not total:
        return "—"
    if 0 < count / total < .0005:
        return "<0.05%"
    return f"{count / total:.1%}"


def _plain(value):
    return " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", " ", str(value)).split())


def _md(value):
    return re.sub(r"([\\|`*_[\]#])", r"\\\1", escape(_plain(value), quote=False))


def speed_lines(v):
    """What a quality check measured of the candidate's speed, one line per workflow. A hand-edited value that is not a
    positive number is left out."""
    cand = v.get("candidate") or {}
    where = "on this computer" if cand.get("route") == "local" else "from its endpoint"
    out = []
    for w in v.get("workflows") or ():
        rate, n = w.get("output_tokens_per_second"), w.get("speed_calls")
        if type(rate) not in (int, float) or not rate > 0 or type(n) is not int or n < 1:
            continue
        median = w.get("median_ms")
        call = f", median call {median / 1000:.1f} s" if type(median) in (int, float) and median >= 0 else ""
        basis = ("SIMULATED by a fake backend, not a measurement" if v.get("provenance") == "simulated"
                 else "MEASURED end to end, prompt reading included; an agent job makes many such calls in a row")
        out.append(f"Speed {where}, {w.get('id', '?')}: {rate:,.1f} output tokens a second over {n} "
                   f"{'call' if n == 1 else 'calls'}{call}. {basis}.")
    return out


def validation_notes(report):
    """One line for each validation count that was not used, naming its file, its counts and why. Empty when all were used."""
    out = []
    for v in report.get("validation") or ():
        cand = v.get("candidate") or {}
        for sk in v.get("skipped") or ():
            out.append(f"NOT USED: validation file {v.get('file', '?')} (candidate {cand.get('model', 'unknown')}, {v.get('created', 'undated')}): "
                       f"{sk['successes']}/{sk['total']} for {sk['task']} on {sk['model']}. Reason: {sk['reason']}.")
    return out


def _scope(report):
    stats = report["stats"]
    totals = (report.get("metadata") or {}).get("usage_totals")
    if report.get("metadata") and not stats["requests"] and not totals:
        files = f"{stats['files']:,} {'file' if stats['files'] == 1 else 'files'}"
        return " · ".join([report["period"], "Usage records only", files])
    if totals and not stats["requests"]:
        files = f"{stats['files']:,} {'file' if stats['files'] == 1 else 'files'}"
        return " · ".join([report["period"], f"{totals['sessions']:,} lifetime session totals", files])
    counts = (f"{stats[k]:,} {k[:-1] if stats[k] == 1 else k}" for k in ("requests", "sessions", "files"))
    return " · ".join([report["period"], *counts])


def _bar(label, fraction):
    """The visible value is also the accessible equivalent of the decorative bar."""
    return label, min(1., max(0., fraction))


def _distribution(count, total):
    return _bar(f"{count:,} ({_share(count, total)})", count / total if total else 0)


def _meta_rows(meta):
    rows = []
    for kind, k in meta["kinds"].items():
        requests = ("no request count" if kind == "usage_totals" else "—") if k["requests"] is None else f"{k['requests']:,.0f}" + (
            "" if k["requests_known"] == k["records"] else " (partial)")
        tokens = "—" if k["input_tokens"] is None and k["output_tokens"] is None else (
            f"{(k['input_tokens'] or 0):,.0f} in / {(k['output_tokens'] or 0):,.0f} out")
        rows.append((k["label"], requests, tokens, (_usd(k["observed_usd"]) + (" (partial: some records have no charge)" if k["usd_records"] < k["records"] else "")) if k["observed_usd"] is not None else "No charges recorded"))
    return rows


def _meta_notes(meta):
    low, high = meta["observed_usd_range"]["low"], meta["observed_usd_range"]["high"]
    notes = ["Evidence kinds are kept separate. Observed amounts come from the records. List-price estimates are never added to them.",
             "No prompts, calls, sessions or task labels were created from these records."]
    if low is not None:
        notes.append(f"Observed spending: {_usd(low)}" + ("" if abs(high - low) < 5e-7 else f" to {_usd(high)} if the sources overlap or not")
                     + (f". Roughly {_usd(meta['monthly_equivalent']['low'])}" + ("" if abs(meta['monthly_equivalent']['high'] - meta['monthly_equivalent']['low']) < 5e-7 else f" to {_usd(meta['monthly_equivalent']['high'])}") + " per 30 days."
                        if meta["monthly_equivalent"] else ". Not scaled to a month: the records cover under 28 days or have no dates."))
    for kind, eq in meta["api_equivalent"].items():
        if eq["usd"] is not None:
            notes.append(f"API-equivalent estimate for {meta['kinds'][kind]['label'].lower()} at list prices: {_usd(eq['usd'])} "
                         f"({eq['records_priced']} records priced, {eq['records_unpriced']} without a list price). Estimate only.")
    t = meta.get("usage_totals")
    if t:
        notes.append(f"Source: {t['sessions']:,} sessions, one lifetime total each, with no per-request or per-day breakdown, so nothing is spread "
                     f"over time. Window: first creation to last update, {t['window_days']:.0f} days.")
        if t["total_usd"] is not None:
            notes.append(f"Cost as recorded by the source (not Verified; it is not known whether it is a bill or a list-price figure): "
                         f"{_usd(t['total_usd'])} in total"
                         + (f", an average of {_usd(t['per_30_days'])} per 30 days over the window (an average, not a monthly series)."
                            if t["per_30_days"] is not None else ". Not scaled to a month: the window is under 28 days."))
            if t["largest_share"] is not None:
                notes.append(f"The largest session is {t['largest_share']:.0%} of the recorded cost"
                             + (f"; without it the average is {_usd(t['without_largest_per_30_days'])} per 30 days"
                                if t["without_largest_per_30_days"] is not None else "")
                             + (f", and without the three largest {_usd(t['without_top3_per_30_days'])}"
                                if t["without_top3_per_30_days"] is not None else "") + ".")
        notes.append("Model labels in this table are stored labels and may differ from the model that actually ran, so no list price is "
                     "recomputed from them. Parent and child sessions may count the same usage twice, and a session still running keeps growing.")
        if t["rejected_rows"]:
            notes.append(f"{t['rejected_rows']} rows were rejected (bad dates or numbers, an update before its creation, or a formula-like cell) and are not summed.")
    notes.extend(meta["ambiguities"])
    if meta["dedup"]:
        notes.append("Removed " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in meta["dedup"].items()) + ".")
    return notes


def _label(key):
    return str(key).replace("_", " ").capitalize()


def _fmt(value):
    """Any JSON value as short plain text. Hostile text is cleaned later by the renderers."""
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}" if abs(value) >= 1 or value == 0 else f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "; ".join(_fmt(v) for v in value) if value else "—"
    if isinstance(value, dict):
        return ", ".join(f"{_label(k)}: {_fmt(v)}" for k, v in value.items()) if value else "—"
    return str(value)


def _flat(obj, path=""):
    """(label, text) pairs for a nested object. Lists of records become numbered groups."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _flat(value, f"{path} · {_label(key)}" if path else _label(key))
    elif isinstance(obj, (list, tuple)) and any(isinstance(v, (dict, list)) for v in obj):
        for i, value in enumerate(obj, 1):
            yield from _flat(value, f"{path} {i}" if path else str(i))
    else:
        yield path or "Value", _fmt(obj)


def _pct_or_dash(x):
    return "—" if x is None else f"{x:.0%}"


def agent_cost_lines(report):
    """Console lines for where the cost of agent work goes (HEURISTIC, list prices)."""
    a = report.get("agent_costs")
    if not a:
        return []
    span = report.get("period") or "the history"
    out = ["", "WHERE THE COST GOES  /  list prices, HEURISTIC, " + span]
    for m in a["models"][:3]:
        out.append(f"  {m['model']}: {m['share_of_requests']:.0%} of requests, {_pct_or_dash(m['share_of_cost'])} of cost")
    top = ", ".join(f"{k['kind']} {_pct_or_dash(k['share_of_cost'])}" for k in a["kinds"][:4])
    out.append(f"  By kind of turn: {top}.")
    big = [c for c in a["context"] if c["band"] in ("128K to 200K", "over 200K")]
    if big:
        out.append(f"  Turns with over 128K tokens of context: {_pct_or_dash(sum(c['share_of_cost'] or 0 for c in big))} of cost.")
    light = a.get("light_turns_on_strongest_model")
    if light and light["requests"]:
        out.append(f"  Light turns on {light['model']} ({light['share_of_requests']:.0%} of requests) would cost "
                   f"{_money(light['difference'])} less on {light['alternative']} ({_pct_or_dash(light['share_of_total_cost'])} of cost); "
                   "quality untested.")
    fit = a.get("local_fit")
    if fit:
        out.append(f"  A local model with a {fit['context']:,}-token context could at most take {fit['share_of_requests']:.0%} "
                   f"of requests ({_pct_or_dash(fit['share_of_cost'])} of cost), by context size alone.")
    lines = []
    for x in out:
        lead = "  " if x.startswith("  ") else ""
        lines.extend(textwrap.wrap(x.strip(), width=78, initial_indent=lead, subsequent_indent=lead + "  ") or [""])
    return lines


def _short(model):
    return str(model).split("/")[-1] if model else "an open model"


PLAIN_NAMES = {"agent: build and run": "agent jobs that run commands and edit files",
               "orchestration": "agent jobs that hand work to helper agents",
               "agent: research and reading": "agent jobs that read and search",
               "conversation and writing": "writing and conversation", "quick question": "single requests"}


def _round(n):
    return f"{round(n, -3):,.0f}" if n >= 10_000 else f"{n:,}"


def _span(a, b):
    return f"{a:.0%}" if round(a, 2) == round(b, 2) else f"{a:.0%} to {b:.0%}"


def _cents(share):
    return f"{share * 100:.0f}¢"


FAMILY_WORDS = {"compaction": "condensing an agent's history", "summarization": "faithful summaries", "tool_calling": "tool use"}


def _public_why(ev, choice):
    """The public scores that vouch for a paid helper, against the bars it was held to."""
    refs = ev.get("refs") or {}
    parts = []
    for fam, score in (choice.get("scores") or {}).items():
        bar = (choice.get("bars") or {}).get(fam)
        parts.append(f"{FAMILY_WORDS.get(fam, fam)} {score:.2f}" + (f" against {bar:.2f} ({refs[fam]['label']})" if bar is not None else ""))
    missing = [FAMILY_WORDS.get(f, f) for f in choice.get("missing") or ()]
    return ("on public tests, " + "; ".join(parts) + "." if parts else "") + (
        f" No public score yet for its {' or '.join(missing)}." if missing else "")


def _missing_why(x):
    if x.get("fail"):
        return "it scores below the bar on " + " and ".join(FAMILY_WORDS.get(f, f) for f in x["fail"]) + "."
    return "no public test has scored it on " + ", ".join(FAMILY_WORDS.get(f, f) for f in x.get("missing") or ()) + "."


def _weak_helper(m):
    """What to do when a measured helper drops too many key facts, from its counts per kind of output."""
    from .advisor_decide import KEEP_MIN
    kept = m.get("facts_kept")
    if kept is None or kept >= KEEP_MIN:
        return ""
    runs = (m.get("by_kind") or {}).get("command run") or {}
    reads = (m.get("by_kind") or {}).get("file read") or {}
    text = (f" That is too few to trust (Onism wants {KEEP_MIN:.0%}): a report that drops an error costs the boss a retry,"
            " so do not hand off yet.")
    if reads and runs and (runs.get("facts_kept") or 0) > (reads.get("facts_kept") or 0):
        text += (f" It did better on command runs ({runs['facts_kept']:.0%}) than on file reads ({reads['facts_kept']:.0%}): keep file"
                 " reads with the boss, ask the helper to quote every error line and file name, and measure again.")
    else:
        text += " Ask the helper to quote every error line and file name, and measure again."
    return text


def _mix_plan(report, main, pl, mix):
    """The plan for agent work run as a mix: one line of what to do per step, then one line of why, from the logs."""
    w = (report.get("workflow_types") or {}).get("workflows") or []
    mixes = (next((x for x in w if x["workflow"] == main["workflow"]), {}) or {}).get("model_mix", [])
    bosses = [m["model"] for m in mixes if (m.get("share_of_cost") or 0) >= 0.10][:2]
    planner = " and ".join(_short(m) for m in bosses) if bosses else "the AI you pay for"
    several = " and " in planner
    cp = mix.get("cost_parts") or {}
    steps, why = [], []
    if cp:
        long = min(1., cp["long_outputs"] + cp.get("long_output_writes", 0))
        why.append(f"{_cents(1 - long)} of every $1 is {'their' if several else 'its'} own work; the other {_cents(long)} is "
                   "re-reading and caching long command outputs, the part a helper can take.")
    if pl.get("contenders"):
        c = pl["contenders"][0]
        why.append((f"Your jobs run {pl['loop_p90']}+ steps in a row, so the bar is {pl['bar'] * 100:.0f} points; "
                    if pl.get("loop_p90", 0) >= 10 else f"The bar is {pl['bar'] * 100:.0f} points; ")
                   + (f"the closest open model, {_short(c['model'])}, is {-c['gap'] * 100:.0f} points lower" if c["gap"] < 0 else
                      f"the closest open model, {_short(c['model'])}, scores {c['gap'] * 100:.0f} points higher")
                   + (f" and needs {c['tier']}." if c.get("tier") else "."))
    steps.append(f"Keep {planner} as the boss{'es' if several else ''}: {'they plan' if several else 'it plans'}, decide"
                 f"{'' if several else 's'} and edit{'' if several else 's'}.\n" + "\n".join(f"     {'Why' if i == 0 else 'Also'}: {x}" for i, x in enumerate(why)))
    tools = [t for t in mix.get("tools", []) if t["handed"] and t["saved_share"][1] >= 0.01]
    if tools:
        top = tools[0]
        total = (f"; with every tool's, {_span(*mix['saved_share'])}"
                 if mix.get("saved_share") and _span(*mix["saved_share"]) != _span(*top["saved_share"]) else "")
        steps.append(f"Hand long command outputs to a helper: {top['handed']:,} of your {top['steps']:,} {top['tool']} calls printed "
                     f"2,000+ tokens. Estimated reduction in usage is {_span(*top['saved_share'])}{total}.\n"
                     "     Why: the boss re-reads each one on every later step; shorter outputs cost as much to hand off as they save.")
    reports = next((r for r in mix.get("reasons", []) if r.startswith("Your existing subagents hand back")), None)
    if reports:
        size = _round(int(reports.split("median ")[1].split(" tokens")[0].replace(",", "")))
        steps.append(f"Ask your helper agents for short reports: each now hands back about {size} tokens, which the boss "
                     "carries for the rest of the job.")
    hosted = next((h for h in mix.get("helpers", []) if h["kind"].startswith("hosted") and h["net_share"][0] > 0), None)
    owned = next((h for h in mix.get("helpers", []) if h["kind"].startswith("owned")), None)
    pick = mix.get("owned_choice") or {}
    who = []
    if hosted:
        ev = mix.get("hosted_evidence") or {}
        why = _public_why(ev, (hosted.get("evidence") or {}))
        lead = ("a model you already use" if hosted["kind"] == "hosted, already used" else "a cheaper paid model")
        who.append(f"Now: {_short(hosted['model'])}, {lead}. Estimated net reduction in usage is {_span(*hosted['net_share'])} after its own cost."
                   + (f"\n        Why: {why}" if why else "")
                   + "".join(f"\n        Not {_short(x['model'])}: {_missing_why(x)}" for x in ev.get("yours", [])
                             if x["model"] != hosted["model"]))
    elif (mix.get("hosted_evidence") or {}).get("yours"):
        ev = mix["hosted_evidence"]
        who.append("No paid helper yet: " + "; ".join(f"{_short(x['model'])}: {_missing_why(x)}" for x in ev["yours"])
                   + ", and no cheaper paid model has a public score for condensing an agent's history.")
    if owned and pick.get("model"):
        head = (f"Next: {_short(owned['model'])} on {pick['tier']}." if hosted else
                f"If you have {pick['tier']}: {_short(owned['model'])}, run yourself.")
        if pick.get("tool") is None:
            why = (f"Why: the smallest open model that public tests vouch for" + (", and it fits here" if pick.get("fits_here") else "")
                   + ": it condenses an agent's history "
                   f"about as well as {pick['compaction_label']} ({pick['compaction']:.2f} vs {pick['compaction_bar']:.2f}).")
        else:
            why = (f"Why: the smallest open model with faithful summaries ({pick['summary']:.2f}"
                   + (f" vs {pick['summary_ref']:.2f}" if pick.get("summary_ref") is not None else "")
                   + f") and tool use near {'paid models' if pick.get('fair_reference') else 'the best open one'} "
                   f"({pick['tool']:.2f} vs {pick['bar']:.2f})."
                   if pick.get("summary") is not None else
                   f"Why: tool use near {'paid models' if pick.get('fair_reference') else 'the best open one'} "
                   f"({pick['tool']:.2f} vs {pick['bar']:.2f}).")
        lines = [head, why]
        lost = pick.get("rejected") or []
        if lost:
            lines.append("Not " + "; not ".join(f"{_short(x['model'])}: {x['why']}" for x in lost[:2]) + ".")
        value = pick.get("value_per_30_days")
        if value is not None and not pick.get("worth_buying") and not pick.get("fits_here"):
            lines.append("Only on a machine you already have: the hand-offs are worth "
                         + (f"about ${value:,.0f}" if value >= 1 else "under $1") + " per 30 days.")
        gaps = (["condensing an agent's history"] if pick.get("compaction") is None and pick.get("compaction_benchmarks") else []) + (
            ["tool use"] if pick.get("tool") is None else ["tool use against paid models"] if not pick.get("fair_reference") else [])
        if gaps:
            lines.append("Public tests are partial here: no score for its " + " or for ".join(gaps) + ".")
        who.append("\n        ".join(lines))
    elif owned:
        who.append(f"Next: {_short(owned['model'])}, run yourself, to test with onism check-quality: no open model has public "
                   "tool-use scores to pick one on paper.")
    helper = next((t for t in main.get("training") or () if t["direction"] == "helper" and t["verdict"] == "worth trying"), None)
    if helper:
        who.append(f"Later: train {_short(helper['base'])} as your helper, so it runs on {helper['tier']} (see Training).")
    if who:
        steps.append("Which helper:\n" + "\n".join(f"     {chr(97 + i)}. {x}" for i, x in enumerate(who)))
    setup = setup_command(mix)
    if setup:
        steps.append(f"Set it up: {setup}\n"
                     "     What it does: prints the commands that measure the helper on your own outputs first, and a rule "
                     "for your agent's instructions. Long commands then run as onism condense -- COMMAND: short outputs pass "
                     "through unchanged; the boss gets the helper's short report of a long one, the error lines it left out "
                     "and the file with the full output.")
    return steps


def setup_command(mix):
    """The `onism setup-helper` command for the helper a hybrid plan starts with, or None when no helper is ready to try:
    one you measured and that kept the key facts, else a paid helper public tests vouch for, else one you run yourself on a
    computer that holds it."""
    helpers = mix.get("helpers") or []
    if mix.get("measured") and _weak_helper(mix["measured"]):
        return None
    measured = next((h for h in helpers if h["kind"] == "owned, measured"), None)
    if measured:
        return f"onism setup-helper --helper {measured['model']}"
    hosted = next((h for h in helpers if h["kind"].startswith("hosted") and h["net_share"][0] > 0), None)
    if hosted:
        return f"onism setup-helper --helper {_short(hosted['model'])} --hosted"
    pick = mix.get("owned_choice") or {}
    if pick.get("model") and pick.get("passes") and (pick.get("fits_here") or pick.get("worth_buying")):
        return f"onism setup-helper --helper {pick.get('tag') or pick['model']}"
    return None


VERDICT_WORDS = {"worth trying": "WORTH TRYING", "not yet": "NOT YET", "not worth it": "NOT WORTH IT", "not needed": "NOT NEEDED"}
ORDER = {"worth trying": 0, "not needed": 1, "not yet": 2, "not worth it": 3}


def training_lines(decision, only_worth_trying=True):
    """Would training an open model help, per direction: verdict, why and how. Main work first, then the rest.
    The first answer names only the directions worth trying; --details gives every verdict."""
    items, seen = [], set()
    for w in decision["workflows"]:
        for part in w.get("parts") or [w]:
            for t in part.get("training") or ():
                key = (t["direction"], t["title"])
                if only_worth_trying and t["verdict"] != "worth trying":
                    continue
                if key in seen or (w is not decision["workflows"][0] and t["verdict"] != "worth trying" and not t.get("examples")):
                    continue
                seen.add(key)
                items.append((w is not decision["workflows"][0], ORDER.get(t["verdict"], 9), t))
    if not items:
        return []
    out = ["", "Training an open model:"]
    for _, _, t in sorted(items, key=lambda x: (x[0], x[1])):
        out.append(f"  - {t['title']}: {VERDICT_WORDS.get(t['verdict'], t['verdict'].upper())}.")
        out += [f"     {x}" for x in t["why"][:2]]
    return out


STALE_DAYS = 90   # the model list and the public scores change fast: older than this, the answer may miss newer models


def stale_data(report, today=None):
    """A line saying the bundled model list or benchmark scores are old, or None."""
    from datetime import date
    today = today or date.today()
    old = []
    for name, value in (report.get("data_dates") or {}).items():
        try:
            age = (today - date.fromisoformat(str(value)[:10])).days
        except ValueError:
            continue
        if age > STALE_DAYS:
            old.append(f"the {'model list' if name == 'catalog' else 'public scores'} ({value[:10]}, {age} days old)")
    if not old:
        return None
    return ("Onism's bundled data is old: " + " and ".join(old) + ". Newer models may change the answer: run onism "
            "refresh-catalog, or install a newer Onism.")


def _pct_span(x, of="of"):
    """A share range in words: "14% to 22% of", or "3.7 to 5.3 times" once the low end is over the whole."""
    if x[0] >= 1:
        lo, hi = (f"{v:.1f}" for v in x)
        return (lo if lo == hi else f"{lo} to {hi}") + " times"
    lo, hi = (round(v * 100) for v in x)
    return (f"{lo}%" if lo == hi else f"{lo}% to {hi}%") + (f" {of}" if of else "")


def _dollars(span):
    lo, hi = span
    return f"${lo:,.0f}" if round(lo) == round(hi) else f"${lo:,.0f} to ${hi:,.0f}"


def plan_fit_lines(report):
    """Your busiest windows against public measurements of your provider's flat plans, in plain sentences."""
    load = report.get("plan_load") or {}
    fit = load.get("plans")
    if not fit:
        return []
    rows = {r["plan"]: r for r in fit["plans"]}
    cur = rows.get(fit.get("current"))
    out = []
    if cur:
        text = (f"Your plan's limits, from public measurements of real accounts: on {cur['plan']} (${cur['monthly']:,.0f} a month) "
                f"your busiest week used {_pct_span(cur['busiest_week_share'])} the weekly limit"
                + (f" and a usual week {_pct_span(cur['usual_week_share'], None)}" if cur.get("usual_week_share") else ""))
        five = cur.get("busiest_five_hour_share")
        if five:
            text += (f"; your busiest 5 hours used {_pct_span(five)} the 5-hour limit"
                     + (", so on heavy days that is the limit you meet first." if five[1] >= 1 else "."))
        else:
            text += "."
        out.append(text)
        sure = rows.get(fit.get("cheapest_that_holds")) if fit.get("cheapest_holds_fully") else None
        may = rows.get(fit.get("cheapest_that_may_hold"))
        name = lambda r: f"{r['plan']} (${r['monthly']:,.0f} a month)"
        where = " and ".join(f"busiest {t}" for t in cur.get("tight") or ()) or "busiest use"
        if cur["holds"]:
            if sure and sure["monthly"] < cur["monthly"]:
                out.append(f"{name(sure)} would hold your busiest week and busiest 5 hours too: about "
                           f"${cur['monthly'] - sure['monthly']:,.0f} a month less.")
            elif may and may["monthly"] < cur["monthly"]:
                out.append(f"Your plan holds your use. {name(may)} may too: its measured limits range around your "
                           + " and ".join(f"busiest {t}" for t in may["tight"]) + ".")
            else:
                out.append("Your plan holds your use, and no cheaper plan does.")
        elif cur["may_hold"]:
            out.append(f"It may hold your use: public measurements of its limit range around your {where}"
                       + (f". {name(sure)} surely holds it; if meeting the limit now and then is fine, keep yours."
                          if sure and sure["monthly"] > cur["monthly"] else "."))
        else:
            bigger_may = may if may and may["monthly"] > cur["monthly"] else None
            out.append(f"Your {where} went above what public measurements put this plan at"
                       + (f"; {name(bigger_may)} may hold it" if bigger_may else "")
                       + (f"{' and' if bigger_may else ';'} {name(sure)} surely does." if sure and sure["monthly"] > cur["monthly"] else
                          "." if bigger_may else "; no plan measured would hold it, so pay per use for the overflow."))
    else:
        sure = rows.get(fit.get("cheapest_that_holds")) if fit.get("cheapest_holds_fully") else None
        may = rows.get(fit.get("cheapest_that_may_hold"))
        if sure or may:
            edge = may if may and (not sure or may["monthly"] < sure["monthly"]) else None
            out.append("From public measurements of real accounts, the cheapest plan that would hold your busiest week and "
                       "busiest 5 hours is "
                       + (f"{edge['plan']} (${edge['monthly']:,.0f} a month), at the edge of its measured limits" if edge else "")
                       + ("; surely, " if edge and sure else "")
                       + (f"{sure['plan']} (${sure['monthly']:,.0f} a month)" if sure else "") + ".")
    week_only = rows.get(fit.get("holds_week_not_five_hours"))
    named = {fit.get("cheapest_that_may_hold"), fit.get("cheapest_that_holds")}
    if week_only and (not cur or week_only["monthly"] < cur["monthly"]) and week_only["plan"] not in named:
        out.append(f"{week_only['plan']} (${week_only['monthly']:,.0f}) would hold your busiest week, not your busiest 5 hours "
                   f"({_pct_span(week_only['busiest_five_hour_share'])} its 5-hour limit).")
    ch = load.get("change")
    if out and ch and ch["saved_share"][1] > 0 and ch["stretch"][1] >= 1.05:
        lo, hi = (f"{x:.2g}" for x in ch["stretch"])
        by = (_short(load["change_by"]) + " as helper" if load.get("change_by") and "/" in str(load["change_by"])
              else "the hand-offs")
        out.append(f"With {by}, {'the same' if cur else 'a'} plan would carry about {lo if lo == hi else lo + ' to ' + hi} "
                   "times as much work before a limit.")
    return out


def open_items(report):
    """Every part of the answer that public tests cannot settle yet, with its workflow: [(workflow, item)]."""
    d = report.get("own_or_frontier") or {}
    out, seen = [], set()
    for w in d.get("workflows") or ():
        for part in w.get("parts") or [w]:
            for item in part.get("deciding") or ():
                key = (item["about"], item.get("model"), item["missing"])
                if key not in seen:
                    seen.add(key)
                    out.append((w["workflow"] if not w.get("parts") else f"{w['workflow']} ({part['workflow']})", item))
    return out


def measured_tasks(report):
    """Tasks whose verdict a quality check on your own requests decided (profile outcomes), in answer order."""
    d = report.get("own_or_frontier") or {}
    found = [(part.get("plain") or {}).get("task") for w in d.get("workflows") or () for part in w.get("parts") or [w]
             if (part.get("plain") or {}).get("measured")]
    return list(dict.fromkeys(t for t in found if t))


def sensitivity_lines(report):
    """--details and the saved report: for each workflow, the bars that flip it when moved one step, or that none do."""
    result = report.get("sensitivity")
    if not result:
        return []
    out = []
    for w in (report.get("own_or_frontier") or {}).get("workflows") or ():
        for line in advisor_sensitivity.lines(result, w["workflow"]):
            out.append(f"{w['workflow']}: {line}")
    if result.get("unchecked"):
        out.append("Not checked in time: " + ", ".join(result["unchecked"]) + ".")
    return out


def verify_items(report):
    """Every "run your own model" answer made from public tests, with the check that would confirm it: [(workflow, test)]."""
    d = report.get("own_or_frontier") or {}
    out = []
    for w in d.get("workflows") or ():
        for part in w.get("parts") or [w]:
            if part.get("verify"):
                out.append((w["workflow"] if not w.get("parts") else f"{w['workflow']} ({part['workflow']})", part["verify"]))
    return out


def verify_lines(report):
    """Before you switch: the commands that measure the switch on your own requests. Shown whenever the answer says to
    move work to your own model and nothing measured it yet."""
    items = verify_items(report)
    if not items:
        return []
    where = {"here": "These run the model on this computer, show a preview first and send nothing elsewhere:",
             "rent": "The model does not fit this computer: run these on a rented machine that holds it (an hour is "
                     "enough). They show a preview first:",
             "buy": "The model does not fit this computer: before buying one, run these on a rented machine that holds "
                    "it (an hour is enough). They show a preview first:"}
    out = ["", "Before you switch, check it on your own requests. " + where[items[0][1].get("where", "here")]]
    for _, t in items[:2]:
        out += ["      " + c for c in (t.get("pull"), t["command"], t["then"]) if c]
        out.append(f"    Result: {t['flips']}.")
    return out


def settle_lines(report):
    """What would settle each open part, in one short line each: the public score that is missing and what it would change.
    `--next` gives the full detail and the optional test on your own requests."""
    items = open_items(report)
    if not items:
        return []
    out, seen = ["", "What would settle it (add --next for details)"], {}
    for name, item in items:
        key = (item["about"], item.get("model"), item.get("short_missing"))
        if key in seen:
            seen[key][0].append(name)
            continue
        seen[key] = ([name], item)
    for names, item in seen.values():
        where = " and ".join(dict.fromkeys(PLAIN_NAMES.get(n.split(" (")[0], n.split(" (")[0]) for n in names))
        flip = item.get("short_flip") or item["public"]
        if len(names) > 1:
            flip = flip.split(" (saves")[0]   # the saving differs per workflow: --next gives each
        out.append(f"  - {where[:1].upper() + where[1:]}: {item.get('short_missing') or item['missing']}. "
                   f"{flip[:1].upper() + flip[1:]}.")
        test = item.get("test") or {}
        if test.get("pull"):
            out += ["    Or settle it yourself now. It runs a model on this computer, after a preview:",
                    "      " + test["pull"], "      " + test["command"]]
    return out


def is_command(line):
    """A command line to copy: printed whole, never wrapped, so it still runs when pasted."""
    return line.lstrip().startswith(("onism ", "ollama pull "))


def _own_models(w):
    models = sorted(set((w.get("tasks") or {}).values()))
    return " and ".join(_short(m) for m in models) if models else "your own model"


def _own_where(w):
    """', on a rented machine that holds it (8 x RTX A5000, about $103 a month against about $353 for this work now)'."""
    machine = w.get("machine") or {}
    best = machine.get("cheapest")
    if not best:
        return ""
    return (f", on {'a rented' if best['kind'] == 'rent' else 'a'} machine that holds it ({best['name']}, about "
            f"{advisor_machines.usd(best['monthly'])} a month"
            + (f" against about ${machine['covered_cost']:,.0f} for this work now" if machine.get("covered_cost") else "") + ")")


def _monthly_usd(amount):
    # Token prices often land on a half-cent. Round only for display.
    return f"${Decimal(str(round(amount, 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


def _route_cost(workflow):
    """Describe one candidate at a time. Never sum independently evaluated alternatives."""
    bill = workflow.get("billing")
    if not bill:
        return []
    n, total = bill["requests"], workflow["requests"]
    model = _own_models(workflow)
    listed, local = bill["covered_api"], bill["local_monthly"]
    basis, delta = bill["basis"], bill["monthly_change"]
    lines = [f"{model} could cover {n:,} of {total:,} requests in this workflow."]
    if basis == "unknown period":
        lines.append("Monthly savings are unknown. Use at least 28 days of dated history or specify the true period with --days.")
        return lines
    if basis == "fixed plan":
        lines.append("Keeping the fixed plan saves $0 in subscription fees. Local running costs would be extra.")
    elif basis == "cancel plan":
        lines.append(f"The ${bill['avoidable']:,.2f} monthly fee disappears only if you cancel. Check quality and unlogged use first.")
    elif listed is None:
        lines.append("Some covered calls have no price. Add rates in your profile before comparing costs.")
    else:
        lines.append(f"Those requests cost about {_monthly_usd(listed)} per 30 days at the API rates used here.")
    if basis == "list estimate":
        lines.append("Your bill is unknown. Use --metered for per-token billing or --monthly AMOUNT for a plan.")
    if local is None:
        if not workflow.get("machine"):
            lines.append("Add --local-monthly AMOUNT for electricity and upkeep to check whether switching pays.")
    elif delta is None:
        lines.append(f"The alternative costs about {_monthly_usd(local)} a month. Savings are unknown.")
    else:
        impact = ("about the same" if abs(delta) < .005 else
                  f"about {_monthly_usd(abs(delta))} {'less' if delta < 0 else 'more'}")
        lines.append(f"At {_monthly_usd(local)} a month for the alternative, you would pay {impact} per month"
                     + (" if you cancel" if basis == "cancel plan" else "") + ".")
    return lines


def plain_summary(report):
    """The answer in plain words, built only from figures the report already holds. Short sentences, no jargon."""
    d = report.get("own_or_frontier")
    w = (report.get("workflow_types") or {}).get("workflows") or []
    pricing = report.get("pricing") or {}
    if not d or not d["workflows"]:
        return []
    out = ["WHAT ONISM SAYS", ""]
    verdicts = [x["verdict"].split(" (")[0] for x in d["workflows"]]
    main = d["workflows"][0]
    pl = main.get("plain") or ((main.get("parts") or [{}])[0].get("plain")) or {}
    # Agent jobs that hand work to subagents are judged in parts: the planner can take a helper while its subagents' work
    # is owned. The headline then follows the planner's mix and names the owned part after it.
    parts = main.get("parts") or []
    mixed = next((x for x in parts if x["verdict"].startswith("hybrid") and x.get("offload")), None)
    owned_parts = [x for x in parts if x["verdict"].startswith(("own", "split"))] if mixed else []
    off = main.get("offload") or (mixed or {}).get("offload") or {}
    if mixed:
        pl = mixed.get("plain") or pl
    owns = main["verdict"].startswith(("own", "split")) and not mixed
    mix = off if not owns and off.get("too_small") is None and (off.get("drives_verdict") or (
        (off.get("owned_choice") or {}).get("model") and off.get("saved_share"))) else None
    bill = main.get("billing") or {}
    if not owns and off.get("too_small") is not None and all(v == "frontier" for v in verdicts):
        out.append(f"Keep your agent jobs as they are. Handing their long tool outputs to a helper would save at most "
                   f"{max(off['too_small'], 0):.0%} of what they cost, too little to be worth changing how you work.")
    elif mix:
        hosted = next((h for h in mix.get("helpers", []) if h["kind"].startswith("hosted") and h["net_share"][0] > 0), None)
        pick = mix.get("owned_choice") or {}
        only_owned = bool(pick.get("model") and not pick.get("worth_buying") and not pick.get("fits_here"))
        weak = bool(mix.get("measured") and _weak_helper(mix["measured"]))
        new_helper = bool(hosted and hosted["kind"] != "hosted, already used")
        if hosted and new_helper and not weak:
            out.append("Keep the AI you pay for as the boss of your agent jobs, and give its long, simple steps to a cheaper helper: "
                       f"{_short(hosted['model'])}, which public tests vouch for." + (" A model you run yourself only pays on a machine you "
                       "already have." if only_owned else ""))
        elif hosted and weak:
            out.append("Keep the AI you pay for as the boss of your agent jobs. A cheaper helper could take its long, simple steps, "
                       f"but measured on your own outputs, {_short(mix['measured']['helper'])} drops too many key facts: not yet.")
        elif hosted:
            out.append("Keep the AI you pay for as the boss of your agent jobs, and give its long, simple steps to a cheaper helper: "
                       f"start with {_short(hosted['model'])}, which you already have."
                       + (" A model you run yourself only pays on a machine you already have." if only_owned
                          else " Then test a model you run yourself."))
        elif only_owned:
            out.append("Keep the AI you pay for as the boss of your agent jobs. A helper you run yourself could take its long, "
                       f"simple steps, but only on a machine you already have ({pick['tier']} or more).")
        elif pick.get("passes") and pick.get("model") and mix.get("verdict", "").startswith("hybrid"):
            out.append("Keep the AI you pay for as the boss of your agent jobs, and give its long, simple steps to a helper you "
                       f"run yourself: {_short(pick['model'])}, which public tests vouch for.")
        else:
            out.append("Keep the AI you pay for as the boss of your agent jobs. A helper you run yourself"
                       + (f", {_short(pick['model'])}," if pick.get("model") else "") + " could take its long, simple steps, "
                       "but public tests cannot vouch for it yet, so keep everything on the boss until they do.")
    elif all(v == "frontier" for v in verdicts) and bill:
        if bill["basis"] == "fixed plan":
            out.append("Keep your current plan. Moving this work locally would leave the fixed fee unchanged.")
        elif bill["basis"] == "unknown period":
            out.append("Keep your current setup until you can compare monthly costs.")
        elif bill["covered_api"] is None:
            out.append("Keep your current setup until the missing prices are known.")
        else:
            out.append("Keep your current setup. The proposed change would not reduce costs at these rates.")
    elif all(v == "frontier" for v in verdicts) and pl.get("passes") and pl.get("measured"):
        out.append("Keep using the AI you pay for now. A model you run yourself passed a test on your own requests, but running "
                   "it costs more than this work costs you now.")
    elif all(v == "frontier" for v in verdicts) and pl.get("passes"):
        out.append("Keep using the AI you pay for now. An open model scores about as well on public tests, but running it "
                   + (f"would need {pl['tier']}, " if pl.get("tier") else "")
                   + ("and Onism has no price for what you use now, so it cannot tell whether that would pay."
                      if not pricing.get("priced_requests") else "and this work does not pay for that."))
    elif all(v == "frontier" for v in verdicts):
        if d.get("billing_basis") == "fixed plan" and report.get("current", {}).get("fixed") == 0:
            out.append("Keep your free plan. Paying for a replacement would add costs.")
        else:
            out.append("Keep using the AI you pay for now. The available evidence favors your current model.")
    elif all(v == "own" for v in verdicts):
        out.append("You could run " + _own_models(main) + " yourself for this work" + _own_where(main) + ".")
    elif all(v in ("own", "split") for v in verdicts):
        tasks = sorted({t for x in d["workflows"] for t in (x.get("tasks") or {})})
        out.append(f"Run your own model for {main.get('covered_share', 0):.0%} of this work"
                   + (f" (your {', '.join(tasks)} requests)" if tasks else "") + ". Keep your current model for the rest.")
    else:
        owned = [x["workflow"] for x in d["workflows"] if x["verdict"].split(" (")[0] in ("own", "split")]
        trial = [x["workflow"] for x in d["workflows"] if x["verdict"] == "measure first"]
        if owned:
            first = next(x for x in d["workflows"] if x["verdict"].split(" (")[0] in ("own", "split"))
            out.append("Run " + _own_models(first) + " yourself for " + ", ".join(PLAIN_NAMES.get(o, o) for o in owned)
                       + _own_where(first) + ". Keep your current model for the rest.")
        if trial:
            out.append("Keep what you use for " + ", ".join(PLAIN_NAMES.get(t, t) for t in trial) + " for now. A model you run "
                       "yourself could take it, but public tests cannot settle that yet.")
    for x in owned_parts:
        what = "The work it hands to helper agents" if x["workflow"] == "subagents" else "Its planning"
        out.append(f"{what} could also run on {_own_models(x)}, a model you run yourself{_own_where(x)} "
                   f"(it covers {x.get('covered_share', 0):.0%} of those requests).")
    sure = advisor_confidence.line(main.get("confidence"))
    if sure:
        out += ["", sure]
    out += [y for x in advisor_sensitivity.lines(report.get("sensitivity"), main["workflow"]) for y in ("", x)]
    out += verify_lines(report)
    if mix:
        out += ["", "Your plan, from your logs:"] + [f"  {i}. {x}" for i, x in enumerate(_mix_plan(report, main, pl, mix), 1)]
    out += ["", "Why:" if not mix else "What Onism looked at:"]
    reasons = []
    if bill and pl.get("task") and len(w) == 1:
        reasons.append(f"The most common task by request count is {pl['task']}.")
    elif main.get("share_of_cost") is not None:
        reasons.append(f"{'Most' if main['share_of_cost'] >= .5 else 'The biggest part'} of your use ({main['share_of_cost']:.0%} of the cost) "
                       f"is {PLAIN_NAMES.get(main['workflow'], main['workflow'])}"
                       + (f", mostly {pl['task']}" if pl.get("task") and pl["task"] not in ("agent", "general") else "") + ".")
    if pl.get("loop_p90", 0) >= 10:
        reasons.append(f"In this work the AI often does {pl['loop_p90']} or more steps in a row. If one step goes wrong, the "
                       "whole job has to be redone, so the model must be very reliable.")
    if pl.get("model") and pl.get("gap") is not None:
        size = f" It would need {pl['tier']}." if pl.get("tier") else ""
        if pl["passes"]:
            reasons.append(f"The best model you could run yourself, {_short(pl['model'])}, scores about as well as what you use "
                           f"now on public tests ({round(pl['gap'] * 100) or 0:+d} points).{size}")
        else:
            reasons.append(("For the whole job, the" if mix else "The") + f" best model you could run yourself, {_short(pl['model'])}, scores {-pl['gap'] * 100:.0f} points lower "
                           f"than what you use now on public tests for this kind of work. For this work it may be at most "
                           f"{pl['bar'] * 100:.0f} points lower.{size}")
    elif pl.get("no_reference"):
        reasons.append("There are no fair public test scores to compare with what you use now, so public tests cannot judge "
                       "it yet.")
    unpriced = [u["model"] for u in (pricing.get("unpriced") or []) if isinstance(u, dict) and u.get("model")]
    if unpriced and not pricing.get("priced_requests"):
        reasons.append(f"Onism has no price for {', '.join(_short(m) for m in unpriced[:2])}, so it cannot say what this work costs "
                       "or whether a machine would pay. Add its prices with --prices or in the profile.")
    if main["verdict"].startswith(("own", "split")) and pl.get("measured"):
        reasons.append("Your supplied quality check passed for " + pl["task"] + ". Review errors before switching.")
    elif main["verdict"].startswith(("own", "split")) and not bill:
        reasons.append(f"It would cover {main.get('covered_share', 0):.0%} of this work.")
    machine = main.get("machine") or {}
    if machine.get("cheapest") or machine.get("rent"):
        best = machine.get("cheapest")
        head = (f"The cheapest machine that holds it costs about {advisor_machines.usd(best['monthly'])} a month, "
                + ("renting" if best["kind"] == "rent" else "buying") + ", at public prices"
                + (f"; the work it covers costs you about ${machine['covered_cost']:,.0f} per 30 days now"
                   if machine.get("covered_cost") is not None else "")
                + ":" if best else "Machines that hold it, at public prices:")
        reasons.append(head + ("" if best else "".join("\n        " + x for x in advisor_machines.words(machine, speed=bool(main.get("speed"))))))
    if main["verdict"].startswith(("own", "split")) and main.get("speed"):
        reasons.extend(advisor_speed.short_words(main["speed"]))   # the full estimate is under --details
    hybrid = off
    if not mix and hybrid.get("verdict") in ("hybrid", "hybrid (rent a machine)", "hybrid (buy a machine)", "measure first") and hybrid.get("saved_share"):
        low, high = hybrid["saved_share"]
        model = (f" ({_short(hybrid['model'])} fits the computer Onism ran on)" if hybrid.get("model") and hybrid.get("fits_here", True)
                 else "")
        out.insert(3, "")
        out.insert(4, ("How the mix works: " if mix else "A mix could also help: ") + "the AI you pay for stays the boss that plans. A smaller model you run "
                      f"yourself{model} does the simple steps, like running commands and reading files, and passes back a short summary. "
                      f"Your logs say this could cut about {low:.0%} to {high:.0%} of the cost of this work. "
                      + ("Public tests cannot vouch for the helper yet." if hybrid["verdict"] == "measure first"
                         else "Check it on your own work before relying on it."))
    if mix:
        out = out[:-2]   # the plan already gives the reasons, step by step
    else:
        out += [f"  {i}. {r}" for i, r in enumerate(reasons, 1)]
    total = report.get("stats", {}).get("requests", 0)
    priced = pricing.get("priced_requests", 0)
    if priced < total:
        out[3:3] = ["", f"Prices cover {priced:,} of {total:,} requests. Total API cost is unknown. "
                         "Add missing rates in your profile before making a spending decision."]
    if mix and d.get("billing_basis") == "fixed plan":
        out[3:3] = ["", "These percentages estimate capacity. Your fixed fee stays the same and a paid helper may add charges."]
    for workflow in d["workflows"]:
        for part in workflow.get("parts") or [workflow]:
            lines = _route_cost(part)
            if lines:
                out.extend(["", " ".join(lines)])
    if not bill and d.get("billing_basis") == "list estimate":
        out.extend(["", "Onism only knows list prices. Add --monthly AMOUNT or --metered to check your bill."])
    tips = []
    long_share = max(((x.get("long_context_share_of_cost") or 0) for x in w), default=0)
    if long_share >= .25 and pl.get("carried") and pl.get("needed"):
        tips.append(f"Start a new session when you switch to a new task. Your sessions carry about {_round(pl['carried'])} tokens "
                    f"of conversation each time; a fresh session per task would need about {_round(pl['needed'])}. Carrying old "
                    "conversation costs more and uses up more of your plan.")
    resumed = max(((x.get("resume_share_of_cost") or 0) for x in w), default=0)
    if resumed >= .05:
        tips.append("When you come back to a session after a break, it re-reads everything from the start. Closing finished "
                    "sessions avoids that.")
    if tips:
        out += ["", "What you can do:"] + [f"  - {t}" for t in tips]
    out += settle_lines(report)
    out += training_lines(d)
    plan = report.get("plan_comparison")
    if isinstance(plan, dict) and plan.get("flat_monthly") and plan.get("api_equivalent_per_30_days"):
        flat, equiv = plan["flat_monthly"], plan["api_equivalent_per_30_days"]
        out += ["", f"Your plan costs ${flat:,.0f} a month. Paying per use instead would cost about ${equiv:,.0f} for each 30 days "
                    "of the use Onism saw. " + ("Your plan is the better deal." if plan.get("relation") == "above" else
                                                "Paying per use would be cheaper." if plan.get("relation") == "below" else
                                                "The two are about the same.")]
    load = report.get("plan_load")
    if load and load.get("plans") and plan_fit_lines(report):
        out += ["", " ".join(plan_fit_lines(report))]
    elif load and load.get("windows"):
        five = next((x for x in load["windows"] if x["window"] == "5-hour"), None)
        week = next((x for x in load["windows"] if x["window"] == "7-day"), None)
        text = ("Your plan's limits: your busiest 5-hour stretch used about "
                f"${five['busiest']:,.0f} of list-price use, a usual one about ${five['usual']:,.0f}"
                + (f"; your busiest week about ${week['busiest']:,.0f}." if week and week["windows_used"] > 1 else "."))
        ch = load.get("change")
        if ch and ch["saved_share"][1] > 0 and ch["stretch"][1] >= 1.05:
            by = _short(load["change_by"]) + " as helper" if load.get("change_by") and "/" in str(load["change_by"]) else "the hand-offs"
            lo, hi = (f"{x:.2g}" for x in ch["stretch"])
            text += (f" With {by}, the same plan would carry about {lo if lo == hi else lo + ' to ' + hi} times as much "
                     "work before a limit.")
        out += ["", text]
    if report.get("plan_comparison_hidden") and not (isinstance(plan, dict) and plan.get("flat_monthly")):
        out += ["", "Your logs cover under 28 days, so Onism does not compare their cost with your plan's price yet: a short stretch is not a "
                    "month of use."]
    stale = stale_data(report)
    if stale:
        out += ["", stale]
    used = [(v.get("candidate") or {}, u) for v in report.get("validation") or () for u in v.get("used") or ()]
    if used:
        checked = "; ".join(f"{_short(c.get('model', 'unknown'))} passed {u['successes']}/{u['total']} of your {u['task']} requests"
                            for c, u in used)
        out += ["", f"Measured on your own requests: {checked}. The rest is a best guess from public tests and your logs. "
                    "All reasons: --details."]
    elif measured_tasks(report):
        out += ["", f"Measured on your own {' and '.join(measured_tasks(report))} requests. The rest is a best guess from public "
                    "tests and your logs. All reasons: --details."]
    else:
        out += ["", "A best guess from public tests and your logs, not a measured result. All reasons: --details."]
    lines = []
    for item in out:
        for x in item.split("\n"):
            lead = x[:len(x) - len(x.lstrip())]
            if is_command(x):
                lines.append(x)
                continue
            lines.extend(textwrap.wrap(x.strip(), width=78, initial_indent=lead, subsequent_indent=lead + ("   " if lead else "")) or [""])
    return lines


def decision_lines(report):
    """The own-or-frontier decision first: one verdict per workflow, with its reasons (HEURISTIC)."""
    d = report.get("own_or_frontier")
    if not d:
        return []
    out = ["", "OWN OR FRONTIER  /  " + d["summary"]]
    for w in d["workflows"]:
        out.append(f"  {w['workflow']} ({_pct_or_dash(w['share_of_cost'])} of cost): {w['verdict'].upper()}")
        for part in w.get("parts") or [w]:
            if w.get("parts"):
                out.append(f"    {part['workflow']}: {part['verdict'].upper()}")
            indent = "      " if w.get("parts") else "    "
            out.extend(indent + r for r in part["reasons"])
            for t in part.get("training") or ():
                out.append(indent + f"Training {t['title'][:1].lower() + t['title'][1:]}: {VERDICT_WORDS.get(t['verdict'], t['verdict'].upper())}. "
                           + " ".join(t["why"][:2]))
    out.append("  Frontier = " + d["frontier_reference"] + ". " + d["basis"])
    out += ["  " + x for x in sensitivity_lines(report)]
    lines = []
    for x in out:
        lead = x[:len(x) - len(x.lstrip())]
        lines.extend(textwrap.wrap(x.strip(), width=78, initial_indent=lead, subsequent_indent=lead + "  ") or [""])
    return lines


def workflow_lines(report):
    """Console lines for the workflow types: share of cost, model mix and the advice for each (HEURISTIC)."""
    w = report.get("workflow_types")
    if not w:
        return []
    out = ["", "WORKFLOWS  /  by session shape, list prices, HEURISTIC"]
    for f in w["workflows"]:
        mix = ", ".join(f"{m['model'].split('/')[-1]} {_pct_or_dash(m['share_of_cost'])}" for m in f["model_mix"][:3])
        out.append(f"  {f['workflow']}: {f['sessions']} sessions, {_pct_or_dash(f['share_of_cost'])} of cost ({mix}).")
        out.extend("    " + a for a in f["advice"])
    lines = []
    for x in out:
        lead = x[:len(x) - len(x.lstrip())]
        lines.extend(textwrap.wrap(x.strip(), width=78, initial_indent=lead, subsequent_indent=lead + "  ") or [""])
    return lines


def _workflow_sections(r):
    w = r.get("workflow_types")
    if not w:
        return
    yield "Workflows", [w["basis"]], ("Workflow", "Sessions", "Requests", "Cost", "Share of cost", "Model mix by cost",
                                      "Median context", "Over 200K, share of its cost", "Resumed after a pause", "Quality risk of a change"), [
        (f["workflow"], f"{f['sessions']:,}", f"{f['requests']:,}", _money(f["cost"]), _pct_or_dash(f["share_of_cost"]),
         ", ".join(f"{m['model']} {_pct_or_dash(m['share_of_cost'])}" for m in f["model_mix"]), f"{f['median_context']:,}",
         _pct_or_dash(f["long_context_share_of_cost"]), f"{f['resumed_after_pause']:,} ({_pct_or_dash(f['resume_share_of_cost'])} of its cost)",
         f["quality_risk"]) for f in w["workflows"]]
    yield "Workflow recommendations", ["Quality against price for each workflow. HEURISTIC: nothing here is measured or routed."], (
        "Workflow", "Recommendation"), [(f["workflow"], a) for f in w["workflows"] for a in f["advice"]]


def _agent_cost_sections(r):
    a = r.get("agent_costs")
    if not a:
        return
    notes = [a["basis"], *a["cannot_say"]]
    yield "Where the cost of agent work goes: models", notes, ("Model", "Requests", "Share of requests", "Output tokens", "Cost", "Share of cost"), [
        (m["model"], f"{m['requests']:,}", _pct_or_dash(m["share_of_requests"]), f"{m['output_tokens']:,}", _money(m["cost"]),
         _pct_or_dash(m["share_of_cost"])) for m in a["models"]]
    yield "Where the cost of agent work goes: kinds of turn", [
        "From the tool name of each tool call only, never its arguments."], ("Kind of turn", "Requests", "Cost", "Share of cost", "Requests by model"), [
        (k["kind"], f"{k['requests']:,}", _money(k["cost"]), _pct_or_dash(k["share_of_cost"]),
         ", ".join(f"{m} {n:,}" for m, n in k["by_model"].items())) for k in a["kinds"]]
    yield "Where the cost of agent work goes: context size", [
        f"Cache writes cost {_money(a['cache']['writes_cost'])} ({_pct_or_dash(a['cache']['writes_share_of_cost'])} of the total); "
        f"cache reads saved {_money(a['cache']['saved_by_reads'])} against full input prices."], ("Context", "Requests", "Cost", "Share of cost"), [
        (c["band"], f"{c['requests']:,}", _money(c["cost"]), _pct_or_dash(c["share_of_cost"])) for c in a["context"]]
    light = a.get("light_turns_on_strongest_model")
    if light:
        yield "Light turns on the strongest model", [
            f"Rule: {light['rule']}. The alternative is the cheaper model you already use most. Quality on these turns is untested."], (
            "Field", "Value"), [
            ("Model now", light["model"]), ("Alternative", light["alternative"]), ("Requests", f"{light['requests']:,}"),
            ("Share of requests", _pct_or_dash(light["share_of_requests"])), ("Cost now", _money(light["cost_now"])),
            ("Cost on the alternative", _money(light["cost_on_alternative"])), ("Difference", _money(light["difference"])),
            ("Share of total cost", _pct_or_dash(light["share_of_total_cost"])),
            ("Kinds", ", ".join(f"{k} {n:,}" for k, n in light["kinds"].items()) or "—")]
    fit = a.get("local_fit")
    if fit:
        yield "What a local model could take at most", [
            "By context size alone: a request with more context than the local model holds cannot run on it. Quality is untested."], (
            "Field", "Value"), [("Local context", f"{fit['context']:,} tokens"), ("Requests that fit", f"{fit['requests']:,}"),
                                ("Share of requests", _pct_or_dash(fit["share_of_requests"])), ("Share of cost", _pct_or_dash(fit["share_of_cost"]))]


def _generic(title, obj, notes=()):
    if obj in (None, {}, []):
        return
    yield title, list(notes), ("Field", "Value"), list(_flat(obj))


def _wrap(items, width=78):
    lines = []
    for x in items:
        lead = x[:len(x) - len(x.lstrip())]
        lines.extend(textwrap.wrap(_plain(x), width=width, initial_indent=lead, subsequent_indent=lead + "  ",
                                   break_on_hyphens=False) or [""])
    return lines


def plan_load_lines(report):
    load = report.get("plan_load")
    if not load or not load.get("windows"):
        return []
    out = ["", "YOUR PLAN'S LIMITS  /  list-price use per window, HEURISTIC"]
    for x in load["windows"]:
        out.append(f"  {x['window']}: busiest {_money(x['busiest'])}, usual {_money(x['usual'])} ({x['windows_used']:,} windows with use)")
    ch = load.get("change")
    if ch and ch["saved_share"][1] > 0 and not load.get("plans"):
        lo, hi = (f"{x:.2g}" for x in ch["stretch"])
        out.append(f"  With {_short(load.get('change_by'))}, the same plan carries {lo if lo == hi else lo + ' to ' + hi} "
                   "times as much work before a limit.")
    return _wrap(out)


def summary(report):
    """--details: the one answer with every reason, then the figures it rests on. Plain text, no control sequences."""
    stats = report["stats"]
    lines = ["ONISM  /  YOUR AI USAGE", _plain(_scope(report))]
    lines += decision_lines(report) or ["", "ANSWER", *_wrap(["  " + report["answer"]])]
    for workflow in (report.get("own_or_frontier") or {}).get("workflows", []):
        for part in workflow.get("parts") or [workflow]:
            lines += _wrap(_route_cost(part))
    meta = report.get("metadata")
    if meta and not stats["requests"]:
        lines += ["", "RECORDED USAGE AND SPENDING  /  metadata only"]
        lines += _wrap(["  " + n for n in _meta_notes(meta)])
        for label, requests, tokens, usd in _meta_rows(meta):
            lines.append(_plain(f"  {label}: {requests}{'' if requests.startswith('no ') or requests == '—' else ' requests'}, {tokens}, {usd}"))
    lines += agent_cost_lines(report)
    lines += workflow_lines(report)
    ag = report.get("agent_profile")
    if ag:
        loops, cyc = ag["tool_loops"], ag["edit_run_cycles"]
        lines += _wrap(["", "AGENT TRAFFIC  /  structure only",
                        f"  {ag['agentic_share']:.0%} of requests are agent turns ({ag['tool_call_share']:.0%} are tool calls), "
                        f"{ag['subagent_share']:.0%} from subagents.",
                        f"  Tool loops: median {loops['median_length']}, longest {loops['longest']}. Edit then run: {cyc['edit_then_run']}.",
                        f"  Median turn: {ag['tokens_per_turn']['input_median']:,.0f} tokens in, {ag['tokens_per_turn']['output_median']:,.0f} out."])
    money = [*plan_lines(report), *([pricing_note(report)] if pricing_note(report) else [])]
    current = report.get("current") or {}
    if current.get("equivalent") is not None or money:
        lines += _wrap(["", "WHAT IT COSTS / " + (f"USD FOR THE {short_span(report).upper()} OBSERVED, NOT SCALED TO A MONTH"
                                                if short_span(report) else "USD PER MONTH"),
                        f"  At list prices: {_money(current.get('equivalent'))}. Your stated plans: {_money(current.get('fixed'))}.",
                        *("  " + m for m in money)])
    lines += plan_load_lines(report)
    fit_lines = plan_fit_lines(report)
    if fit_lines:
        fit = report["plan_load"]["plans"]
        lines += _wrap(["", "YOUR PROVIDER'S PLANS  /  public measurements of real accounts, HEURISTIC",
                        *("  " + x for x in fit_lines),
                        "  Your busiest 5 hours is the heaviest rolling 5 hours in your logs, so at most what any one plan window held.",
                        *(f"  {r['plan']} (${r['monthly']:,.0f}): a week {_dollars(r['weekly'])}"
                          + (f", 5 hours {_dollars(r['five_hour'])}" if r.get("five_hour") and r["five_hour_limit"]
                             else ", no 5-hour limit" if not r["five_hour_limit"] else "")
                          + f" ({', '.join(r['sources'])})" for r in fit["plans"]),
                        *(f"  Meter ({m['source']}): {m['finding']}." for m in fit.get("meter") or ()),
                        *(f"  Source {k}: {v['name']}, {v['url']}, read {v['read']}." for k, v in (fit.get("sources") or {}).items())])
    if report.get("validation"):
        lines += ["", "QUALITY CHECK  /  counts from your own requests"]
        for v in report["validation"]:
            cand = v.get("candidate") or {}
            lines += _wrap([f"  File {v.get('file', '?')}: {cand.get('model', 'unknown')} ({cand.get('route', 'unknown')}) "
                            f"{u['successes']}/{u['total']} for {u['task']}, used." for u in v.get("used") or ()])
            lines += _wrap(["  " + x for x in speed_lines(v)])
        lines += _wrap(["  " + n for n in validation_notes(report)])
    prov = report.get("provenance")
    if prov and prov["authorized_http_sources"]:
        lines += ["", "AUTHORIZED API CALLS  /  origin only, no path, query or key"]
        lines += _wrap([f"  {c['origin']}: {c['requests']} requests, {c['records_returned']} records, {c['calls_analyzed']} analyzed"
                        for c in prov["authorized_http_sources"]])
    hw = report.get("hardware") or {}
    if hw.get("ram_gib") is not None or report.get("hardware_notes"):
        lines += _wrap(["", "THIS COMPUTER  /  what the owned options were screened against",
                        f"  {_fmt(hw.get('ram_gib'))} GiB RAM, {_fmt(hw.get('vram_gib'))} GiB on the largest GPU"
                        + (f", {hw['gpu_count']} GPUs" if (hw.get("gpu_count") or 0) > 1 else "") + ".",
                        *("  " + n for n in report.get("hardware_notes") or ())])
    stale = stale_data(report)
    lines += _wrap(["", "LIMITS OF THIS ANSWER", *("  - " + x for x in [*report.get("limitations", []), *([stale] if stale else [])])])
    return "\n".join(lines) + "\n"


def _sections(r):
    """Each Markdown section: a heading, notes, optional column headings and rows."""
    stats = r["stats"]
    n = stats["requests"]
    d = r.get("own_or_frontier")
    if d:
        yield "Own or frontier", [d["summary"], "Frontier = " + d["frontier_reference"] + ". " + d["basis"]], (
            "Workflow", "Share of cost", "Verdict", "Why"), [
            (w["workflow"] + (" · " + part["workflow"] if w.get("parts") else ""), _pct_or_dash(w["share_of_cost"]),
             part["verdict"], " ".join(part["reasons"])) for w in d["workflows"] for part in (w.get("parts") or [w])]
        train = [(w["workflow"], t["title"], t["verdict"], " ".join(t["why"]))
                 for w in d["workflows"] for part in (w.get("parts") or [w]) for t in part.get("training") or ()]
        if train:
            yield "Training an open model", ["Per direction: would training an open model help this work, and why."], (
                "Workflow", "Direction", "Verdict", "Why"), train
        if sensitivity_lines(r):
            yield "Rules of thumb this answer rests on", [
                "Each hand-set bar (onism/advisor_bars.py) moved one step down and up, one at a time.",
                *sensitivity_lines(r)], (), []
    meta = r.get("metadata")
    if meta:
        yield "Spending and usage records", [*_meta_notes(meta), *plan_lines(r)], ("Evidence kind", "Requests", "Tokens", "Observed USD"), _meta_rows(meta)
        if meta["models"]:
            yield "Recorded models", [], ("Model", "Requests", "Observed USD"), [
                (m["model"], f"{m['requests']:,}" if m["requests"] else "—", _usd(m["observed_usd"]) if m["observed_usd"] is not None else "—")
                for m in meta["models"][:15]]
    yield from _workflow_sections(r)
    yield from _agent_cost_sections(r)
    current = r.get("current") or {}
    if n:
        yield "What it costs", [
            (f"The history spans {short_span(r)}, under 28 days, and is not scaled up: amounts are USD for the {short_span(r)} "
             "observed, not for a month." if short_span(r) else f"Amounts in USD per month, scaled from {r['days']:g} days."),
            *([pricing_note(r)] if pricing_note(r) else []), *plan_lines(r)], ("Cost", "USD"), [
            ("At list prices", _money(current.get("equivalent"))), ("Your stated plans", _money(current.get("fixed")))]
    load = r.get("plan_load")
    if load and load.get("windows"):
        yield "Your plan's limits", [load.get("basis") or "List-price use in each window of your plan's limits."], (
            "Window", "Busiest", "Usual", "Windows with use"), [
            (x["window"], _money(x["busiest"]), _money(x["usual"]), f"{x['windows_used']:,}") for x in load["windows"]]
    fit = (r.get("plan_load") or {}).get("plans")
    if fit:
        yield "Your provider's plans", [*plan_fit_lines(r), fit["basis"] + ".",
                                        *(f"Meter ({m['source']}): {m['finding']}." for m in fit.get("meter") or ()),
                                        *(f"{k}: {v['name']} ({v['url']}), {v['method']}, read {v['read']}." for k, v in (fit.get("sources") or {}).items())], (
            "Plan", "Monthly", "A week", "5 hours", "Your busiest week", "Your busiest 5 hours", "Sources"), [
            (x["plan"], _money(x["monthly"]), _dollars(x["weekly"]),
             (_dollars(x["five_hour"]) if x.get("five_hour") and x["five_hour_limit"] else "no limit"),
             _pct_span(x["busiest_week_share"], None), _pct_span(x["busiest_five_hour_share"], None) if x.get("busiest_five_hour_share") else "—",
             ", ".join(x["sources"])) for x in fit["plans"]]
    yield from _generic("Agent traffic profile", r.get("agent_profile"),
                        ["Built from structure only: no prompt, answer or tool-argument text."])
    yield from _generic("Pricing coverage", r.get("pricing"),
                        ["List prices only. Models without one are listed, never treated as free."])
    if n:
        yield "Models used", ["Share of all requests."], ("Model", "Requests"), [
            (model, _distribution(count, n)) for model, count in sorted(r["models"].items(), key=lambda pair: -pair[1])]
        yield "Usage over time", ["Share of all requests. Missing dates may limit coverage."], (
            "Month", "Requests"), [(month, _distribution(count, n)) for month, count in sorted(r["timeline"].items())]
    if stats.get("cloud_sources"):
        yield "Authorized API calls", [
            "Each row is one source you authorized with --cloud or --all. Origin is scheme and host only."], (
            "Source", "Origin", "HTTP requests made", "Records returned", "Requests analyzed"), [
            (c["source"], c["origin"], c["requests"], c["records_returned"], c["calls_analyzed"]) for c in stats["cloud_sources"]]
    cov = stats.get("coverage")
    if cov:
        notes = ["Counts only. Paths and text are never stored in the report."]
        notes += [f"Excluded {e['count']}: {e['reason']}." for e in cov.get("excluded", [])]
        notes += [f"Check your data: {v} request(s) reuse an ID with different content." if k == "same_id_different_content" else
                  f"Check your data: {v} request(s) have token counts that contradict their text length. They are used as logged."
                  if k == "token_count_mismatch" else
                  f"Ambiguity: {k.replace('_', ' ')}." if v is True else f"Ambiguity: {v} {k.replace('_', ' ')}."
                  for k, v in cov.get("ambiguity", {}).items()]
        apps = sorted(set(cov.get("sources_found", {})) | set(cov.get("analyzed", {})) | set(cov.get("metadata_only", {})))
        weak = {a: v for a, v in cov.get("real_data_validation", {}).items() if v != "validated on real data"}
        if weak:
            notes.append("Reader checked against few or no real files: " + ", ".join(f"{a} ({v})" for a, v in sorted(weak.items()))
                         + ". Treat their counts as less certain and check the coverage numbers.")
        yield "History sources and coverage", notes, ("Source", "Files found", "Requests analyzed", "Metadata-only records", "Real-data check"), [
            (a, cov.get("sources_found", {}).get(a, 0), cov.get("analyzed", {}).get(a, 0), cov.get("metadata_only", {}).get(a, 0),
             cov.get("real_data_validation", {}).get(a, "—")) for a in apps]
    if n:
        yield "Evidence and coverage", [
            f"{stats['records']:,} records read · {stats['excluded']:,} excluded · {stats['duplicates']:,} duplicates."], (
            "Evidence", "Share of all requests"), [
            *[(label, _distribution(stats[key], n)) for key, label in
              (("dated_requests", "Recorded dates"), ("priced_requests", "Complete list prices")) if key in stats],
            ("Estimated token counts", _distribution(stats["estimated"], n))]
    for v in r.get("validation") or ():
        cand = v.get("candidate") or {}
        yield "Quality check on your own requests", [
            f"Candidate {cand.get('model', 'unknown')} ({cand.get('route', 'unknown')}). Counts are MEASURED only for these request types.",
            *v.get("notes", []), *validation_notes({"validation": [v]}), *speed_lines(v)], ("Workflow", "Task", "Check", "Sent", "Errors"), [
            (w["id"], w["task"], w.get("method", "—"), str(w.get("sent", 0)), str(w.get("errors", 0))) for w in v.get("workflows", [])]
    stale = stale_data(r)
    yield "Limits of this answer", [*r.get("limitations", []), *([stale] if stale else [])], (), []
    yield "This computer", r.get("hardware_notes") or [], ("Memory", "GiB"), [
        (label, _fmt(r["hardware"].get(key))) for key, label in (("ram_gib", "Total RAM"), ("available_gib", "Available RAM"),
                                                                ("vram_gib", "Largest GPU memory"), ("disk_gib", "Free storage"))]


def _table_row(items):
    return "| " + " | ".join(_md(v[0] if isinstance(v, tuple) else v) for v in items) + " |"


def markdown(report):
    plain = plain_summary(report)
    lines = ["# Onism · Your AI usage", "", _md(_scope(report)), "", "**" + _md(report["answer"]) + "**", ""]
    if plain:
        lines += ["```", *(x.replace("`", "'") for x in plain), "```"]
    for title, notes, headings, rows in _sections(report):
        if not notes and not headings:
            continue
        lines.extend(["", "## " + _md(title), ""])
        lines.extend("- " + _md(note) for note in notes)
        if rows:
            lines.extend(["", _table_row(headings), _table_row(["---"] * len(headings))])
            lines.extend(map(_table_row, rows))
        elif headings:
            lines.extend(["", "No data available."])
    return "\n".join(lines) + "\n"
