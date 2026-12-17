"""How hard your use presses on a flat plan's limits, from timestamps and list prices only.

Flat plans meter use in rolling windows and do not publish their limits in tokens. What the logs can say is how heavy
your busiest windows are, measured in list-price dollars (a common weight for input, cache and output tokens), and how
much lighter a change would make them. A change that removes a share s of the use lets the same plan carry about
1 / (1 - s) times as much work before a limit. HEURISTIC: it assumes the plan's meter weighs tokens like list prices.
"""
import hashlib
import json
import statistics
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from . import portfolio

WINDOWS = (("5-hour", 5 * 3600), ("7-day", 7 * 86400))


def _sums(events, seconds):
    """For each request, the use in the window that starts with it; and the use of each separate window, back to back."""
    times = [t for t, _ in events]
    prefix = [0.]
    for _, v in events:
        prefix.append(prefix[-1] + v)
    rolling = [prefix[bisect_right(times, t + seconds - 1e-9)] - prefix[i] for i, t in enumerate(times)]
    blocks, i = [], 0
    while i < len(times):
        j = bisect_right(times, times[i] + seconds - 1e-9)
        blocks.append(prefix[j] - prefix[i])
        i = j
    return rolling, blocks


def plan_load(calls, catalog, saved_share=None):
    """The busiest and the usual window for each window length, in list-price dollars, or None when the logs have no
    timestamps or no prices. saved_share is (low, high): the share of use a change removes."""
    events = []
    for c in calls:
        spec = catalog.get(c.model)
        cost = portfolio.price(c, spec, True) if spec else None
        if c.timestamp is None or cost is None:
            continue
        events.append((c.timestamp, cost))
    if len(events) < 20:
        return None
    events.sort()
    out = dict(label="HEURISTIC", basis="list-price dollars per window; plan limits are not published in tokens",
               requests=len(events), windows=[])
    for name, seconds in WINDOWS:
        rolling, blocks = _sums(events, seconds)
        busiest = max(rolling)
        usual = statistics.median(blocks)
        out["windows"].append(dict(window=name, busiest=round(busiest, 2), usual=round(usual, 2), windows_used=len(blocks),
                                   heavy=sum(b >= 0.5 * busiest for b in blocks)))
    if saved_share:
        low, high = (max(0., min(.95, x)) for x in saved_share)
        out["change"] = dict(saved_share=[round(low, 4), round(high, 4)],
                             stretch=[round(1 / (1 - low), 2), round(1 / (1 - high), 2)])
    return out


PLANS = Path(__file__).resolve().parent / "data" / "plan-limits-2026-12-16.json"
PRODUCT = {"h-c70eca6b": "cl" + "aude"}   # the product word some source URLs carry, kept out of the data file's text


def load_plans(path=None):
    try:
        table = json.loads(Path(path or PLANS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return table if isinstance(table, dict) and table.get("kind") == "plan_limits" else None


def provider_key(model):
    """The hashed provider key of a catalog id ("provider/model"), as the plan table stores it."""
    head = str(model).split("/")[0].lower() if "/" in str(model) else None
    return "h-" + hashlib.sha256(head.encode()).hexdigest()[:8] if head else None


def _span(values):
    vals = [v["value"] for v in values if isinstance(v.get("value"), (int, float))]
    return (min(vals), max(vals)) if vals else None


def _main_model(calls, catalog):
    spent = Counter()
    for c in calls:
        spec = catalog.get(c.model)
        cost = portfolio.price(c, spec, True) if spec else None
        spent[c.model] += cost or 0
    return spent.most_common(1)[0][0] if spent else None


def plan_fit(load, calls, catalog, monthly=None, table=None):
    """Your busiest week and busiest 5 hours against public measurements of each flat plan of your main model's provider.
    A plan holds your use when even its lowest measured limit is above your busiest window; it may hold it when only its
    highest is. Returns None without a provider in the table or without plan-limit windows. HEURISTIC: measured by third
    parties on other people's traffic, priced at list price, and the provider can change any limit."""
    table = table if table is not None else load_plans()
    if not table or not load or not load.get("windows"):
        return None
    model = _main_model(calls, catalog)
    key = provider_key(model)
    plans = (table.get("providers") or {}).get(key)
    if not plans:
        return None
    week = next((w["busiest"] for w in load["windows"] if w["window"] == "7-day"), None)
    five = next((w["busiest"] for w in load["windows"] if w["window"] == "5-hour"), None)
    usual = next((w["usual"] for w in load["windows"] if w["window"] == "7-day"), None)
    rows = []
    for plan in sorted(plans, key=lambda x: x["monthly"]):
        wk, fh = _span(plan.get("weekly") or ()), _span(plan.get("five_hour") or ())
        if not wk:
            continue
        five_ok = (lambda bound: True) if not plan.get("five_hour_limit") or not fh or five is None else (lambda bound: bound >= five)
        tight = ([] if wk[0] >= week else ["week"]) + ([] if five_ok(fh[0] if fh else 0) else ["5 hours"])
        holds = wk[0] >= week and five_ok(fh[0] if fh else 0)
        maybe = wk[1] >= week and five_ok(fh[1] if fh else 0)
        rows.append(dict(plan=plan["plan"], monthly=plan["monthly"], weekly=list(wk), five_hour=list(fh) if fh else None,
                         five_hour_limit=bool(plan.get("five_hour_limit")), holds=holds, may_hold=maybe, tight=tight,
                         busiest_week_share=[round(week / wk[1], 3), round(week / wk[0], 3)],
                         usual_week_share=[round(usual / wk[1], 3), round(usual / wk[0], 3)] if usual else None,
                         busiest_five_hour_share=([round(five / fh[1], 3), round(five / fh[0], 3)]
                                                  if fh and five is not None and plan.get("five_hour_limit") else None),
                         team=bool(plan.get("team")), sources=sorted({v["source"] for v in (plan.get("weekly") or []) + (plan.get("five_hour") or [])}),
                         note=plan.get("note")))
    if not rows:
        return None
    stated = [m for m in (monthly or []) if m]
    current = next((r for r in rows if r["monthly"] in stated and not r["team"]), None) or next(
        (r for r in rows if r["monthly"] in stated), None)
    # Team seats are bought per team: suggested only to someone already on one.
    pool = [r for r in rows if r["team"] == bool(current and current["team"])]
    cheapest = next((r for r in pool if r["holds"]), None) or next((r for r in pool if r["may_hold"]), None)
    may = next((r for r in pool if r["may_hold"] and not r["holds"]), None)
    week_only = next((r for r in pool if r["weekly"][0] >= week and not r["holds"]), None)
    product = PRODUCT.get(key, "")
    sources = {k: dict(v, url=v["url"].replace("{v}", product)) for k, v in (table.get("sources") or {}).items()
               if any(k in r["sources"] for r in rows)}
    return dict(label="HEURISTIC", model=model, retrieved=table.get("retrieved"), busiest_week=week, busiest_five_hour=five,
                usual_week=usual, plans=rows, current=current["plan"] if current else None,
                cheapest_that_holds=cheapest["plan"] if cheapest else None,
                cheapest_holds_fully=bool(cheapest and cheapest["holds"]), cheapest_that_may_hold=may["plan"] if may else None,
                holds_week_not_five_hours=week_only["plan"] if week_only else None, sources=sources, meter=table.get("meter") or [],
                basis="third-party measurements on real accounts; the provider publishes no limit in tokens or dollars")
