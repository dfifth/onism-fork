"""Pricing coverage and the flat-plan comparison. Every number comes from the history, the profile or the catalog.
Unknown inputs stay unknown (None) and are flagged. Nothing here estimates a price.
"""
from collections import Counter

MIN_HISTORY_DAYS = 28


def _excluded_cost(excluded, catalog):
    """List price of the usage of requests left out as credential-like (counts only, same scale as the analyzed requests)."""
    rows, total, unpriced = [], 0.0, []
    for m in excluded:
        spec = catalog.get(m["model"])
        need_write = m.get("write", 0) and (spec or {}).get("write") is None
        need_read = m.get("cached", 0) and (spec or {}).get("cached") is None
        if not spec or spec.get("input") is None or "tier_start" in spec or need_write or need_read:
            unpriced.append(m["model"])
            continue
        long = min(m.get("write_1h", 0), m.get("write", 0)) if spec.get("write_1h") is not None else 0
        usd = (m.get("input", 0) * spec["input"] + m.get("cached", 0) * (spec.get("cached") or 0)
               + (m.get("write", 0) - long) * (spec.get("write") or 0) + long * (spec.get("write_1h") or 0)
               + m.get("output", 0) * spec["output"]) / 1e6
        total += usd
        rows.append(dict(model=m["model"], requests=m["requests"], api_equivalent_usd=round(usd, 9)))
    if not rows and not unpriced:
        return None
    return dict(requests=sum(m["requests"] for m in excluded), api_equivalent_usd=round(total, 9), models=rows, unpriced_models=sorted(set(unpriced)),
                note="Requests left out because their text looks like a credential. Only their token counts are used, to price them; "
                     "no text is kept. Added to the analyzed requests' figure it gives the whole logged volume.")


def span_label(seconds):
    """'about 15 hours' under two days, else 'N days'. A span is measured from first to last timestamp."""
    if seconds is None:
        return None
    hours = seconds / 3600
    if hours < 1:
        return "under 1 hour"
    if hours < 48:
        return f"about {max(1, round(hours))} hour{'s' if round(hours) != 1 else ''}"
    return f"about {round(seconds / 86400)} days"


def plan_comparison(p, current, pricing, active_days):
    """A flat plan the user states, set next to what the observed usage would cost at list prices. Information only: it never
    changes the strategy or any saving. None when no flat plan is stated, when every call is metered, when nothing is priced,
    or when the history is under 28 days (amounts are not scaled to a month then)."""
    fixed, equivalent = current.get("fixed"), current.get("equivalent")
    if p.get("metered") or not fixed or equivalent is None:
        return None
    stated = pricing.get("days_stated")
    observed = pricing.get("observed_days")
    days = stated if stated is not None else observed
    if days is None or (stated is None and days < 28):
        return None
    ratio = equivalent / fixed
    relation = "above" if ratio > 1.1 else "below" if ratio < 0.9 else "about equal"
    at_least = bool(pricing.get("unpriced_requests"))
    where = {"above": "above your plan", "below": "below your plan", "about equal": "about equal to your plan (within 10%)"}[relation]
    basis = f"the {days:g} days you stated" if stated is not None else f"the usage observed over {days} days"
    sentence = (f"At list prices, {basis} would cost {'at least ' if at_least else ''}${equivalent:,.2f} per 30 days through the API; "
                f"you state a flat ${fixed:,.2f} per month, so the API-equivalent is {where}.")
    caveat = ("HEURISTIC, not verified: a plan buys more than tokens (usage limits, features, no per-token bill), and the "
              "API-equivalent is a list price, not a bill.")
    sparse = stated is None and days >= 28 and active_days is not None and active_days < 0.5 * days
    if sparse:
        caveat += (f" Only {active_days} of the {days} days have a request, so this does not measure the account's usage"
                   " and is not a monthly rate.")
    return dict(label="HEURISTIC", flat_monthly=fixed, api_equivalent_per_30_days=equivalent, observed_days=days, active_days=active_days,
                relation=relation, at_least=at_least, sentence=sentence, caveat=caveat)


def totals_plan_comparison(p, current, totals):
    """A stated flat plan against the average per 30 days of lifetime usage totals (cost as recorded by the source). An average over
    one window, not a monthly series. None for per-token billing, a window under 28 days, or no recorded cost."""
    fixed = current.get("fixed")
    if p.get("metered") or not fixed or not totals or totals.get("per_30_days") is None:
        return None
    average, days = totals["per_30_days"], totals["window_days"]
    ratio = average / fixed
    relation = "above" if ratio > 1.1 else "below" if ratio < 0.9 else "about equal"
    where = {"above": "above your plan", "below": "below your plan", "about equal": "about equal to your plan (within 10%)"}[relation]
    sentence = (f"As recorded by the source, usage over the {days:.0f}-day window averages ${average:,.2f} per 30 days; you state a "
                f"flat ${fixed:,.2f} per month, so the recorded cost is {where}. This is an average over the window, not a monthly series.")
    caveat = ("HEURISTIC, not verified: it is not known whether the recorded cost is a bill or a list-price figure, a plan buys more "
              "than tokens (usage limits, features, no per-token bill), and the totals are lifetime sums per session with no "
              "per-day breakdown.")
    if totals.get("largest_share") and totals["largest_share"] >= 0.5 and totals.get("without_largest_per_30_days") is not None:
        caveat += (f" One session is {totals['largest_share']:.0%} of the cost; without it the average is "
                   f"${totals['without_largest_per_30_days']:,.2f} per 30 days.")
    return dict(label="HEURISTIC", flat_monthly=fixed, average_per_30_days=average, observed_days=days, relation=relation,
                source="usage totals, as recorded by the source", sentence=sentence, caveat=caveat)


def plan_comparison_hidden(p, current, pricing):
    """True when a flat plan is stated but the history is under 28 days, so the comparison is withheld (and the reports say so)."""
    return bool(not p.get("metered") and current.get("fixed") and current.get("equivalent") is not None
                and pricing.get("days_stated") is None and (pricing.get("observed_days") or 99) < 28)


def pricing_status(calls, catalog, span_days=None, excluded=(), span_seconds=None, days_stated=None):
    """Which requests have a list price and which models do not. Nothing unpriced is ever treated as free."""
    from . import portfolio
    priced, missing = 0, {}
    long_writes = Counter()
    for c in calls:
        spec = catalog.get(c.model)
        if portfolio.price(c, spec, True) is not None:
            priced += 1
            if getattr(c, "cache_write_1h_tokens", 0) and spec and spec.get("write_1h") is None:
                long_writes["requests"] += 1
                long_writes["tokens"] += c.cache_write_1h_tokens
            continue
        if spec is None:
            reason = "model not in catalog: unpriced"
        elif spec.get("input") is None:
            reason = "catalog entry has no list price: unpriced"
        else:
            reason = "list price incomplete for this call (cache tier or long-context tier): unpriced"
        m = missing.setdefault((c.model, reason), dict(model=c.model, reason=reason, requests=0, input_tokens=0,
                                                       cached_tokens=0, cache_write_tokens=0, output_tokens=0))
        m["requests"] += 1
        m["input_tokens"] += c.input_tokens
        m["cached_tokens"] += c.cached_tokens or 0
        m["cache_write_tokens"] += c.cache_write_tokens or 0
        m["output_tokens"] += c.output_tokens
    left_out = _excluded_cost(excluded, catalog)
    return dict(
        label="API-EQUIVALENT at list prices, never actual spend", priced_requests=priced, observed_days=span_days, observed_span=span_label(span_seconds),
        **({"excluded_credential_like": left_out} if left_out else {}),
        unpriced_requests=len(calls) - priced,
        unpriced=sorted(missing.values(), key=lambda m: -m["requests"]),
        **({"one_hour_writes_at_five_minute_rate": dict(long_writes)} if long_writes else {}),
        days_stated=days_stated,
        basis=" ".join(t for t in (
            (f"Amounts are list prices for the logged volume scaled to a month from the {days_stated:g} days you stated (the logged requests span "
             f"{span_label(span_seconds) or str(span_days) + ' day(s)'}).") if days_stated is not None else
            (f"Amounts are list prices for the logged requests as observed over {span_label(span_seconds) or str(span_days) + ' day(s)'}, under 28 days. They are not scaled up "
             "to a month, so a full month at this pace would cost more.")
            if span_days is not None and span_days < MIN_HISTORY_DAYS else "",
            (f"{long_writes['tokens']:,} tokens written to the cache with the one-hour lifetime in {long_writes['requests']:,} requests are "
             "priced at the 5-minute write rate because no one-hour rate is set for the model (write_1h): an underestimate if the "
             "provider charges more for them.") if long_writes else "") if t),
        override="Set the price yourself with rates in the profile (input, cached, write and output USD per million tokens), "
                 "or run onism refresh-catalog to fetch a newer public list.")
