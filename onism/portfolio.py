"""List prices for logged requests, the profile's money fields and what the user pays now. USD per 30 days."""
import math

from . import costs, advisor_policy as policy
from .errors import ConfigError


LONG_CONTEXT = 200_000


def unverified_tier(call, model):
    """A catalog price without tier information cannot be trusted for a very long prompt."""
    return bool(model and model.get("from_catalog") and "tier_start" not in model and not model.get("long_context_flat")
                and call.input_tokens > LONG_CONTEXT)


def price(call, model, same=False):
    """Use observed cache reads only on the original service. No cache portability."""
    if not model or model["input"] is None:
        return None
    if unverified_tier(call, model):
        return None
    if call.input_tokens >= model.get("tier_start", math.inf):
        higher = model.get("over_tier")
        if not higher:
            return None  # above the tier the listed price does not apply, for the current model and for a candidate alike
        # the provider's own higher prices for prompts this long; priced exactly as below, with those rates
        return price(call, dict({k: v for k, v in dict(model, **higher).items() if k not in ("tier_start", "over_tier")},
                                long_context_flat=True), same)
    if same and call.cache_write_tokens:
        long = getattr(call, "cache_write_1h_tokens", 0)
        if long and model.get("write_1h") is not None and model.get("write") is not None and \
                not (call.cached_tokens and model.get("cached") is None):
            # Writes with the one-hour lifetime have their own price; the rest of the input is priced as before.
            return costs.api_monthly_cost_with_cache_writes(
                1, call.input_tokens - long, call.cached_tokens, call.cache_write_tokens - long, call.output_tokens,
                model["input"], model.get("cached") or 0, model["write"], model["output"]) + long * model["write_1h"] / 1e6
        if model.get("write") is None or (call.cached_tokens and model.get("cached") is None):
            return None
        return costs.api_monthly_cost_with_cache_writes(
            1, call.input_tokens, call.cached_tokens, call.cache_write_tokens, call.output_tokens,
            model["input"], model.get("cached") or 0, model["write"], model["output"])
    if same and call.cached_tokens and model.get("cached") is None:
        return None
    return costs.api_monthly_cost_cached(
        1, call.input_tokens, call.cached_tokens if same else 0, call.output_tokens,
        model["input"], model.get("cached") or 0, model["output"])


NUMBERS = {"days", "local_monthly", "purchase", "resale", "horizon", "ram_gib", "available_gib", "vram_gib", "disk_gib"}
PROFILE = policy.FIELDS | NUMBERS | {"monthly", "annual", "metered", "overrides", "rates"}


def validate(p):
    """Only the options the analysis uses. An option from an older Onism is refused, so nothing is silently ignored."""
    unknown = set(p) - PROFILE
    if unknown:
        raise ConfigError("Unknown advisor option " + ", ".join(sorted(unknown)) + ". See docs/guides/ADVISOR.md.")
    policy.validate(p)
    for k in ("monthly", "annual"):
        if k in p and not isinstance(p[k], list):
            raise ConfigError(f"{k} must be a list of subscription amounts")
    if "metered" in p and type(p["metered"]) is not bool:
        raise ConfigError("metered must be true or false")
    for key in NUMBERS | {"monthly", "annual"}:
        if key in p:
            for n in p[key] if isinstance(p[key], list) and key in ("monthly", "annual") else [p[key]]:
                if type(n) not in (int, float) or not 0 <= n <= 1e12:
                    raise ConfigError(f"{key} needs finite nonnegative numbers")
    if not isinstance(p.get("rates", {}), dict):
        raise ConfigError("rates must map model identifiers to prices")
    for model, rates in p.get("rates", {}).items():
        if (not model or not isinstance(rates, dict) or not {"input", "output"} <= rates.keys()
                or rates.keys() - {"input", "cached", "output", "write", "write_1h"}
                or any(type(n) not in (int, float) or not 0 <= n <= 1e6 for n in rates.values())):
            raise ConfigError("Supply nonnegative USD per million for input, output and optional cached, write and write_1h")
    if p.get("days", 30) < 1 or p.get("horizon", 12) < 1:
        raise ConfigError("Use at least one observation day and one month for the horizon")
    if not isinstance(p.get("overrides", {}), dict):
        raise ConfigError("overrides must map request numbers to task labels")


def current_cost(calls, models, p, days):
    """What you pay now: `fixed` is the flat plans you state, `equivalent` the same requests at list prices (None when any request
    has no price), `total` what you pay (the plan, or the list price when every call is metered). USD per 30 days."""
    plan = fixed_monthly(p)
    declared = plan is not None or p.get("metered")
    fixed = plan or 0.
    prices = [price(c, models.get(c.model), True) for c in calls]
    equivalent = math.fsum(x for x in prices if x is not None) * 30 / days if calls and None not in prices else None
    total = (fixed + (equivalent if p.get("metered") else 0)) if declared and (equivalent is not None or not p.get("metered")) else None
    return dict(fixed=fixed if declared else None, equivalent=equivalent, total=total)


def fixed_monthly(p):
    """Distinguish a declared free subscription from an unknown bill."""
    if not ({"monthly", "annual"} & p.keys()):
        return None
    return math.fsum(p.get("monthly", [])) + math.fsum(p.get("annual", [])) / 12


class RoutingCosts:
    """Compare the original requests a route replaces, using their original token and cache prices.

    A share of subscription usage can estimate capacity. Moving those requests does not
    lower a fixed bill. Only full coverage can support a separate cancellation scenario.
    """

    def __init__(self, calls, catalog, profile, days):
        self.metered = bool(profile.get("metered"))
        self.plan = None if self.metered else fixed_monthly(profile)
        self.count = len(calls)
        stamps = [c.timestamp for c in calls if c.timestamp is not None]
        self.short = ("days" not in profile and catalog is not None and
                      (len(stamps) != self.count or not stamps or max(stamps) - min(stamps) < 27 * 86400))
        self.days = days
        self.prices = ([price(c, catalog.get(c.model), same=True) for c in calls]
                       if catalog is not None else None)

    def equivalent(self, ids, aggregate=None):
        """Keep fractional cents until presentation. Never extrapolate a subset from its size."""
        if self.prices is None:
            # Aggregate-only callers can supply a total for an entire group, never its subsets.
            return aggregate
        amounts = [self.prices[i] for i in ids]
        if None in amounts:
            return None
        return math.fsum(amounts) * 30 / self.days

    def compare(self, ids, local, aggregate=None):
        listed = self.equivalent(ids, aggregate)
        if self.short and (self.metered or (self.plan and len(ids) == self.count)):
            basis, listed, avoidable = "unknown period", None, None
        elif self.plan is not None:
            cancel = len(ids) == self.count and self.plan > 0
            basis = "cancel plan" if cancel else "fixed plan"
            avoidable = self.plan if cancel else 0.
        elif self.metered:
            basis, avoidable = "metered", listed
        else:
            basis, avoidable = "list estimate", None
        change = local - avoidable if local is not None and avoidable is not None else None
        return dict(basis=basis, requests=len(ids), covered_api=listed, avoidable=avoidable,
                    local_monthly=local, monthly_change=change)
