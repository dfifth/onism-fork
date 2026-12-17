"""Cost model (stage 4). Every function takes explicit units and returns US dollars; none has a default.

Prices are per million tokens. Nothing here knows any provider's price: the caller supplies a dated price table.
"""

import math

from .errors import ConfigError


def _positive(name, value, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ConfigError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value!r}")
    return float(value)


def api_monthly_cost(monthly_calls, input_tokens_mean, output_tokens_mean, in_per_mtok, out_per_mtok):
    """Dollars per month to send `monthly_calls` calls through a hosted model."""
    calls = _positive("monthly_calls", monthly_calls, allow_zero=True)
    t_in = _positive("input_tokens_mean", input_tokens_mean, allow_zero=True)
    t_out = _positive("output_tokens_mean", output_tokens_mean, allow_zero=True)
    p_in = _positive("in_per_mtok", in_per_mtok, allow_zero=True)
    p_out = _positive("out_per_mtok", out_per_mtok, allow_zero=True)
    return calls * (t_in * p_in + t_out * p_out) / 1e6


def api_monthly_cost_cached(monthly_calls, input_tokens_mean, cached_tokens_mean, output_tokens_mean, in_per_mtok, cached_in_per_mtok, out_per_mtok):
    """Like `api_monthly_cost`, with the cached part of the input (`cached_tokens_mean` of `input_tokens_mean`) at its own price."""
    calls = _positive("monthly_calls", monthly_calls, allow_zero=True)
    t_in = _positive("input_tokens_mean", input_tokens_mean, allow_zero=True)
    t_cached = _positive("cached_tokens_mean", cached_tokens_mean, allow_zero=True)
    if t_cached > t_in + 1e-9:
        raise ConfigError(f"cached_tokens_mean ({t_cached}) is more than input_tokens_mean ({t_in})")
    t_out = _positive("output_tokens_mean", output_tokens_mean, allow_zero=True)
    p_in = _positive("in_per_mtok", in_per_mtok, allow_zero=True)
    p_cached = _positive("cached_in_per_mtok", cached_in_per_mtok, allow_zero=True)
    p_out = _positive("out_per_mtok", out_per_mtok, allow_zero=True)
    return calls * ((t_in - t_cached) * p_in + t_cached * p_cached + t_out * p_out) / 1e6


def api_monthly_cost_with_cache_writes(monthly_calls, input_tokens_mean, cached_tokens_mean, cache_write_tokens_mean, output_tokens_mean,
                                       in_per_mtok, cached_in_per_mtok, cache_write_per_mtok, out_per_mtok):
    """Like `api_monthly_cost_cached`, with the part of the input that is written to a cache (`cache_write_tokens_mean` of
    `input_tokens_mean`, apart from the cached part) at its own price. Fresh input is what is neither cached nor written."""
    t_in = _positive("input_tokens_mean", input_tokens_mean, allow_zero=True)
    t_cached = _positive("cached_tokens_mean", cached_tokens_mean, allow_zero=True)
    t_write = _positive("cache_write_tokens_mean", cache_write_tokens_mean, allow_zero=True)
    if t_cached + t_write > t_in + 1e-9:
        raise ConfigError(f"cached_tokens_mean ({t_cached}) and cache_write_tokens_mean ({t_write}) are more than input_tokens_mean ({t_in})")
    p_write = _positive("cache_write_per_mtok", cache_write_per_mtok, allow_zero=True)
    calls = _positive("monthly_calls", monthly_calls, allow_zero=True)
    rest = api_monthly_cost_cached(calls, t_in - t_write, t_cached, output_tokens_mean, in_per_mtok, cached_in_per_mtok, out_per_mtok)
    return rest + calls * t_write * p_write / 1e6


def selfhost_monthly_cost(
    monthly_tokens,
    gpu_hourly_usd,
    gpu_tokens_per_second,
    utilization,
    serving_mode,
    gpus_min,
    hours_per_month,
    ops_hours_per_month,
    ops_hourly_usd,
):
    """Dollars per month to serve the workflow on GPUs you rent or own, plus the engineering time to run it.

    `on_demand`: pay only for the GPU-hours the tokens need at the stated throughput and utilisation.
    `always_on`: pay for at least `gpus_min` GPUs for every hour of the month, or the on-demand figure if larger.
    """
    tokens = _positive("monthly_tokens", monthly_tokens, allow_zero=True)
    price = _positive("gpu_hourly_usd", gpu_hourly_usd)
    speed = _positive("gpu_tokens_per_second", gpu_tokens_per_second)
    util = _positive("utilization", utilization)
    if util > 1.0:
        raise ConfigError(f"utilization must be in (0, 1], got {utilization!r}")
    hours = _positive("hours_per_month", hours_per_month)
    ops = _positive("ops_hours_per_month", ops_hours_per_month, allow_zero=True) * _positive(
        "ops_hourly_usd", ops_hourly_usd, allow_zero=True
    )
    on_demand = tokens / (speed * util * 3600.0) * price
    if serving_mode == "on_demand":
        gpu = on_demand
    elif serving_mode == "always_on":
        if not isinstance(gpus_min, int) or isinstance(gpus_min, bool) or gpus_min < 1:
            raise ConfigError(f"gpus_min must be an integer >= 1, got {gpus_min!r}")
        gpu = max(on_demand, gpus_min * hours * price)
    else:
        raise ConfigError(f"serving_mode must be 'on_demand' or 'always_on', got {serving_mode!r}")
    return gpu + ops


def finetune_oneoff_cost(train_gpu_hours, gpu_hourly_usd, engineering_hours, engineering_hourly_usd):
    """One-off dollars for a fine-tune: GPU time plus the time of the people who run and check it."""
    return _positive("train_gpu_hours", train_gpu_hours, allow_zero=True) * _positive("gpu_hourly_usd", gpu_hourly_usd) + (
        _positive("engineering_hours", engineering_hours, allow_zero=True)
        * _positive("engineering_hourly_usd", engineering_hourly_usd, allow_zero=True)
    )


def payback_months(oneoff_usd, monthly_saving_usd):
    """Months until a one-off cost is repaid by a monthly saving. None when there is no saving."""
    oneoff = _positive("oneoff_usd", oneoff_usd, allow_zero=True)
    if monthly_saving_usd <= 0 or math.isnan(monthly_saving_usd):
        return None
    return oneoff / monthly_saving_usd


def fmt_usd(value):
    """Dollars for people: cents below $100, whole dollars above."""
    return f"${value:,.2f}" if abs(value) < 100 else f"${value:,.0f}"


def fmt_share(share):
    """A share (1.0 is all of it, and a ratio above 1 is allowed) as a whole percent. Above zero but below one percent reads "under 1%", never "0%"."""
    if isinstance(share, bool) or not share >= 0:
        raise ValueError(f"a share must be 0 or more, got {share!r}")
    percent = 100 * share
    return "under 1%" if 0 < percent < 1 else f"{percent:.0f}%"


def fmt_about(share):
    """`fmt_share` for a share that is itself an estimate: "about 19%", or "under 1%"."""
    shown = fmt_share(share)
    return shown if shown.startswith("under") else f"about {shown}"
