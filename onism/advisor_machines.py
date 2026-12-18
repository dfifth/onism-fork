"""What a machine that holds an open model costs a month, from public prices (onism/data/machine-prices-*.json).

Renting: the cheapest server of 1, 2, 4 or 8 identical GPUs on one provider's public on-demand list that holds the model,
for the hours your logs show you working (you start it when you work and stop it after), and always on. Buying: the
cheapest GPU machine on the list that holds it, spread over 36 months, plus its power for those hours. Unified-memory
computers are named as a cheaper, slower way to hold the model but never decide, because agent work re-reads long
conversations and they read long prompts far more slowly than GPUs. Nothing here runs a model or asks the network.
"""
import json
from functools import lru_cache
from pathlib import Path

from . import datafiles

DATA = Path(__file__).with_name("data")
HEADROOM_GB = 1.0      # the same margin the hardware check leaves on a machine you have
ALWAYS_ON_HOURS = 730  # hours in an average month
NOT_CHECKED = "Speed is not checked: these prices assume one machine keeps up with your pace."


@lru_cache(maxsize=1)
def load():
    path = datafiles.latest("machine-prices", DATA)
    return json.loads(path.read_text()) if path else None


def work_hours(timestamps, days):
    """Hours with at least one request, per 30 days: how long a rented machine must be up for this work."""
    hours = {int(t // 3600) for t in timestamps if t is not None}
    if not hours or not days:
        return None
    return len(hours) * 30 / max(days, 1)


def rent(gb, hours, data=None):
    data = data or load()
    if not data:
        return None
    need = gb + HEADROOM_GB
    best = None
    for g in data["rent"]["gpus"]:
        n = next((c for c in data["rent"]["counts"] if c * g["gb"] >= need), None)
        if n is None:
            continue
        hourly = n * g["usd_per_hour"]
        if best is None or hourly < best["usd_per_hour"]:
            best = dict(kind="rent", gpus=n, gpu=g["name"], gb=n * g["gb"], usd_per_hour=round(hourly, 2))
    if not best:
        return None
    best["name"] = f"{best['gpus']} x {best['gpu']}" if best["gpus"] > 1 else f"one {best['gpu']}"
    best["monthly"] = round(best["usd_per_hour"] * hours, 2) if hours is not None else None
    best["always_on"] = round(best["usd_per_hour"] * ALWAYS_ON_HOURS, 2)
    best["hours"] = round(hours, 1) if hours is not None else None
    best["source"] = f"{data['rent']['provider']}, list of {data['rent']['as_of']}"
    return best


def _monthly(machine, hours, data):
    power = (machine["watts"] or 0) / 1000 * (hours or 0) * data["buy"]["usd_per_kwh"]
    return machine["usd"] / data["buy"]["months"] + power


def buy(gb, hours, data=None, kind="gpu_machines"):
    data = data or load()
    if not data:
        return None
    need = gb + HEADROOM_GB
    fits = [m for m in data["buy"][kind] if m["gb"] >= need]
    if not fits:
        return None
    m = min(fits, key=lambda m: _monthly(m, hours, data))
    return dict(kind="buy" if kind == "gpu_machines" else "unified", name=m["name"], gb=m["gb"], usd=m["usd"],
                months=data["buy"]["months"], watts=m["watts"], monthly=round(_monthly(m, hours, data), 2), source=m["source"])


def price(gb, hours):
    """Renting, buying and the slower unified-memory option for a model that needs `gb` of memory. The cheapest of
    renting and buying a GPU machine is `cheapest`; None when no public price holds the model."""
    data = load()
    if not data or not gb:
        return None
    r, b, u = rent(gb, hours, data), buy(gb, hours, data), buy(gb, hours, data, "unified")
    options = [x for x in (r, b) if x and x.get("monthly") is not None]
    cheapest = min(options, key=lambda x: x["monthly"]) if options else None
    return dict(rent=r, buy=b, unified=u, cheapest=cheapest, hours=round(hours, 1) if hours is not None else None)


def usd(x):
    return f"${x:,.2f}" if x < 10 else f"${x:,.0f}"


def words(m, speed=False):
    """One line per option, in plain words. The slower unified-memory computer is named only when it costs less than the
    GPU machine you could buy. `speed`: the cheapest machine's speed is estimated elsewhere, so no warning that it is not."""
    out = []
    r, b, u = m.get("rent"), m.get("buy"), m.get("unified")
    if r:
        where = f"{r['source'].split(',')[0]}, list of {r['source'].rsplit(' ', 1)[-1]}"
        if r.get("monthly") is not None:
            hours = f"{r['hours']:,.0f} hour{'' if round(r['hours']) == 1 else 's'}"
            out.append(f"Rent {r['name']} ({r['gb']:,} GB) at ${r['usd_per_hour']:,.2f} an hour: about {usd(r['monthly'])} a month "
                       f"for the {hours} a month you work, {usd(r['always_on'])} always on ({where}).")
        else:
            out.append(f"Rent {r['name']} ({r['gb']:,} GB) at ${r['usd_per_hour']:,.2f} an hour ({where}).")
    if b:
        out.append(f"Buy {b['name']} for about ${b['usd']:,.0f}: {usd(b['monthly'])} a month over {b['months']} months, with power.")
    else:
        out.append("No public price was found for a machine you could buy that holds it.")
    if u and (not b or u["monthly"] < b["monthly"]):
        out.append(f"Cheaper but slower: {u['name']}, about ${u['usd']:,.0f}, also holds it, but reads long prompts far more slowly "
                   "than a GPU, and agent work re-reads long conversations.")
    if not speed:
        out.append(NOT_CHECKED)
    return out
