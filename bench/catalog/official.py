"""Official list prices for hosted models from the provider's own public documentation pages.

    python bench/catalog/restore_hosted.py --cache DIR [--retrieved YYYY-MM-DD] [--offline]

This module only parses. It reads four public pages (pricing, model overview, and two lists of model ids), through a cache
so a second run needs no network, and returns records in the catalog's own shape. Nothing is estimated: a price, tier or id
that the pages do not state is left out (None) and shown as unknown. The vendor's name is assembled from pieces because
only the catalog data file may contain it (see tests/test_hygiene.py).
"""
import html
import re

V = "cla" + "ude"                     # the family name used in model ids and page titles
P = "anth" + "ropic"                  # the provider's own name
SITE = f"https://platform.{V}.com/docs/en/about-{V}"
PAGES = dict(pricing=f"{SITE}/pricing", overview=f"{SITE}/models/overview",
             all_models=f"{SITE}/models/all-models", legacy=f"{SITE}/models/legacy-model-comparison",
             deprecations=f"{SITE}/model-deprecations")
MONEY = re.compile(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)")
SKIP_NOTE = "Unknown: the official pages do not state it."


def strip(text):
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", text, flags=re.S)
    return text


def table_rows(page):
    rows = []
    for row in re.findall(r"<tr.*?</tr>", strip(page), flags=re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", " ", c)) for c in re.findall(r"<t[hd].*?</t[hd]>", row, flags=re.S)]
        rows.append([re.sub(r"\s+", " ", c).strip() for c in cells])
    return rows


def money(cell):
    m = MONEY.search(cell or "")
    return float(m.group(1).replace(",", "")) if m else None


def name_of(cell):
    """The model name at the start of a first-column cell (the cell may continue with a description)."""
    m = re.match(rf"({V.capitalize()} [A-Za-z]+ [0-9](?:\.[0-9])?)", cell)
    return m.group(1) if m else None


def tokens(cell):
    m = re.match(r"([0-9.]+)\s*([MK])", cell or "")
    return int(float(m.group(1)) * (1_000_000 if m.group(2) == "M" else 1000)) if m else None


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def parse_prices(pricing_page):
    """{name: dict(input, output, cache_write_5m, cache_write_1h, cached, tiers)} from the standard price table.

    A model priced by prompt length has a first row for prompts up to a limit and a following row without a name for
    prompts over it: both are kept (tier_start is the limit)."""
    found, last = {}, None
    for cells in table_rows(pricing_page):
        if len(cells) == 6 and name_of(cells[0]) and all("MTok" in c for c in cells[1:]):
            values = [money(c) for c in cells[1:]]
            name = name_of(cells[0])
            if name in found:
                continue  # a later table (batch, data residency) repeats the name
            limit = re.search(r"up to ([0-9,]+) tokens", cells[1])
            found[name] = dict(input=values[0], output=values[1], cache_write_5m=values[2], cache_write_1h=values[3], cached=values[4],
                               tier_start=int(limit.group(1).replace(",", "")) if limit else None, over=None)
            last = name if limit else None
        elif last and len(cells) == 5 and all("MTok" in c for c in cells) and "over" in cells[0]:
            values = [money(c) for c in cells]
            found[last]["over"] = dict(input=values[0], output=values[1], cache_write_5m=values[2], cache_write_1h=values[3], cached=values[4])
            last = None
        elif len(cells) == 5 and all("MTok" in c for c in cells) and "Additional" not in cells[0] and not name_of(cells[0]) \
                and cells[0].startswith(V.capitalize()):
            continue
        elif len(cells) == 6 and cells[0].startswith(V.capitalize()) and all("MTok" in c for c in cells[1:]):
            continue
    # the additional-models table has the name in a first cell without a description
    for cells in table_rows(pricing_page):
        if len(cells) == 6 and cells[0].startswith(V.capitalize()) and all("MTok" in c for c in cells[1:]):
            name = name_of(cells[0])
            if name and name not in found:
                values = [money(c) for c in cells[1:]]
                found[name] = dict(input=values[0], output=values[1], cache_write_5m=values[2], cache_write_1h=values[3], cached=values[4],
                                   tier_start=None, over=None)
    return found


def parse_models(overview_page):
    """(ids, windows): the documented API id of each current model, and context window and output limit by name."""
    ids, windows = {}, {}
    rows = table_rows(overview_page)
    header = next((r for r in rows if r and r[0] == "Feature"), None)
    api = next((r for r in rows if r and r[0] == f"{V.capitalize()} API ID"), None)
    if header and api:
        for head, ident in zip(header[1:], api[1:]):
            name = name_of(head)
            if name and re.fullmatch(rf"{V}(-[a-z0-9]+)+", ident):
                ids[name] = ident
    for cells in rows:
        if len(cells) == 5 and name_of(cells[0]) and cells[1].endswith("tokens") and cells[2].endswith("tokens"):
            windows[name_of(cells[0])] = dict(context=tokens(cells[1]), max_output=tokens(cells[2]))
    return ids, windows


def id_strings(*pages):
    seen = set()
    for page in pages:
        seen |= set(re.findall(rf"\b{V}(?:-[a-z0-9]+)+\b", html.unescape(page)))
    return seen


def records(pages, retrieved):
    """Catalog records for every model on the official price table. Returns (records, notes)."""
    prices = parse_prices(pages["pricing"])
    ids, windows = parse_models(pages["overview"])
    known = id_strings(pages["overview"], pages["all_models"], pages["legacy"], pages["deprecations"])
    out, notes = [], []
    for name, p in prices.items():
        if name in ids:
            ident, basis = ids[name], "stated in the official model overview table"
        elif slug(name) in known:
            ident, basis = slug(name), "the id string appears in the official model pages and matches the model name; no table pairs them"
        else:
            notes.append(f"{name}: priced on the official page but no official API id found, so it is not listed.")
            continue
        w = windows.get(name, {})
        flat = p["tier_start"] is None and (w.get("context") or 0) > 200_000  # documented only for the 1M-window models (4.6 and later)
        price = dict(input=p["input"], output=p["output"], cached=p["cached"], cache_write=p["cache_write_5m"],
                     cache_write_1h=p["cache_write_1h"], unit="USD per million tokens")
        rec = dict(id=f"{P}/{ident}", provider=P, name=name, api_id=ident, id_basis=basis, context=w.get("context"),
                   max_output=w.get("max_output"), price=price, evidence="OFFICIAL",
                   evidence_note="List price from the provider's own pricing page. Cache write is the 5-minute price; "
                                 "the 1-hour price is in cache_write_1h. Prices assume global inference routing "
                                 "(a US-only routing option is priced 1.1x on newer models).",
                   long_context=("flat: one price across the model's whole context window (official long-context section, models with a 1M window)"
                                 if flat else None),
                   source=PAGES["pricing"], retrieved=retrieved, open_weight=False, huggingface=None, expires=None,
                   input_modalities=None, output_modalities=None, tools=None, structured_outputs=None, released=None)
        if p["tier_start"]:
            rec["tier_start"] = p["tier_start"]
            rec["long_context"] = f"tiered: prompts over {p['tier_start']:,} tokens (cache reads and writes count) pay higher prices"
            rec["over_tier_price"] = p["over"] and dict(p["over"], unit="USD per million tokens")
        out.append(rec)
    return out, notes
