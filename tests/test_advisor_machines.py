"""What a machine that holds an open model costs, from the bundled public prices."""
from onism import advisor_machines as M

DATA = {"rent": {"provider": "Cloud X, on-demand", "as_of": "2026-12-11", "counts": [1, 2, 4, 8],
                 "gpus": [dict(name="small", gb=24, usd_per_hour=0.5), dict(name="big", gb=80, usd_per_hour=2.0)]},
        "buy": {"months": 36, "usd_per_kwh": 0.2,
                "gpu_machines": [dict(name="a 24 GB PC", gb=24, usd=3600.0, watts=500, source="s"),
                                 dict(name="a 96 GB workstation", gb=96, usd=18000.0, watts=600, source="s")],
                "unified": [dict(name="a 128 GB box", gb=96, usd=3600.0, watts=100, source="s")]}}


def test_renting_takes_the_cheapest_server_of_1_2_4_or_8_gpus_that_holds_the_model_with_headroom():
    r = M.rent(30, 100, DATA)
    # 31 GB with headroom: two small GPUs ($1.00 an hour) beat one big one ($2.00).
    assert (r["gpus"], r["gpu"], r["usd_per_hour"], r["monthly"], r["always_on"]) == (2, "small", 1.0, 100.0, 730.0)
    assert M.rent(23.5, 10, DATA)["gpus"] == 2   # 24 GB exactly is too tight: the hardware check's 1 GB margin
    assert M.rent(700, 10, DATA) is None         # more than eight of the largest GPU


def test_buying_spreads_the_price_over_36_months_and_adds_power_for_the_hours_you_work():
    b = M.buy(20, 100, DATA)
    assert b["name"] == "a 24 GB PC" and b["monthly"] == 100 + 0.5 * 100 * 0.2   # $3,600 / 36 + 50 kWh at $0.20
    assert M.buy(200, 100, DATA) is None


def test_the_cheapest_of_renting_and_buying_decides_and_the_slower_box_only_shows_when_cheaper():
    import onism.advisor_machines as mod
    old = mod.load
    mod.load = lambda: DATA
    try:
        light = M.price(20, 10)       # a few hours a month: renting wins
        heavy = M.price(20, 700)      # nearly always on: buying wins
    finally:
        mod.load = old
    assert light["cheapest"]["kind"] == "rent" and heavy["cheapest"]["kind"] == "buy"
    text = " ".join(M.words(M.price(20, 10)))   # the bundled prices
    assert "Rent " in text and "a month for the 10 hours a month you work" in text and "Speed is not checked" in text


def test_work_hours_count_hours_with_a_request_per_30_days():
    stamps = [0, 60, 3600 * 5, 3600 * 5 + 10, None]
    assert M.work_hours(stamps, 60) == 1.0     # 2 distinct hours over 60 days
    assert M.work_hours([], 30) is None


def test_the_bundled_prices_name_their_sources():
    d = M.load()
    assert d["rent"]["url"].startswith("https://") and d["rent"]["as_of"]
    assert all(m["source"] for m in d["buy"]["gpu_machines"] + d["buy"]["unified"])
    assert 0.1 < d["buy"]["usd_per_kwh"] < 0.3

