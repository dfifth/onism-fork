"""Findings of the independent review, each with a test that failed before its fix."""
import json
import re
import shutil

import pytest

from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources, advisor_validate, cli, sensitive
from onism.errors import ConfigError
from tests import fakeserver
from tests.test_advisor import GPU, records
from tests.test_advisor_pricing_agent import build as agent_build, session, two_message_session


def chat_build(tmp_path, rows=None, profile=None):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(rows or records(120)))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile or dict(metered=True, local_monthly=1, days=1), dict(GPU, manual=True), hw.MODELS)

RATES = {"model-omega": {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}}
KEY = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def visible(page):
    return " ".join(re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S).split())


def outputs(r):
    return {"json": json.dumps(r, default=str), "console": " ".join(advisor_report.summary(r).split()),
            "markdown": " ".join(advisor_report.markdown(r).split()), "html": visible(advisor_report.markdown(r))}


# ---- correctness ---------------------------------------------------------------------------------------------------------------

def test_a_larger_simulated_file_never_displaces_a_real_measurement():
    def doc(total, simulated):
        pairs = [dict(workflow="w1", request=i + 1, det=True, human=None, judge=None, error=False) for i in range(total)]
        return dict(kind="onism-validation", version=1, created="2026-12-15", seed=0, complete=True, stopped=None, cost_usd=None,
                    candidate=dict(served_as="m", model="qwen3:4b", route="local", endpoint="localhost:1", api="openai"),
                    backend=dict(kind="simulated" if simulated else "endpoint", location="loopback"), judge=None, notes=[], outcomes=[], pairs=pairs,
                    workflows=[dict(id="w1", task="summarization", basis="similar wording", requests_in_history=total, eligible=total, sampled=total,
                                    reference="logged outputs", method="exact", median_ms=1.0, p95_ms=1.0, spend_usd_list_price=None)])
    real, fake = doc(50, False), doc(100, True)
    out, report = advisor_validate.merge(dict(validation=[real, fake]), lambda m: m, hw.MODELS, {"summarization"})
    assert [(o["total"], o["provenance"]) for o in out] == [(50, "endpoint")]
    assert [sk["total"] for v in report for sk in v["skipped"]] == [100]
    out2, _ = advisor_validate.merge(dict(validation=[fake, real]), lambda m: m, hw.MODELS, {"summarization"})
    assert [(o["total"], o["provenance"]) for o in out2] == [(50, "endpoint")]


def test_left_out_requests_are_counted_once_when_the_same_session_is_read_twice(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    path, _ = two_message_session(tmp_path / "a")
    copy = tmp_path / "b"
    shutil.copytree(tmp_path / "a", copy)
    calls, stats = advisor_sources.read([tmp_path / "a" / "projects", copy / "projects"])
    assert stats["excluded_usage"][0]["requests"] == 1 and len(calls) == 1
    assert len(stats["left_out_turns"]) == 1


def test_a_candidate_priced_above_a_catalog_tier_start_uses_only_the_recorded_higher_tier():
    from onism import portfolio
    from onism.advisor_catalog import load
    spec = hw.extended(load())["anth" + "ropic/" + "cla" + "ude-haiku-5-5"]
    from onism.logs import Call
    call = Call(call_id="c", model="m", system="", prompt="p", messages=(), output="o", input_tokens=150_000, output_tokens=10, timestamp=1.0,
                workflow="w", accepted=None)
    bare = {k: v for k, v in spec.items() if k != "over_tier"}  # a tier start without recorded higher prices has no list price
    assert portfolio.price(call, bare, True) is None and portfolio.price(call, bare) is None


def moved_report(incumbent=None):
    """A report where a route moves on a measured candidate (48/50, bar 0.5); an incumbent measurement only if given."""
    import pathlib
    import tempfile
    r = chat_build(pathlib.Path(tempfile.mkdtemp()))
    task = next(w for w in r["workflows"] if w["route"] != "keep")
    outcome = dict(task=task["task"], model=task["model"], route=task["route"], successes=48, total=50)
    profile = dict(metered=True, local_monthly=1, days=1, minimum_success=.5, outcomes=[outcome])
    if incumbent:
        profile["incumbent_outcomes"] = [dict(incumbent, task=task["task"])]
    path = pathlib.Path(tempfile.mkdtemp()) / "h.json"
    path.write_text(json.dumps(records(120)))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile, dict(GPU, manual=True), hw.MODELS)


def chat_build_with_incumbent(item):
    r = chat_build(__import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    task = next(w for w in r["workflows"] if w["route"] != "keep")
    outcome = dict(task=task["task"], model=task["model"], route=task["route"], successes=48, total=50)
    item = dict(item, task=task["task"])
    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "h.json"
    path.write_text(json.dumps(records(120)))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, dict(metered=True, local_monthly=1, days=1, minimum_success=.5, outcomes=[outcome], incumbent_outcomes=[item]),
                         dict(GPU, manual=True), hw.MODELS)


# ---- privacy ---------------------------------------------------------------------------------------------------------------------

def test_a_credential_like_model_id_never_reaches_the_report(tmp_path):
    p = session(tmp_path, model=KEY)
    calls, stats = advisor_sources.read([p])
    r = advisor.build(calls, stats, dict(days=30, metered=True), dict(GPU, manual=True), hw.MODELS)
    assert KEY not in json.dumps(r, default=str)


def test_a_credential_like_tool_name_never_reaches_the_agent_profile():
    from onism import advisor_agent
    from onism.logs import Call
    call = Call(call_id="c", model="m", system="", prompt="p", messages=(), output=f"[tool call] {KEY} " + '{"x":1}', input_tokens=100,
                output_tokens=5, timestamp=1.0, workflow="agent-tool", accepted=None)
    from collections import Counter
    counts = Counter()
    advisor_sources._excluded_usage(counts, call, "s")
    left = counts["xt|turns"]
    assert all(KEY not in json.dumps(t) for t in left)


def test_the_default_validation_folder_is_ignored_by_git():
    text = (__import__("pathlib").Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    assert "onism-validate-*" in text


def test_only_known_candidate_fields_are_copied_from_a_validation_file_into_the_report():
    def doc():
        return dict(kind="onism-validation", version=1, created="2026-12-15", seed=0, complete=True, stopped=None, cost_usd=None,
                    candidate=dict(served_as="m", model="qwen3:4b", route="local", endpoint="localhost:1", api="openai", token="Bearer SECRETTOKEN"),
                    backend=dict(kind="endpoint", location="loopback"), judge=None, notes=[], outcomes=[], pairs=[],
                    workflows=[])
    out, report = advisor_validate.merge(dict(validation=[doc()]), lambda m: m, hw.MODELS, {"summarization"})
    assert "SECRETTOKEN" not in json.dumps(report)


def test_grammar_file_is_checked_before_the_preview(tmp_path):
    hist = tmp_path / "h.json"
    hist.write_text(json.dumps(records(60)))
    base = ["check-quality", str(hist), "--candidate", "qwen3:4b", "--api", "openai", "--base-url", "http://localhost:9/v1", "--dry-run"]
    assert cli.main(base + ["--grammar-file", str(tmp_path / "missing.gbnf")]) == 2
    big = tmp_path / "big.gbnf"
    big.write_text("root ::= \"a\"\n" * 20000)
    assert cli.main(base + ["--grammar-file", str(big)]) == 2
    assert cli.main(["check-quality", str(hist), "--candidate", "qwen3:4b", "--grammar-file", str(big), "--dry-run"]) == 2


# ---- honesty labels -----------------------------------------------------------------------------------------------------------------

def test_a_stated_days_window_is_not_labelled_not_scaled(tmp_path):
    path, _ = two_message_session(tmp_path, secret=False)
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(days=1, metered=True, rates=RATES, local_monthly=1), dict(GPU, manual=True), hw.MODELS)
    text = outputs(r)
    for name in ("console", "markdown", "html"):
        assert "NOT SCALED" not in text[name].upper() and "not scaled up" not in text[name], name
    assert "you stated" in r["pricing"]["basis"]


def test_markdown_names_unpriced_requests_next_to_the_costs():
    rows = records(60, model="gpt-4o") + records(40, model="mystery-model-x")
    for i, row in enumerate(rows):
        row["id"] = f"u{i}"
    import tempfile, pathlib
    path = pathlib.Path(tempfile.mkdtemp()) / "h.json"
    path.write_text(json.dumps(rows))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True, days=1), dict(GPU, manual=True), hw.MODELS)
    md = " ".join(advisor_report.markdown(r).split())
    assert "No list price for" in md.split("## Pricing coverage")[0]


def test_a_supplied_path_that_does_not_exist_is_an_error_not_an_empty_report(tmp_path, capsys):
    out = tmp_path / "o"
    code = cli.main(["analyze", str(tmp_path / "nope"), "--non-interactive", "--out", str(out)])
    assert code == cli.EXIT_USAGE and "does not exist" in capsys.readouterr().err and not out.exists()


def short_history_report(profile=None):
    import pathlib
    import tempfile
    rows = records(120)
    for i, row in enumerate(rows):
        row["timestamp"] = f"2026-12-01T{i // 60:02d}:{i % 60:02d}:00Z"
    path = pathlib.Path(tempfile.mkdtemp()) / "h.json"
    path.write_text(json.dumps(rows))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile or {}, dict(GPU, manual=True), hw.MODELS)


def test_a_written_json_report_for_a_short_history_has_the_note(tmp_path, capsys):
    rows = records(120)
    for i, row in enumerate(rows):
        row["timestamp"] = f"2026-12-01T{i // 60:02d}:{i % 60:02d}:00Z"
    path = tmp_path / "h.json"
    path.write_text(json.dumps(rows))
    assert cli.main(["analyze", str(path), "--non-interactive", "--out", str(tmp_path / "o")]) == 0
    written = json.loads((tmp_path / "o" / "report.json").read_text())
    assert written["hidden_for_short_history"]["observed_span"] == "about 2 hours"


def test_no_catalog_record_is_labelled_flat_long_context_below_a_200k_window():
    from pathlib import Path
    catalog = json.loads((Path(advisor.__file__).parent / "data" / "catalog-2026-12-14.json").read_text(encoding="utf-8"))
    flat = [r for r in catalog["hosted"] if str(r.get("long_context") or "").startswith("flat")]
    assert flat and all((r.get("context") or 0) > 200_000 for r in flat)


def test_a_left_out_request_with_estimated_token_counts_is_counted_and_not_priced(tmp_path, monkeypatch):
    # The left-out path, still used for what masking cannot locate (a scanner's report, a credential-like model id).
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    rows = [dict(id="1", prompt="Extract totals", output="Use the key " + KEY + " now", model="model-omega"),
            dict(id="2", prompt="Extract totals again", output="Done", model="model-omega")]
    path = tmp_path / "h.json"
    path.write_text(json.dumps(rows))
    calls, stats = advisor_sources.read([path])
    assert len(calls) == 1
    left = stats["excluded_usage"]
    assert left and left[0]["model"] == "(estimated token counts)" and left[0]["requests"] == 1
    assert "input" not in left[0] or not left[0].get("input")


def test_a_call_over_the_tier_start_is_priced_with_the_catalogs_higher_tier_prices():
    """Real agent traffic on a tiered model sends prompts of several hundred thousand tokens, mostly cache reads. The catalog
    records the provider's higher prices for that tier, so such a call is priced from them, not left unpriced."""
    from onism import portfolio
    from onism.logs import Call
    spec = dict(input=0.1, cached=0.01, write=0.125, write_1h=0.2, output=0.5, from_catalog=True, tier_start=100_000,
                over_tier=dict(input=0.5, cached=0.05, write=0.625, write_1h=1.0, output=2.5))
    call = Call(call_id="c", model="m", system="", prompt="p", messages=(), output="o", input_tokens=400_000, output_tokens=1_000, timestamp=1.0,
                workflow="w", accepted=None, cached_tokens=390_000, cache_write_tokens=5_000)
    expected = (5_000 * 0.5 + 390_000 * 0.05 + 5_000 * 0.625 + 1_000 * 2.5) / 1e6
    assert portfolio.price(call, spec, True) == pytest.approx(expected)
    assert portfolio.price(call, dict(spec, over_tier=None), True) is None  # no recorded higher tier: still unpriced
    from onism.advisor_catalog import load
    haiku = hw.extended(load())["anth" + "ropic/" + "cla" + "ude-haiku-5-5"]
    assert haiku["tier_start"] == 100_000 and haiku["over_tier"]["input"] == 0.5 and haiku["over_tier"]["write"] == 0.625


# ---- plan comparison (a stated flat plan against the API-equivalent of the observed usage) --------------------------------------

def plan_history(profile, days=40, per_day=3, every=1):
    """120 invented requests on `days` days, one batch every `every` days (so some days have none when every > 1)."""
    import pathlib
    import tempfile
    rows = records(days * per_day)
    for i, row in enumerate(rows):
        day = (i // per_day) * every
        row["timestamp"] = f"2026-10-{1 + day % 28:02d}T10:{i % 60:02d}:00Z" if day < 28 else f"2026-11-{day - 27:02d}T10:{i % 60:02d}:00Z"
    path = pathlib.Path(tempfile.mkdtemp()) / "h.json"
    path.write_text(json.dumps(rows))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile, dict(GPU, manual=True), hw.MODELS)


def equivalent_per_30_days():
    return plan_history(dict(monthly=[1.0]))["current"]["equivalent"]


def test_an_api_equivalent_above_the_flat_plan_is_reported_as_above():
    eq = equivalent_per_30_days()
    r = plan_history(dict(monthly=[eq / 4]))
    c = r["plan_comparison"]
    assert c["label"] == "HEURISTIC" and c["relation"] == "above"
    text = outputs(r)
    for name in ("console", "markdown", "html"):
        assert "your plan" in text[name] and "above your plan" in text[name] and "HEURISTIC" in text[name], name
    assert "30 days" in c["sentence"] and "flat" in c["sentence"] and "plan buys more than" in c["caveat"]
    assert "Subscriptions that might become unnecessary" not in c["sentence"]


def test_an_api_equivalent_below_the_flat_plan_is_reported_as_below():
    eq = equivalent_per_30_days()
    r = plan_history(dict(monthly=[eq * 4]))
    assert r["plan_comparison"]["relation"] == "below"
    assert "below your plan" in outputs(r)["console"]


def test_a_flat_plan_within_ten_percent_is_reported_as_about_equal():
    eq = equivalent_per_30_days()
    assert plan_history(dict(monthly=[eq * 1.05]))["plan_comparison"]["relation"] == "about equal"
    assert plan_history(dict(monthly=[eq * 0.95]))["plan_comparison"]["relation"] == "about equal"
    assert plan_history(dict(monthly=[eq * 1.2]))["plan_comparison"]["relation"] == "below"  # API-equivalent is 1/1.2 of the plan


def test_no_plan_comparison_without_a_stated_flat_plan_or_with_per_token_billing():
    eq = equivalent_per_30_days()
    assert plan_history({}).get("plan_comparison") is None
    metered = plan_history(dict(monthly=[eq * 4], metered=True))
    assert metered.get("plan_comparison") is None
    assert "your plan" not in " ".join(outputs(metered)[k] for k in ("console", "markdown", "html"))


def test_the_plan_comparison_is_hidden_for_a_short_history_and_json_says_so():
    r = short_history_report(dict(monthly=[20.0]))
    assert r.get("plan_comparison") is None
    out = outputs(r)
    assert "Plan comparison" in out["console"] and "not shown" in out["console"] and "under 28 days" in out["console"]
    written = advisor_report.for_json(dict(r, plan_comparison=dict(sentence="x")))
    assert written["plan_comparison"] is None and "plan_comparison" in written["hidden_for_short_history"]["fields"]


def test_a_sparse_history_says_it_does_not_measure_the_accounts_usage():
    eq = equivalent_per_30_days()
    r = plan_history(dict(monthly=[eq * 4]), days=12, per_day=10, every=5)  # requests on 12 days spread over about 60
    c = r["plan_comparison"]
    assert c["active_days"] == 12 and c["observed_days"] >= 55
    assert "does not measure" in c["caveat"] and "12 of the" in c["caveat"]


def test_the_above_and_below_wording_follows_the_relation(monkeypatch):
    """Mutation check: if the words are swapped the sentence contradicts the numbers, and this test notices."""
    eq = equivalent_per_30_days()
    for fixed, word in ((eq / 4, "above your plan"), (eq * 4, "below your plan")):
        c = plan_history(dict(monthly=[fixed]))["plan_comparison"]
        assert (c["api_equivalent_per_30_days"] > c["flat_monthly"]) == (word == "above your plan")
        assert word in c["sentence"]
