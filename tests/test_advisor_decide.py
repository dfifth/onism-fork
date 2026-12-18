"""Own or call the frontier, judged per kind of work: benchmarks from each task, compared with what you use now, a bar set by
how routine and failure-prone the work is, needed (not carried) context, own / split / measure first / frontier, cost and
training. Invented models, scores, machines and sessions only."""
import pytest

from onism import advisor_decide as D, advisor_report
from onism.logs import Call
from tests.test_advisor_agent_profile import agent_session, build

FAMS = ("agentic", "code", "knowledge", "long_context", "instruction_following", "summarization", "extraction")
BENCH = {"agentic": ["b1", "b2"], "code": ["b3"], "knowledge": ["b4"], "long_context": ["b5"], "instruction_following": ["b6"],
         "summarization": ["b7"], "extraction": ["b8"]}
ALL = [b for bs in BENCH.values() for b in bs]


def table(open_scores, incumbent=.80, extra=()):
    rows = ([dict(m="m", b=b, v=incumbent) for b in ALL] if incumbent is not None else [])
    rows += [dict(m="lab/closed-pro", b=b, v=.95) for b in ALL]   # a much stronger closed model: never the reference
    for model, v in open_scores.items():
        rows += [dict(m=model, b=b, v=v) for b in ALL]
    return {"retrieved": "2026-12-15", "_labels": {"extraction": "extraction", "writing": "instruction_following"},
            "families": {f: dict(benchmarks=BENCH[f], min_benchmarks=2 if f == "agentic" else 1) for f in FAMS},
            "benchmarks": {b: dict(name=f"Bench {b}") for b in ALL}, "scores": rows + list(extra)}


SNAPSHOT = {"hosted": [dict(id="lab/closed-pro", open_weight=False, context=1_000_000),
                       dict(id="open/big-100b", open_weight=True, context=400_000),
                       dict(id="open/small-8b", open_weight=True, context=400_000),
                       dict(id="open/short-8b", open_weight=True, context=32_000)], "open_weights": []}
SCORES = {"open/big-100b": .77, "open/small-8b": .72, "open/short-8b": .79}   # 3, 8 and 1 points below what you use now
GPU = dict(ram_gib=64, available_gib=48, vram_gib=24, free_vram_gib=24, gpus=[dict(vram_gib=24)], disk_gib=500, manual=True)


def call(i, tool="Bash", inp=50_000, at=0., workflow="agent-tool", out=100):
    return Call(call_id=str(i), model="m", system="", prompt="p", messages=(("user", "p"),),
                output=f"[tool call] {tool} {{}}" if tool else "ok", input_tokens=inp, output_tokens=out, timestamp=1.8e9 + at,
                workflow=workflow, accepted=None)


def rows_for(calls, **flags):
    return [dict(dict(task="tool use", repeated=False, routine=False, correction=False, difficulty="uncertain"), **flags) for _ in calls]


def decide(calls, rows=None, p=None, cost=300., tab=None, hw=None, only=None, ids=None, catalog=None):
    costs = {"agent: build and run": dict(cost=cost), "orchestration": dict(cost=cost), "conversation and writing": dict(cost=cost),
             "quick question": dict(cost=cost)}
    costs = {only: costs[only]} if only else costs
    return D.decide(calls, ids or ["s"] * len(calls), rows or rows_for(calls), SNAPSHOT, tab or table(SCORES), p or {}, 30, costs,
                    hw=hw, catalog=catalog)["workflows"]


def build_session(loop=3, inp=50_000, n=40):
    out, i = [], 0
    while len(out) < n:
        out += [call(i + k, ("Bash", "Edit")[k % 2], inp=inp, at=10 * (i + k)) for k in range(loop)]
        out.append(call(i + loop, None, inp=inp, at=10 * (i + loop)))
        i += loop + 1
    return out


def test_context_needed_is_measured_per_task_not_from_what_a_resumed_session_carries():
    rows = [call(0, inp=20_000, at=0), call(1, inp=60_000, at=60), call(2, inp=300_000, at=3700), call(3, inp=320_000, at=3760)]
    needed, carried = D.needed_context([rows])
    assert carried == [20_000, 60_000, 300_000, 320_000] and needed == [60_000, 40_000]
    assert D.task_needs([rows]) == [60_000, 60_000, 40_000, 40_000]


def test_the_reference_is_your_current_model_not_the_best_closed_one():
    w = decide(build_session())[0]
    assert w["owned_candidate"] == "open/small-8b" and w["bars"]["agent"] == D.GAP   # 8 points below "m", not 23 below the best
    assert any("against your current model (m)" in r for r in w["reasons"])


def test_without_scores_for_your_model_contemporary_peers_priced_like_it_are_the_reference():
    snap = dict(SNAPSHOT, hosted=SNAPSHOT["hosted"] + [dict(id="m", open_weight=False, context=1_000_000, released="2026-06-01", price=dict(output=10.)),
                                                       *[dict(id=f"peer/{k}", open_weight=False, context=1_000_000, released="2026-05-01",
                                                              price=dict(output=12.)) for k in range(3)],
                                                       *[dict(id=f"old/{k}", open_weight=False, context=1_000_000, released="2023-01-01",
                                                              price=dict(output=10.)) for k in range(3)]])
    extra = [dict(m=f"peer/{k}", b=b, v=.78) for k in range(3) for b in ALL] + [dict(m=f"old/{k}", b=b, v=.20) for k in range(3) for b in ALL]
    tab = table(SCORES, incumbent=None, extra=extra)
    calls = build_session()
    w = D.decide(calls, ["s"] * len(calls), rows_for(calls), snap, tab, {}, 30, {"agent: build and run": dict(cost=300.)})["workflows"][0]
    assert any("median of closed models priced like m and released within a year" in r for r in w["reasons"])
    assert w["owned_candidate"] == "open/small-8b"   # 6 points below the peers' 0.78; the 2023 models and their 0.20 are ignored
    assert any("Bench b1 0.72 vs 0.78" in r for r in w["reasons"])


def test_no_fair_reference_for_routine_work_means_measure_first_on_a_model_that_fits():
    snap = dict(SNAPSHOT, hosted=SNAPSHOT["hosted"] + [dict(id="open/tiny-4b", open_weight=True, context=32_000)])
    tab = table(dict(SCORES, **{"open/tiny-4b": .70}), incumbent=None)
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    rows = rows_for(calls, task="extraction", routine=True, repeated=True)
    w = D.decide(calls, [f"s{i}" for i in range(30)], rows, snap, tab, {}, 30, {"quick question": dict(cost=50.)}, hw=GPU)["workflows"][0]
    assert w["verdict"] == "measure first" and "open/tiny-4b fits the computer Onism ran on" in " ".join(w["reasons"])


def test_long_tool_loops_and_elevated_difficulty_make_the_bar_strict():
    long = decide(build_session(loop=12))[0]
    assert long["bars"]["agent"] == D.STRICT and long["owned_candidate"] == "open/big-100b"   # 8 points is too far for long loops
    hard = [call(i, None, at=10_000 * i) for i in range(10)]
    w = decide(hard, rows_for(hard, task="writing", difficulty="elevated"))[0]
    assert w["bars"]["writing"] == D.STRICT


def test_routine_work_gets_the_wider_bar():
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    tab = table({"open/small-8b": .67})   # 13 points below: passes only the routine bar
    w = D.decide(calls, [f"s{i}" for i in range(30)], rows_for(calls, task="extraction", routine=True), SNAPSHOT, tab, {}, 30,
                 {"quick question": dict(cost=300.)})["workflows"][0]
    assert w["bars"]["extraction"] == D.ROUTINE and w["tasks"] == {"extraction": "open/small-8b"}


def test_part_of_a_workflow_that_fits_is_split_off():
    # Ten one-request sessions: six need 50K, four need 600K, more than any open model here holds.
    calls = [call(i, None, inp=50_000 if i < 6 else 600_000, at=10_000 * i) for i in range(10)]
    # Give the covered six requests their own prices. A workflow total cannot price a subset.
    w = decide(calls, rows_for(calls, task="writing"), ids=[f"s{i}" for i in range(10)],
               catalog={"m": dict(input=1000, output=1, cached=None)})[0]
    assert w["billing"]["covered_api"] == pytest.approx(300.0006)
    assert w["verdict"].startswith("split") and w["covered_share"] == 0.6


def test_a_measured_quality_check_decides_its_task():
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    rows = rows_for(calls, task="extraction", routine=True)
    p = dict(outcomes=[dict(task="extraction", model="qwen3:8b", route="local", successes=196, total=200)], minimum_success=.9)
    w = D.decide(calls, [f"s{i}" for i in range(30)], rows, SNAPSHOT, table({}), p, 30, {"quick question": dict(cost=300.)}, hw=GPU)["workflows"][0]
    assert w["tasks"] == {"extraction": "qwen3:8b"} and w["verdict"] == "own"
    assert any("measured on your own requests: 98% success" in r for r in w["reasons"])


def test_orchestration_judges_planner_and_subagents_apart():
    calls = [call(i, "Task", at=10 * i) for i in range(5)] + [call(10 + i, "Read", at=100 + 10 * i, workflow="subagent:agent-tool")
                                                             for i in range(30)]
    w = decide(calls, catalog={"m": dict(input=150, output=1, cached=None)})[0]
    planner, helpers = w["parts"]
    assert helpers["billing"]["covered_api"] == pytest.approx(225.003)
    assert (planner["workflow"], helpers["workflow"]) == ("planner", "subagents")
    assert planner["bars"]["agent"] == D.STRICT and helpers["bars"]["agent"] == D.GAP and helpers["owned_candidate"] == "open/small-8b"


def test_writing_with_many_corrections_is_quality_sensitive():
    calls = [call(i, None, at=10 * i, out=800) for i in range(30)]
    picky = decide(calls, rows_for(calls, task="writing", correction=True))[0]
    assert picky["strict"] and any("30 of 30 prompts correct" in r for r in picky["reasons"])


def test_no_open_model_holds_the_needed_context_means_frontier():
    w = decide(build_session(inp=500_000))[0]
    assert w["verdict"] == "frontier" and any("has a window of 500,000" in r for r in w["reasons"])


def test_cost_decides_once_quality_passes():
    s = build_session()
    assert decide(s, cost=40.)[0]["verdict"] == "frontier"
    assert decide(s, p=dict(purchase=3600, local_monthly=20, horizon=36))[0]["verdict"] == "own"
    assert decide(s, p=dict(monthly=[100]), only="agent: build and run")[0]["cost_per_30_days"] == 100.0


def test_training_from_repeats_is_not_judged_by_general_benchmarks():
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(250)]
    rows = rows_for(calls, task="extraction", routine=True, repeated=True)
    w = D.decide(calls, [f"s{i}" for i in range(250)], rows, SNAPSHOT, table({}), {}, 30, {"quick question": dict(cost=300.)})["workflows"][0]
    assert any(t["direction"] == "extraction" for t in w["training"]) and "train" not in w


def test_a_table_without_the_mapped_families_gives_frontier():
    tab = dict(table(SCORES), families={"summarization": dict(benchmarks=["b7"], min_benchmarks=1)})
    assert decide(build_session(), tab=tab)[0]["verdict"] == "frontier"


def test_the_decision_is_deterministic():
    s = build_session()
    assert decide(s) == decide(s)


def test_the_report_leads_with_the_decision(tmp_path):
    r = build(agent_session(tmp_path))
    assert r["own_or_frontier"]["workflows"][0]["workflow"] == "agent: build and run"
    summary = advisor_report.summary(r)
    assert summary.index("OWN OR FRONTIER") < summary.index("COSTS")
    assert "a new session per task would need" in " ".join(summary.split())


# Offloading bounded steps (commands, reads, searches) to an owned subagent while the frontier model keeps planning.
OFF_FAMS = ("tool_calling", "summarization")


def off_table(open_v=.78, with_tools=True):
    tab = table({"open/small-8b": open_v, "open/big-100b": open_v})
    tab["families"]["tool_calling"] = dict(benchmarks=["b9"], min_benchmarks=1)
    tab["benchmarks"]["b9"] = dict(name="Bench b9")
    if with_tools:
        tab["scores"] += [dict(m="m", b="b9", v=.80), dict(m="open/small-8b", b="b9", v=open_v), dict(m="open/big-100b", b="b9", v=open_v)]
    return tab


CAT = {"m": dict(input=3., cached=.3, write=3.75, output=15.)}


def tool_session(n=30, out_size=20_000, cached=True):
    """An agent job: each command's output (out_size tokens) enters the conversation and every later request re-reads it."""
    rows, ctx = [], 30_000
    for i in range(n):
        rows.append(Call(call_id=str(i), model="m", system="", prompt="p", messages=(("user", "p"),), output="[tool call] Bash {}",
                         input_tokens=ctx, output_tokens=100, timestamp=1.8e9 + 10 * i, workflow="agent-tool", accepted=None,
                         cached_tokens=(ctx - out_size) if cached and i else 0, cache_write_tokens=out_size if i else ctx))
        ctx += out_size
    return rows


def offload(rows, tab, hw=GPU, cost=300.):
    return D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, tab, {}, 30, {"agent: build and run": dict(cost=cost)},
                    catalog=CAT, hw=hw)["workflows"][0]


def test_offloading_saves_a_bounded_share_and_names_a_small_subagent():
    w = offload(tool_session(), off_table())
    o = w["offload"]
    assert o["steps"] == 29 and 0 < o["saved_share"][0] < o["saved_share"][1] <= 1
    assert o["step_context_p90"] == 20_000 + D.SUBAGENT_BASE and o["model"] == "open/small-8b"
    assert o["verdict"] == "hybrid" and w["verdict"] == "hybrid"   # the whole job is not owned; its steps are


def test_without_tool_calling_evidence_the_subagent_is_measured_first():
    w = offload(tool_session(), off_table(with_tools=False))
    assert w["offload"]["verdict"] == "measure first" and "tool_calling" in " ".join(w["offload"]["reasons"])


def test_a_weak_open_model_keeps_the_steps_on_the_frontier():
    assert offload(tool_session(), off_table(open_v=.60))["offload"]["verdict"] == "frontier"


def test_savings_never_exceed_what_was_read_from_the_cache():
    from onism import portfolio
    rows = tool_session(cached=False)
    o = offload(rows, off_table())["offload"]
    total = sum(portfolio.price(c, CAT["m"], True) for c in rows)
    writes_only = 29 * 20_000 * (1 - D.SUMMARY_LOW) * CAT["m"]["write"] / 1e6   # nothing re-read: only each output's cache write
    assert abs(o["saved_share"][1] - round(writes_only / total, 4)) < 1e-4


def test_writing_without_tool_steps_has_no_offload():
    calls = [call(i, None, at=10 * i) for i in range(30)]
    assert decide(calls, rows_for(calls, task="writing"))[0].get("offload") is None


def test_the_plain_plan_names_the_steps_to_hand_off_and_the_helpers_in_order():
    from onism import advisor_report
    rows = tool_session()
    rows += [Call(call_id=f"h{i}", model="cheap", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=5_000,
                  output_tokens=50, timestamp=1.8e9 + 1000 + i, workflow="agent-tool", accepted=None) for i in range(3)]
    cat = dict(CAT, cheap=dict(input=1., cached=.1, write=1.25, output=5.))
    d = D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, off_table(with_tools=False), {}, 30,
                 {"agent: build and run": dict(cost=300.)}, catalog=cat, hw=GPU)
    w = d["workflows"][0]
    assert w["offload"]["drives_verdict"] and w["offload"]["tools"][0]["tool"] == "Bash"
    report = dict(own_or_frontier=d, workflow_types=dict(workflows=[dict(workflow="agent: build and run", model_mix=[
        dict(model="m", share_of_cost=.9)], long_context_share_of_cost=0, resume_share_of_cost=0)]))
    text = " ".join(" ".join(advisor_report.plain_summary(report)).split())
    assert "Your plan, from your logs:" in text and "Keep m as the boss" in text
    assert "29 of your 29 Bash calls printed 2,000+ tokens" in text
    assert text.index("a. Now: cheap, a model you already use") < text.index("b. Next:")
    assert "of every $1 is its own work" in text
    assert "shorter outputs cost as much to hand off as they save" in text and "no open model has public tool-use scores" in text


def test_the_owned_helper_is_the_smallest_that_keeps_up_and_the_others_say_why_they_lost():
    tab = off_table()
    tab["families"]["summarization"] = dict(benchmarks=["b8"], min_benchmarks=1)
    tab["benchmarks"]["b8"] = dict(name="Bench b8")
    tab["scores"] = [x for x in tab["scores"] if x["b"] != "b9"] + [
        dict(m="open/small-8b", b="b9", v=.50), dict(m="open/big-100b", b="b9", v=.75),
        dict(m="open/small-8b", b="b8", v=.95), dict(m="open/big-100b", b="b8", v=.95)]
    o = offload(tool_session(), tab)["offload"]
    pick = o["owned_choice"]
    # No closed model has tool-use scores: the bar is the best open model (0.75); the 8B model is 25 points under it.
    assert pick["model"] == "open/big-100b" and not pick["fair_reference"] and pick["bar"] == .75
    assert any(x["model"] == "open/small-8b" and "points under the bar" in x["why"] for x in pick["rejected"])


def helper_table():
    tab = off_table()
    tab["families"]["summarization"] = dict(benchmarks=["b8"], min_benchmarks=1)
    tab["benchmarks"]["b8"] = dict(name="Bench b8")
    tab["scores"] = [x for x in tab["scores"] if x["b"] != "b9"] + [
        dict(m="open/small-8b", b="b9", v=.50), dict(m="open/big-100b", b="b9", v=.75),
        dict(m="open/small-8b", b="b8", v=.95), dict(m="open/big-100b", b="b8", v=.95)]
    return tab


def test_training_a_smaller_helper_is_worth_trying_with_enough_long_outputs():
    w = offload(tool_session(n=520, out_size=2_500), helper_table())
    t = next(x for x in w["training"] if x["direction"] == "helper")
    # The 8B model writes faithful summaries and is 15 points short of the tool-use bar: within reach of training.
    assert t["verdict"] == "worth trying" and t["base"] == "open/small-8b" and t["examples"] == 519
    assert "how" not in t and any("1,214" in x or "519" in x for x in t["why"])


def test_training_waits_for_enough_examples_and_the_planner_is_judged_too():
    w = offload(tool_session(), helper_table())
    t = {x["direction"]: x for x in w["training"]}
    assert t["helper"]["verdict"] == "not yet" and "Onism wants 500" in t["helper"]["why"][0]
    assert t["planner"]["verdict"] in ("not worth it", "worth trying") and t["planner"]["why"]


def test_the_plain_summary_has_a_training_section_with_verdicts():
    from onism import advisor_report
    rows = tool_session(n=520, out_size=2_500)
    d = D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, helper_table(), {}, 30,
                 {"agent: build and run": dict(cost=300.)}, catalog=CAT, hw=GPU)
    text = " ".join(" ".join(advisor_report.training_lines(d)).split())
    assert "Training an open model:" in text and "WORTH TRYING" in text and "How 1:" not in text


def test_planner_and_helper_parts_that_differ_never_make_a_split_without_owning_anything(monkeypatch):
    calls = [call(i, "Task" if i % 10 == 0 else "Bash", at=10 * i, workflow=("subagent:x" if i % 3 == 0 else "agent-tool"))
             for i in range(60)]
    verdicts = iter(["measure first", "frontier"])
    real = D._judge

    def fake(*a, **k):
        out = real(*a, **k)
        out["verdict"] = next(verdicts)
        return out
    monkeypatch.setattr(D, "_judge", fake)
    w = next(x for x in decide(calls, rows_for(calls)) if x["workflow"] == "orchestration")
    assert [x["verdict"] for x in w["parts"]] == ["measure first", "frontier"] and w["verdict"] == "measure first"


def test_a_paid_helper_needs_a_public_compaction_score_at_least_near_the_field_median():
    tab = off_table()
    tab["families"]["compaction"] = dict(benchmarks=["c1"], min_benchmarks=1)
    tab["benchmarks"]["c1"] = dict(name="Bench c1")
    tab["scores"] += [dict(m=x, b="c1", v=v) for x, v in (("open/small-8b", .5), ("open/big-100b", .6), ("p1", .9), ("p2", .4))]
    snap = dict(SNAPSHOT, hosted=SNAPSHOT["hosted"] + [dict(id="p1", context=200_000, price=dict(output=2.)),
                                                      dict(id="p2", context=200_000, price=dict(output=1.))])
    cat = dict(CAT, p1=dict(input=.5, cached=.05, write=.6, output=2.), p2=dict(input=.2, cached=.02, write=.25, output=1.))
    rows = tool_session()
    d = D.decide(rows, ["s"] * len(rows), rows_for(rows), snap, tab, {}, 30, {"agent: build and run": dict(cost=300.)}, catalog=cat)
    ev = d["workflows"][0]["offload"]["hosted_evidence"]
    # The field median is 0.55; p2 (0.40) falls more than 10 points under it, so the dearer p1 (0.90) is chosen.
    assert ev["choice"]["model"] == "p1" and ev["refs"]["compaction"]["score"] == 0.55


def test_hand_offs_follow_the_published_delegation_experiments_in_direction():
    """Published runs: quick lookups cost 35% to 81% more when handed off, while a test loop handed off saved 35% and a
    reading task 77%. The hand-off model, with the measured helper start-up and the boss's extra writing, agrees in sign."""
    import json
    from pathlib import Path
    ev = json.loads((Path(D.__file__).parent / "data" / "delegation-evidence-2026-12-16.json").read_text())
    assert D.SUBAGENT_BASE == ev["parameters"]["helper_start_tokens"]["value"]
    assert D.BOSS_EXTRA == ev["parameters"]["boss_extra_output_per_helper_token"]["high"]
    assert any(c["change"] > 0.3 for c in ev["cases"] if "lookup" in c["task"] and "change" in c)
    short = offload(tool_session(n=4, out_size=3000), off_table())["offload"]
    assert short is None or not short["steps"]                                # a quick lookup stays with the boss
    loop = offload(tool_session(n=30, out_size=8000), off_table())["offload"]
    assert loop["steps"] == 29 and loop["saved_share"][0] > 0                 # a long loop of large outputs pays even when cautious
    w = offload(tool_session(n=30, out_size=8000), off_table())
    assert any("published experiments" in r for r in w["reasons"])


def test_a_saving_that_can_turn_into_a_loss_says_both():
    assert D._saving_span(-0.02, 0.09) == "saves up to 9%, or costs up to 2% more"
    assert D._saving_span(0.04, 0.09) == "saves 4% to 9%" and D._saving_span(-0.05, -0.01) == "costs 1% to 5% more"


def compaction_table(small_compaction):
    """The 8B model has no tool-use score, only a compaction score; your boss model's own compaction score is the bar."""
    tab = helper_table()
    tab["families"]["compaction"] = dict(benchmarks=["c1"], min_benchmarks=1)
    tab["benchmarks"]["c1"] = dict(name="Bench c1")
    tab["scores"] = [x for x in tab["scores"] if not (x["m"] == "open/small-8b" and x["b"] == "b9")] + [
        dict(m="m", b="c1", v=.72), dict(m="open/small-8b", b="c1", v=small_compaction)]
    return tab


def test_a_compaction_score_vouches_for_an_owned_helper_without_a_tool_use_score_and_it_comes_first_when_it_fits():
    pick = offload(tool_session(), compaction_table(.70))["offload"]["owned_choice"]
    assert pick["model"] == "open/small-8b" and pick["tool"] is None and pick["condenses"] and pick["passes"]
    assert pick["fits_here"] and pick["compaction"] == .70 and pick["compaction_bar"] == .72
    assert pick["compaction_label"] == "your boss model (m)"
    assert any(x["model"] == "open/big-100b" for x in pick["rejected"])


def test_a_compaction_score_below_the_bar_rules_an_owned_helper_out():
    pick = offload(tool_session(), compaction_table(.50))["offload"]["owned_choice"]
    assert pick["model"] == "open/big-100b"
    assert any(x["model"] == "open/small-8b" and "condenses an agent's history less well (0.50 against 0.72)" in x["why"]
               for x in pick["rejected"])


def test_without_a_machine_in_the_profile_public_prices_decide_whether_owning_pays():
    s = build_session()
    w = decide(s, cost=300.)[0]                 # 40 requests in one hour of work: a rented GPU for an hour costs cents
    assert w["verdict"] == "own (rent a machine)" and w["machine"]["cheapest"]["kind"] == "rent"
    assert w["machine"]["covered_cost"] == 300.0
    assert any(r.startswith("  Rent ") for r in w["reasons"]) and not any("Speed is not checked" in r for r in w["reasons"])
    assert w["speed"]["device"] == "RTX A5000" and any(r.startswith("Speed on one RTX A5000") for r in w["reasons"])
    text = " ".join(" ".join(advisor_report.plain_summary(dict(own_or_frontier=dict(workflows=[w], summary="", frontier_reference="",
                                                                                     basis="")))).split())
    assert "yourself for this work, on a rented machine that holds it" in text and "against about $300 for this work now" in text


def test_the_compaction_bar_is_your_boss_score_where_it_was_tested_and_the_median_model_elsewhere():
    tab = compaction_table(.70)
    # The 8B model is scored only on a second test (c2) that your boss model never took: three peers set its median.
    tab["families"]["compaction"]["benchmarks"] = ["c1", "c2"]
    tab["benchmarks"]["c2"] = dict(name="Bench c2")
    tab["scores"] = [x for x in tab["scores"] if not (x["m"] == "open/small-8b" and x["b"] == "c1")] + [
        dict(m="open/small-8b", b="c2", v=.66), dict(m="lab/closed-pro", b="c2", v=.74), dict(m="open/big-100b", b="c2", v=.50)]
    pick = offload(tool_session(), tab)["offload"]["owned_choice"]
    assert pick["model"] == "open/small-8b" and pick["condenses"] and pick["compaction_bar"] == .66   # median of .50, .66, .74
    assert pick["compaction_label"] == "your boss model (m) where it was tested, else the median model"
