"""How sure an answer is, and a hand-off plan that saves too little to be worth a change. Invented figures only."""
from onism import advisor_confidence as C, advisor_decide as D, advisor_report
from onism.logs import Call
from tests.test_advisor_decide import CAT, GPU, SNAPSHOT, off_table, rows_for, tool_session


def test_the_bars_used_here_are_the_bars_that_decide():
    from onism import advisor_bars as B
    assert (C.OWN_ALL, C.SPLIT_MIN, C.MIN_OWN, C.MIN_HANDOFF) == (D.OWN_ALL, D.SPLIT_MIN, D.MIN_OWN, D.MIN_HANDOFF)
    assert (C.OWN_ALL, C.SPLIT_MIN, C.MIN_OWN, C.MIN_HANDOFF) == (B.OWN_ALL, B.SPLIT_MIN, B.MIN_OWN, B.MIN_HANDOFF)


# ---------------------------------------------------------------- one label per answer, from its weakest check

def plain(gap, bar=.10, **kw):
    return dict(dict(model="open/x-8b", gap=gap, bar=bar, passes=gap >= -bar, measured=False, no_reference=False, task="extraction"), **kw)


def test_quality_far_from_the_bar_is_clear_and_near_it_a_close_call():
    assert C.assess(dict(verdict="frontier", plain=plain(-.30)))["level"] == "clear"
    near = C.assess(dict(verdict="frontier", plain=plain(-.12)))
    assert near["level"] == "close call" and near["because"] == ("on public tests of extraction work, scored out of 100, the best model you could run "
                                                  "yourself, x-8b, gets 12 points lower than what you use now; this work needs it within 10 points")
    long = C.assess(dict(verdict="frontier", plain=plain(-.30, loop_p90=71)))["because"]
    assert long.endswith("; your jobs run 71+ steps in a row, where one wrong step can spoil the job, so it would have to be within 10 points")


def test_a_quality_bar_that_is_passed_does_not_hold_up_a_frontier_answer_its_cost_does():
    w = dict(verdict="frontier", plain=plain(-.02), billing=dict(basis="metered", avoidable=100., local_monthly=95.))
    got = C.assess(w)
    assert got["level"] == "close call" and "$95 a month against $100" in got["because"]
    w["billing"]["local_monthly"] = 300.
    assert C.assess(w)["level"] == "clear"


def test_missing_evidence_is_open_and_names_the_safe_default():
    assert C.assess(dict(verdict="frontier", plain=dict(no_reference=True)))["level"] == "open"
    first = C.assess(dict(verdict="measure first", deciding=[dict(short_missing="a public score for gpt-x")]))
    assert first["level"] == "open" and "a public score for gpt-x" in first["because"] and "keep what you use now" in first["because"]
    priced = dict(verdict="frontier", plain=plain(0.), billing=dict(basis="list estimate", covered_api=None))
    assert C.assess(priced)["level"] == "open"


def test_a_fixed_plan_settles_the_cost_with_room_to_spare():
    got = C.assess(dict(verdict="frontier", plain=plain(0.), billing=dict(basis="fixed plan", avoidable=0.)))
    assert got["level"] == "clear" and "fixed fee" in got["because"]


def test_coverage_counts_only_when_it_could_fall_back():
    own = dict(verdict="own", plain=plain(0.), billing=dict(basis="metered", avoidable=100., local_monthly=10.))
    assert C.assess(dict(own, covered_share=.99))["level"] == "clear"
    assert C.assess(dict(own, covered_share=.92))["level"] == "close call"        # under 90% part of it stays hosted
    split = dict(own, verdict="split")
    assert C.assess(dict(split, covered_share=.88))["level"] == "clear"           # near 90% is a rise, not a reversal
    got = C.assess(dict(split, covered_share=.52))
    assert got["level"] == "close call" and "under 50%" in got["because"]


def test_a_measured_check_is_named_even_when_another_check_sets_the_label():
    w = dict(verdict="own", plain=plain(0., measured=True), covered_share=1.,
             billing=dict(basis="metered", avoidable=6.525, local_monthly=3.))
    got = C.assess(w)
    assert got["level"] == "clear" and got["because"].startswith("a quality check on your own extraction requests")
    assert "$3.00 a month against $6.53" in got["because"]   # half-cents round up, as in the rest of the report


def test_a_workflow_in_parts_is_as_sure_as_its_least_sure_part():
    w = dict(verdict="split", parts=[dict(verdict="frontier", plain=plain(-.40)), dict(verdict="measure first")])
    assert C.assess(w)["level"] == "open"


def test_the_line_reads_as_a_sentence_and_nothing_weighable_gives_no_line():
    assert C.line(dict(level="clear", because="even the cautious estimate saves 9%")) == (
        "How sure: clear. Even the cautious estimate saves 9%.")
    assert C.assess(dict(verdict="frontier")) is None and C.line(None) is None


# ---------------------------------------------------------------- a hand-off has to save enough to be worth a change

def sparse(n=60, base=120_000, every=20, size=3_000):
    """Mostly short steps on a large context with a long tool output now and then: little for a helper to take."""
    rows, ctx = [], base
    for i in range(n):
        add = size if i % every == 0 else 300
        rows.append(Call(call_id=str(i), model="m", system="", prompt="p", messages=(("user", "p"),), output="[tool call] Bash {}",
                         input_tokens=ctx, output_tokens=400, timestamp=1.8e9 + 10 * i, workflow="agent-tool", accepted=None,
                         cached_tokens=ctx - add if i else 0, cache_write_tokens=add if i else ctx))
        ctx += add
    return rows


def weak_boss():
    """Open models far below on the whole job (agentic and code), as good as the boss on the helper's tests."""
    tab = off_table()
    for x in tab["scores"]:
        if x["m"].startswith("open/") and x["b"] in ("b1", "b2", "b3"):
            x["v"] = .60
    return tab


def decision(rows, tab):
    return D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, tab, {}, 30, {"agent: build and run": dict(cost=300.)},
                    catalog=CAT, hw=GPU)


def summary(d, rows):
    report = dict(own_or_frontier=d, workflow_types=dict(workflows=[dict(workflow="agent: build and run", model_mix=[
        dict(model="m", share_of_cost=1.)], long_context_share_of_cost=0, resume_share_of_cost=0)]),
        pricing=dict(priced_requests=len(rows)), stats=dict(requests=len(rows)))
    return " ".join(" ".join(advisor_report.plain_summary(report)).split())


def test_a_hand_off_that_saves_under_the_bar_is_no_hybrid():
    rows = sparse()
    d = decision(rows, weak_boss())
    w = d["workflows"][0]
    o = w["offload"]
    assert 0 < o["saved_share"][1] < D.MIN_HANDOFF
    assert o["verdict"] == "frontier" and w["verdict"] == "frontier" and o["too_small"] == o["saved_share"][1]
    assert o["deciding"] == [] and any("Not worth the change" in r for r in o["reasons"])
    assert w["confidence"]["level"] == "close call" and "under the 5% a change needs" in w["confidence"]["because"]
    text = summary(d, rows)
    assert "Keep your agent jobs as they are" in text and "at most 3%" in text
    assert "Your plan, from your logs" not in text and "A mix could also help" not in text


def test_a_hand_off_that_saves_well_above_the_bar_is_a_clear_hybrid_with_a_vouched_helper():
    rows = tool_session()
    d = decision(rows, weak_boss())
    w = d["workflows"][0]
    assert w["verdict"] == "hybrid" and w["offload"].get("too_small") is None
    assert w["confidence"] == dict(level="clear", because=f"even the cautious estimate saves "
                                                          f"{w['offload']['saved_share'][0]:.0%} of this work's cost")
    text = summary(d, rows)
    assert "a helper you run yourself: small-8b, which public tests vouch for" in text and "cannot vouch" not in text
    assert "How sure: clear." in text


def test_a_missing_score_or_price_for_owning_the_whole_job_leaves_a_mix_as_sure_as_its_saving():
    w = dict(verdict="hybrid", plain=dict(no_reference=True),
             offload=dict(verdict="hybrid", saved_share=[.12, .20], helpers=[dict(kind="owned", net_share=[.12, .20])]))
    assert C.assess(w) == dict(level="clear", because="even the cautious estimate saves 12% of this work's cost")
    assert C.assess(dict(w, verdict="frontier", offload={}))["level"] == "open"
    unpriced = dict(w, plain=plain(-.02, kept_hosted=dict(cost=None, owning=None, fixed=False)))
    assert C.assess(unpriced)["level"] == "clear"


def test_a_model_kept_hosted_before_any_bill_is_weighed_on_the_same_figures():
    kept = lambda **k: dict(verdict="frontier", plain=plain(-.02, kept_hosted=dict(dict(cost=40., owning=None, fixed=False), **k)))
    got = C.assess(kept())
    assert got["level"] == "clear" and "about $40 per 30 days" in got["because"] and "$150 a month" in got["because"]
    assert C.assess(kept(cost=130.))["level"] == "close call"
    assert C.assess(kept(cost=None))["level"] == "open"
    assert C.assess(kept(cost=0., fixed=True))["level"] == "clear"


def test_jobs_judged_in_parts_lead_with_the_planners_mix_and_name_the_owned_part_after_it():
    """A planner that takes a helper, with subagents whose work an owned model covers: the verdict is split, but the
    headline must not read as owning a small share of the work and say nothing of the much larger hand-off saving."""
    plan = [Call(**{**c.__dict__, "output": "[tool call] Task {}" if i % 10 == 0 else c.output}) for i, c in enumerate(tool_session())]
    subs = [Call(call_id=f"s{i}", model="m", system="", prompt="p", messages=(("user", "p"),), output="[tool call] Read {}",
                 input_tokens=50_000, output_tokens=100, timestamp=1.8e9 + 400 + 10 * i, workflow="subagent:agent-tool",
                 accepted=None) for i in range(3)]
    rows = plan + subs
    d = D.decide(rows, ["s"] * len(rows), rows_for(rows), SNAPSHOT, off_table(), {}, 30, {"orchestration": dict(cost=300.)},
                 catalog=CAT, hw=GPU)
    w = d["workflows"][0]
    assert w["verdict"] == "split" and [p["verdict"] for p in w["parts"]] == ["hybrid", "own"]
    text = " ".join(advisor_report.plain_summary(dict(own_or_frontier=d, stats=dict(requests=len(rows)),
                                                     pricing=dict(priced_requests=len(rows)))))
    head = text[:text.index("How sure")]
    assert "boss of your agent jobs" in head and "The work it hands to helper agents could also run on small-8b" in head
    assert "Run your own model for" not in head
