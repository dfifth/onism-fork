"""Generated views show one answer from safe aggregates, escape what came from the logs, and never show per-request rows."""

from onism import advisor_report as view


def sample():
    return dict(
        answer="Frontier calls for all of your work.", period="June", days=30,
        stats=dict(requests=4, sessions=2, files=1, records=4, excluded=0, duplicates=0, estimated=0,
                   dated_requests=4, priced_requests=3),
        current=dict(fixed=20, total=30, equivalent=88),
        tasks=dict(findings=[], truth_count=1, feedback_count=2, requests=[{"private": "do not show"}]),
        hardware=dict(ram_gib=16, vram_gib=8), hardware_notes=["Hardware was entered by hand. Nothing was detected."],
        timeline={"June": 4}, models={"current": 3, "other": 1}, limitations=["Costs are list prices."],
        pricing={}, plan_comparison=None, plan_comparison_hidden=False)


def test_distributions_and_costs_have_distinct_denominators():
    text = view.markdown(sample())
    for part in ("75.0%", "25.0%", "$88.00", "$20.00", "Frontier calls for all of your work."):
        assert part in text
    assert "do not show" not in text
    summary = view.summary(sample())
    assert "$88.00" in summary and "Frontier calls for all of your work." in summary and "do not show" not in summary


def test_untrusted_markup_and_controls():
    r = sample()
    r["answer"] = "\x1b[31m<script>attack</script> [link](bad) |"
    r["models"] = {'"><img src=x>': 1}
    text = view.markdown(r)
    assert "<img" not in text and "attack</script>" not in text
    assert "&lt;script&gt;" in text and "do not show" not in text
    assert text.count("<script") == 0 and "[link](bad)" not in text
    assert "\x1b" not in view.summary(r)


def test_empty_report_works_without_pricing():
    r = sample()
    r["stats"]["requests"] = 0
    r.update(models={}, timeline={}, answer="No usable requests.")
    r["current"].update(total=None, equivalent=None, fixed=None)
    for render in (view.markdown, view.summary):
        assert "No usable requests." in render(r)


def test_no_old_engine_sections():
    text = view.markdown(sample()) + view.summary(sample())
    for old in ("PRIMARY ROUTES", "LOCAL OPTION", "Compare scenarios", "Routing by scenario", "Keep your existing setup",
                "Should you fine-tune", "Cheapest steps"):
        assert old not in text, old


def test_hardware_notes_stay_escaped():
    r = sample()
    r["hardware_notes"] = ["Detected <img src=bad>"]
    text = view.markdown(r)
    assert "Detected &lt;img" in text and "<img" not in text
