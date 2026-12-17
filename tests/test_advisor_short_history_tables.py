"""Cost tables, cards and the what-if panel say what a figure is when the history is under 28 days, and show no break-even."""
import re

from onism import advisor_report
from tests.test_advisor_pricing_agent import build, two_message_session

RATES = {"model-omega": {"input": 3.0, "cached": 0.3, "write": 3.75, "output": 15.0}}
PROFILE = dict(rates=RATES, local_monthly=1, purchase=800, hosted_model="model-omega")


def visible(page):
    return " ".join(re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S).split())


def short_report(tmp_path):
    path, _ = two_message_session(tmp_path / "s", secret=False)
    return build(path, dict(rates=RATES, local_monthly=1))[1]


def long_report(tmp_path):
    path, _ = two_message_session(tmp_path / "l", secret=False, second="2026-02-01")
    return build(path, dict(rates=RATES, local_monthly=1))[1]






