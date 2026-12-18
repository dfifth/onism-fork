"""The benchmark counts the docs quote are the bundled table's, so a data refresh cannot leave them stale."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("doc_counts", ROOT / "bench/advisor_bench/doc_counts.py")
DC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DC)

FACTS = dict(file="benchmarks-2027-01-05.json", retrieved="2027-01-04", scores=1234, models=140, paired=110,
             pairs=[("code", 120), ("math", 60)])
LIMITS = ("x (894 scores for 129 catalog models, from A) is thin: 100 of the catalog's models are in at least one usable "
          "pair. Usable comparisons by family: code 113 pairs, math 55. Many pairs are ambiguous.")
GUIDE = "bundles `onism/data/benchmarks-2026-12-17.json`: 886 public per-model scores for 129 catalog models, retrieved 2026-12-16 from"


def test_the_docs_quote_the_bundled_table():
    assert DC.main(["--check"]) == 0


def test_a_refresh_rewrites_every_count_and_nothing_else():
    limits, guide = DC.rewrite(FACTS, LIMITS, GUIDE)
    assert limits == ("x (1,234 scores for 140 catalog models, from A) is thin: 110 of the catalog's models are in at least "
                      "one usable pair. Usable comparisons by family: code 120 pairs, math 60. Many pairs are ambiguous.")
    assert guide == ("bundles `onism/data/benchmarks-2027-01-05.json`: 1,234 public per-model scores for 140 catalog models, "
                     "retrieved 2027-01-04 from")
    assert DC.rewrite(FACTS, limits, guide) == (limits, guide)


def test_a_moved_sentence_stops_the_rewrite_instead_of_guessing():
    with pytest.raises(ValueError):
        DC.rewrite(FACTS, "nothing to match here", GUIDE)
