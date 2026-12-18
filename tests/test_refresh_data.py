"""The weekly data refresh: one snapshot of each stem stays, and the summary names what a person must check. No network."""
import importlib.util
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("refresh_data", ROOT / "bench/refresh_data.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_a_refresh_keeps_only_the_new_snapshot_of_each_stem(tmp_path):
    for name in ("catalog-2026-12-14.json", "catalog-2027-01-04.json", "catalog-gguf-2026-12-14.json", "plan-limits-2026-12-16.json"):
        (tmp_path / name).write_text("{}")
    assert R.prune("catalog", "catalog-2027-01-04.json", tmp_path) == ["catalog-2026-12-14.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["catalog-2027-01-04.json", "catalog-gguf-2026-12-14.json",
                                                          "plan-limits-2026-12-16.json"]


def test_the_summary_lists_hand_copied_tables_that_have_grown_old(tmp_path):
    for name in ("catalog-2027-03-01.json", "plan-limits-2026-12-16.json", "machine-prices-2027-02-20.json"):
        (tmp_path / name).write_text("{}")
    text = R.summary(date(2027, 3, 1), {"catalog": "old"}, {"catalog": "new"}, ["catalog-2026-12-14.json"],
                     ["Catalog against `x`: 1 added, 0 removed, 2 price changes."], folder=tmp_path)
    assert "| catalog | old | new |" in text and "Replaced files: `catalog-2026-12-14.json`." in text
    assert "\n\nCatalog against `x`: 1 added" in text
    assert "- `plan-limits-2026-12-16.json`: 75 days old" in text and "machine-prices" not in text   # 9 days is fine
    assert "catalog-2027-03-01" not in text.split("## Copied by hand")[1]                         # rebuilt, not hand-copied


def test_the_workflow_tests_staged_data_and_never_merges():
    wf = (ROOT / ".github/workflows/refresh-data.yml").read_text()
    assert wf.index("git add -A onism/data docs") < wf.index("pytest -q")
    assert "gh pr create" in wf and "merge" not in wf.replace("Nothing merges on its own", "")
    assert "--draft" in wf


def test_the_public_votes_are_rebuilt_with_the_catalog_not_copied_by_hand():
    assert "preference-votes" in R.REBUILT
    cell = R.counts("preference-votes", next(iter(sorted((ROOT / "onism/data").glob("preference-votes-*.json")))))
    assert cell.startswith("`preference-votes-") and "models rated on all prompts" in cell
