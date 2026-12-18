"""Bundled data is found by its newest date, so a data refresh changes no code."""
import re
from pathlib import Path

from onism import datafiles

ROOT = Path(__file__).resolve().parents[1]


def test_the_newest_snapshot_of_a_stem_wins_and_a_longer_stem_never_matches(tmp_path):
    for name in ("catalog-2026-01-02.json", "catalog-2026-03-01.json", "catalog-gguf-2026-09-09.json", "catalog-notes.json"):
        (tmp_path / name).write_text("{}")
    assert datafiles.latest("catalog", tmp_path).name == "catalog-2026-03-01.json"
    assert datafiles.latest("catalog-gguf", tmp_path).name == "catalog-gguf-2026-09-09.json"
    assert [d for d, _ in datafiles.dated("catalog", tmp_path)] == ["2026-01-02", "2026-03-01"]
    assert datafiles.latest("benchmarks", tmp_path) is None
    assert datafiles.stems(tmp_path) == {"catalog": ["2026-01-02", "2026-03-01"], "catalog-gguf": ["2026-09-09"]}


def test_the_package_holds_one_snapshot_of_each_stem():
    """A refresh replaces a snapshot: two of one stem would ship stale data nobody reads."""
    assert all(len(dates) == 1 for dates in datafiles.stems().values()), datafiles.stems()
    for stem in ("catalog", "catalog-gguf", "benchmarks", "machine-prices", "speed-reference", "plan-limits",
                 "delegation-evidence", "long-context-terms"):
        assert datafiles.latest(stem) is not None, stem


def test_no_code_names_a_dated_data_file():
    """Code asks datafiles.latest for a stem; a date written into code would keep reading an old file after a refresh."""
    dated = re.compile(r"\b(?:" + "|".join(map(re.escape, datafiles.stems())) + r")-\d{4}-\d{2}-\d{2}\.json")
    found = [f"{p.relative_to(ROOT)}:{i}" for folder in ("onism", "bench") for p in (ROOT / folder).rglob("*.py")
             for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if dated.search(line)]
    assert found == []
