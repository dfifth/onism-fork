"""User-facing honesty labels: real-data checks and hardware detector status."""
import json
import shutil
from pathlib import Path

from onism import advisor, advisor_coverage, advisor_hardware as hw, advisor_sources, cli
from tests.test_advisor import GPU, records

ROOT = Path(__file__).resolve().parents[1]


def build(tmp_path, machine, rows=None, profile=None):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(rows or records(30)))
    calls, stats = advisor_sources.read([path])
    return advisor.build(calls, stats, profile or dict(metered=True, days=1), machine, hw.MODELS)


def test_report_names_readers_without_real_data_validation(tmp_path):
    home = tmp_path / "src"
    shutil.copytree(ROOT / "examples" / "advisor" / "sources", home)
    out = tmp_path / "out"
    assert cli.main(["analyze", str(home), "--out", str(out)]) == 0
    cov = json.loads((out / "report.json").read_text())["stats"]["coverage"]
    status = cov["real_data_validation"]
    assert status["gemini-takeout"] == advisor_coverage.UNTESTED
    assert status["continue"] == advisor_coverage.SMALL
    text = (out / "report.md").read_text()
    assert "Reader checked against few or no real files" in text and "gemini-takeout (untested on real data)" in text
    assert "Real-data check" in text


def test_every_known_adapter_has_a_real_data_status():
    assert set(advisor_coverage.ADAPTERS) <= set(advisor_coverage.REAL_DATA)


def test_hardware_notes_mark_unverified_detectors_and_show_manual_entry(tmp_path):
    windows = dict(os="Windows", ram_gib=32, available_gib=20, vram_gib=8, disk_gib=100,
                   gpus=[dict(vendor="AMD", name="x", vram_gib=8)])
    notes = build(tmp_path, windows)["hardware_notes"]
    assert any("unverified on real Windows hardware" in n for n in notes)
    assert any("GPU detection for amd is unverified" in n for n in notes)
    assert any("ram_gib" in n and "machine" in n for n in notes)
    manual = build(tmp_path, dict(GPU, manual=True))["hardware_notes"]
    assert manual[0].startswith("Hardware was entered by hand") and any("override" in n for n in manual)
