"""The leak checker must catch a leak and pass a clean report."""
import json

from bench.privacy import leak_check
from onism import cli


def test_checker_detects_planted_content_and_passes_real_reports(tmp_path):
    text = "Please summarize the confidential merger memo about Project Nightingale and the Basel office."
    hist = tmp_path / "h"
    hist.mkdir()
    (hist / "a.jsonl").write_text("".join(json.dumps(dict(id=str(i), prompt=text + f" item {i}", output="fine answer " * 10,
                                          model="gpt-4o", usage=dict(prompt_tokens=50, completion_tokens=20))) + "\n" for i in range(8)))
    out = tmp_path / "out"
    assert cli.main(["analyze", str(hist), "--out", str(out), "--monthly", "5"]) == 0
    clean = leak_check.check([hist], out)
    assert clean["windows_checked"] > 0 and clean["windows_found_in_reports"] == 0
    (out / "leak.txt").write_text(text)
    assert leak_check.check([hist], out)["windows_found_in_reports"] > 0


def test_text_that_ships_with_the_tool_is_not_a_leak(tmp_path):
    product = "No usable requests. Supply a supported conversation export, an application history folder or a ledger."
    assert product in leak_check.product_text()
    hist = tmp_path / "h"
    hist.mkdir()
    (hist / "a.jsonl").write_text("".join(json.dumps(dict(note=product + f" copy {i}")) + "\n" for i in range(5)))
    out = tmp_path / "out"
    out.mkdir()
    (out / "r.txt").write_text(product)
    result = leak_check.check([hist], out)
    assert result["windows_found_in_reports"] == 0
    secret = "Confidential merger memo about Project Nightingale and the Basel office, section 7."
    (hist / "b.jsonl").write_text(json.dumps(dict(note=secret)) + "\n")
    (out / "r.txt").write_text(secret)
    assert leak_check.check([hist], out)["windows_found_in_reports"] > 0
