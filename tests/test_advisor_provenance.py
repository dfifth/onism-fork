"""Cloud calls are listed by origin and count; no key, token, path or query string reaches any output."""
import json

from onism import advisor_report, cli
from tests import fakeserver
from tests.test_advisor import records

KEY, TOKEN, PATH = "sk-test-KEYVALUE-12345", "PARAMTOKEN789", "private-team-folder"


def test_origins_counts_and_provenance_are_reported_without_secrets(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ONISM_TEST_KEY", KEY)
    local = tmp_path / "local.json"
    local.write_text(json.dumps(records(3, "Debug")))
    out = tmp_path / "reports"
    with fakeserver.serve(lambda *args: (200, {"items": records(2, "Research", "gpt-5")})) as (base, seen):
        settings = tmp_path / "sources.json"
        settings.write_text(json.dumps({"sources": [dict(
            name="team", type="http_json", url=f"{base}/{PATH}/export", method="GET", records_path="items",
            headers={"Authorization": "Bearer ${ENV:ONISM_TEST_KEY}"}, params={"token": TOKEN},
            pagination=dict(type="none"), timeout_seconds=5)]}))
        assert cli.main(["analyze", str(local), "--cloud", "--settings", str(settings), "--out", str(out), "--non-interactive"]) == 0
    assert len(seen) == 1
    shown = capsys.readouterr().out
    report = json.loads((out / "report.json").read_text())
    prov = report["provenance"]
    src, = prov["authorized_http_sources"]
    assert src == dict(source="team", origin=base, requests=1, records_returned=2, content_fetched=True, calls_analyzed=2)
    assert prov["requests_from_files"] == 3 and prov["requests_from_authorized_api"] == 2
    texts = {"terminal": shown, "json": (out / "report.json").read_text(), "md": (out / "report.md").read_text(),
             "html": (out / "report.md").read_text(), "summary": advisor_report.summary(report)}
    for name, text in texts.items():
        for secret in (KEY, TOKEN, PATH, "ONISM_TEST_KEY", "Bearer"):
            assert secret not in text, (name, secret)
    assert base in texts["terminal"] and "Authorized API calls" in texts["md"] and "Authorized API calls" in texts["html"]
    assert "HTTP requests made" in texts["md"]


def test_files_only_runs_list_no_authorized_sources(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(records(3)))
    out = tmp_path / "o"
    assert cli.main(["analyze", str(path), "--out", str(out), "--non-interactive"]) == 0
    prov = json.loads((out / "report.json").read_text())["provenance"]
    assert prov["authorized_http_sources"] == [] and prov["requests_from_authorized_api"] == 0 and prov["requests_from_files"] == 3
