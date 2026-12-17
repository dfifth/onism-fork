"""Reproducible personal histories. No paid services, inference or private data."""
import json
from pathlib import Path
import socket

import pytest

import fakeserver
from onism import advisor_sources, cli

HISTORY = Path(__file__).resolve().parents[1] / "examples" / "advisor"
LOW = dict(ram_gib=4, available_gib=1, vram_gib=0, disk_gib=10)
GPU = dict(ram_gib=32, available_gib=24, vram_gib=24, disk_gib=100)


def records(n, task="Extract totals", model="gpt-4o"):
    return [dict(id=str(i), prompt=f"{task} {i}", output="redacted-marker",
                 usage=dict(prompt_tokens=5000, completion_tokens=500), model=model)
            for i in range(n)]


def run(tmp_path, rows, profile, *extra):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(rows))
    settings = tmp_path / "profile.json"
    settings.write_text(json.dumps(profile))
    out = tmp_path / "reports"
    assert cli.main(["analyze", str(path), *extra, "--profile", str(settings), "--out", str(out)]) == 0
    for name in ("report.md", "report.json"):
        text = (out / name).read_text(encoding="utf-8")
        assert "redacted-marker" not in text and str(tmp_path) not in text
    r = json.loads((out / "report.json").read_text())
    assert r["answer"] and not {"strategy", "scenarios", "workflows", "recommendation"} & r.keys()
    return r


def verdicts(r):
    return {w["verdict"].split(" (")[0] for w in (r.get("own_or_frontier") or {}).get("workflows", [])}


def test_subscriber_offline(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network, inference or discovery")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(advisor_sources, "discover", forbidden)
    r = run(tmp_path, records(100), {"monthly": [20]})
    assert r["current"]["total"] == 20
    assert r["current"]["equivalent"] == pytest.approx(1.75)


def test_gpu_repetitive(tmp_path):
    r = run(tmp_path, records(2000), dict(GPU, local_monthly=1, metered=True))
    assert verdicts(r) and r["answer"] == r["own_or_frontier"]["summary"]


def test_student(tmp_path):
    r = run(tmp_path, records(20, "Translate"), dict(LOW, monthly=[0], local_monthly=1))
    assert r["current"]["total"] == 0 and verdicts(r)


def test_researcher_cloud_and_local(tmp_path):
    settings = tmp_path / "sources.json"
    with fakeserver.serve(lambda *args: (200, {"items": records(2, "Research", "gpt-5")})) as (base, seen):
        settings.write_text(json.dumps({"sources": [
            dict(name=source, type="http_json", url=base + "/" + source, method="GET",
                 records_path="items", pagination=dict(type="none"), timeout_seconds=5)
            for source in ("a", "b")]}))
        r = run(tmp_path, records(2, "Research"), dict(metered=True), "--cloud", "--settings", str(settings))
    assert len(seen) == 2 and r["stats"]["duplicates"] == 2
    assert r["models"] == {"gpt-4o": 2, "gpt-5": 2}


def test_mixed_coding_and_chat(tmp_path):
    more = tmp_path / "more.json"
    more.write_text(json.dumps(dict(id="extra", messages=[
        dict(role="user", content="Explain syntax"), dict(role="assistant", content="redacted-marker")])))
    r = run(tmp_path, records(2, "Debug"), dict(monthly=[20]), str(more))
    assert r["stats"]["requests"] == 3 and r["stats"]["estimated"] == 1


def test_overlap_keeps_distinct_ids(tmp_path):
    rows = records(3)
    rows[1]["prompt"] = rows[0]["prompt"]
    r = run(tmp_path, rows + rows[:2], dict(metered=True))
    assert r["stats"]["duplicates"] == 2 and r["stats"]["requests"] == 3


def test_options_of_the_old_engine_are_refused(tmp_path, capsys):
    for option in (dict(rental_monthly=50), dict(training=500), dict(private=True), dict(hosted_model="qwen/qwen3-coder")):
        settings = tmp_path / "profile.json"
        settings.write_text(json.dumps(dict(metered=True, **option)))
        path = tmp_path / "input.json"
        path.write_text(json.dumps(records(3)))
        assert cli.main(["analyze", str(path), "--profile", str(settings), "--out", str(tmp_path / f"o{len(option)}{next(iter(option))}")]) != 0
        assert "Unknown advisor option" in capsys.readouterr().err


def test_already_cheap(tmp_path):
    r = run(tmp_path, records(100, model="gpt-4o-mini"), dict(metered=True))
    assert verdicts(r)


def test_insufficient(tmp_path):
    r = run(tmp_path, [{"invalid": True}], {})
    assert r["answer"].startswith("No usable requests") and r["current"]["total"] is None


def test_plans_and_metered_use_add_up(tmp_path):
    r = run(tmp_path, records(100) + records(100, model="gpt-5"), dict(metered=True, monthly=[10, 5], annual=[60]))
    assert r["current"]["fixed"] == 20 and r["current"]["total"] == pytest.approx(20 + r["current"]["equivalent"])


def test_agent(tmp_path):
    r = run(tmp_path, [dict(messages=[
        dict(role="user", content="Run tests across the repo"),
        dict(role="assistant", content="Checking"),
        dict(role="user", content="Summarize"),
        dict(role="assistant", content="Done")])], {"monthly": [20]})
    assert r["tasks"]["multi_request_sessions"] == 1


def test_example_history(tmp_path):
    r = run(tmp_path, [json.loads(line) for line in (HISTORY / "history/requests.jsonl").read_text().splitlines()],
            json.loads((HISTORY / "profile.json").read_text()))
    assert r["current"]["total"] == pytest.approx(21.8) and r["current"]["equivalent"] == pytest.approx(1.8)
    assert verdicts(r)


@pytest.mark.parametrize("flags", [[], ["--details"], ["--next"], ["--details", "--next"], ["--explain-labels"]])
def test_terminal_only_by_default(tmp_path, monkeypatch, capsys, flags):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["analyze", str(HISTORY / "history"), *flags]) == 0
    text = capsys.readouterr().out
    assert ("ONISM  /  YOUR AI USAGE" if "--details" in flags else "WHAT ONISM SAYS") in text
    assert ("ONISM NEXT" in text) == ("--next" in flags)
    assert ("REQUEST LABELS" in text) == ("--explain-labels" in flags)
    assert "Reports written" not in text and not list(tmp_path.iterdir())


def test_empty_folder_next_does_not_read_an_old_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    old = tmp_path / "onism-report-old"
    old.mkdir()
    (old / "report.json").write_text(json.dumps({"answer": "old answer"}))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["analyze", str(empty), "--ask", "--next"]) == 0
    text = capsys.readouterr().out
    assert "old answer" not in text and "Add a history" in text
    assert set(tmp_path.iterdir()) == {old, empty} and not list(empty.iterdir())


def test_explicit_export_only(tmp_path):
    out = tmp_path / "private"
    assert cli.main(["analyze", str(HISTORY / "history"), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"report.md", "report.json"}
    r = json.loads((out / "report.json").read_text())
    assert r["stats"]["requests"] == 120
    assert r["current"]["total"] is None and r["current"]["equivalent"] == pytest.approx(1.8)


def test_cloud_rejects_command(tmp_path):
    path = tmp_path / "source.json"
    path.write_text(json.dumps(dict(sources=[dict(type="command", name="demo",
                         argv=["do-not-run"], format="jsonl", timeout_seconds=1)])))
    assert cli.main(["analyze", "--cloud", "--settings", str(path)]) != 0


def test_tool_schemas_are_never_reported(tmp_path):
    r = run(tmp_path, [dict(row, tools=[{"name": "redacted-marker"}]) for row in records(10)],
            dict(metered=True), "--explain-labels")
    assert r["tasks"]["requests"][0]["tool_context"]


def test_bounded_cloud_response(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(advisor_sources, "MAX_FILE", 40)
    path = tmp_path / "source.json"
    with fakeserver.serve(lambda *args: (200, records(8))) as (base, _):
        path.write_text(json.dumps(dict(sources=[dict(type="http_json", name="demo",
            url=base, method="GET", records_path="$", pagination=dict(type="none"), timeout_seconds=2)])))
        assert cli.main(["analyze", "--cloud", "--settings", str(path)]) != 0
    assert "Cloud import failed" in capsys.readouterr().err




def test_contract_cache_and_alias(tmp_path):
    model = "redacted-marker"
    usage = dict(prompt_tokens=5000, completion_tokens=100, cached_tokens=1500, cache_write_tokens=200)
    r = run(tmp_path, [dict(records(1, model=model)[0], usage=usage)], dict(metered=True,
            rates={model: dict(input=3, cached=.5, write=4, output=12)}))
    assert r["current"]["total"] == pytest.approx((3300*3+1500*.5+200*4+100*12)/1e6)
    assert r["models"] == {"Contract model 1": 1}


def test_tier_unknown_and_provider_alias(tmp_path):
    row = records(1, model="openai/gpt-5.4")[0]
    row["usage"]["prompt_tokens"] = 272000
    r = run(tmp_path, [row], {"metered": True})
    assert r["current"]["equivalent"] is None and r["models"] == {"gpt-5.4": 1}
