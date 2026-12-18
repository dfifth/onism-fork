import json
from pathlib import Path
import socket

import pytest

from onism import advisor_exchange as exchange, cli
from onism.errors import ConfigError
from bench import publish

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/advisor"


def test_share_is_an_allow_list(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network"))
    assert cli.main(["demo", "--share"]) == 0
    text = capsys.readouterr().out
    assert "DEMO" in text and "split by task" in text and "100-999" in text and "How sure: clear" in text
    assert "$" not in text and "extraction" not in text and "qwen" not in text
    secret = "PRIVATE-NAME-304"
    exchange.share(dict(stats=dict(requests=632), answer=secret, own_or_frontier=dict(workflows=[
        dict(verdict="hybrid (" + secret + ")", workflow=secret, confidence=dict(level="close call", because=secret)),
        dict(verdict=secret, confidence=dict(level=secret, because=secret)), dict(verdict="frontier", confidence=dict(level="open"))])))
    text = capsys.readouterr().out
    assert "consider a helper" in text and secret not in text and "632" not in text
    assert "How sure: close call, open\n" in text                  # the fixed level names, in order; nothing else
    assert cli.main(["analyze", str(EXAMPLE / "history"), "--share"]) == 0
    text = capsys.readouterr().out
    assert "100-999" in text and "120" not in text and "gpt-" not in text
    assert not list(tmp_path.iterdir())


def test_share_ends_with_a_link_to_the_result_form_holding_only_the_lines_above(capsys):
    import re
    import urllib.parse
    assert cli.main(["demo", "--share"]) == 0
    lines = capsys.readouterr().out.splitlines()
    url = urllib.parse.urlsplit(lines[-1])
    assert (url.scheme, url.netloc, url.path) == ("https", "github.com", "/nmayp/onism/issues/new")
    query = urllib.parse.parse_qs(url.query, strict_parsing=True)
    assert set(query) == {"template", "summary"} and query["template"] == ["result.yml"]
    assert query["summary"] == ["\n".join(lines[:6])] and lines[0].startswith("DEMO")
    form = (Path(__file__).resolve().parents[1] / ".github/ISSUE_TEMPLATE" / query["template"][0]).read_text(encoding="utf-8")
    assert re.search(r"- type: textarea\n    id: summary\n", form)


@pytest.mark.parametrize("flag", ["--ask", "--details", "--next", "--cloud", "--explain-labels", "--list-sources"])
def test_share_never_mixes_private_output(flag, capsys):
    assert cli.main(["analyze", "--share", flag]) != 0
    assert not capsys.readouterr().out


def test_companions_are_read_only_context(tmp_path, capsys):
    cost, fit = tmp_path / "daily.json", tmp_path / "models.json"
    cost.write_text(json.dumps({"daily": [{"date": "2026-02-13", "totalCost": 1.25},
                                          {"date": "2026-02-14", "totalCost": None}], "key": "PRIVATE"}))
    fit.write_text(json.dumps({"models": [{"name": "PRIVATE", "fit_level": "perfect"}]}))
    args = ["analyze", str(EXAMPLE / "history"), "--profile", str(EXAMPLE / "profile.json")]
    outputs = []
    for name, flags in [("before", []), ("after", ["--ccusage", str(cost), "--llmfit", str(fit)])]:
        assert cli.main(args + flags + ["--out", str(tmp_path / name)]) == 0
        outputs.append((tmp_path / name / "report.json").read_bytes())
    text = capsys.readouterr().out
    assert "PRIVATE" not in text and "$1.2500" in text and "1 of 2 rows priced" in text
    assert "0 exact candidate matches" in text and outputs[0] == outputs[1]
    matches = exchange.fit_summary(exchange.fits(fit), {"own_or_frontier": {"workflows": [
        {"parts": [{"owned_candidate": "Private"}]}]}})
    assert "1 exact candidate matches" in matches and "perfect" in matches


@pytest.mark.parametrize("daily", [None, [], [None], [{"date": "bad"}], [{"date": "2026-01-01"}]*2,
                                    [{"date": "2026-01-01", "totalCost": -1}],
                                    [{"date": "2026-01-01", "totalCost": True}]])
def test_bad_exports(tmp_path, daily):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"daily": daily, "models": [{"name": "m", "fit_level": "unknown"}]}))
    for fn in (exchange.ccusage, exchange.fits):
        with pytest.raises(ConfigError):
            fn(path)


def test_published_results():
    data = publish.build()
    assert data == json.loads(publish.OUT.read_text())
    assert [r["verdict"] for r in data["demo"]] == ["split", "frontier"]
    assert all(0 <= row[k] <= 1 for pair in data["pairs"] for row in pair["rows"] for k in ("a", "b"))
