import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

import pytest

from onism import assess, cli, logs
from onism.errors import ConfigError

SAMPLE = Path(__file__).resolve().parents[1] / "examples/observations.json"




def test_cursor(monkeypatch):
    for k in ["PUBLIC", "SECRET"]:
        monkeypatch.setenv("LANGFUSE_"+k+"_KEY", "private")
    pages = [dict(data=[], meta={"cursor":"abc="}), dict(data=[{"id":"x"}], meta={})]
    with patch.object(assess.request, "build_opener") as opener:
        action = opener.return_value.open
        action.side_effect = [io.BytesIO(json.dumps(page).encode()) for page in pages]
        assert list(assess.fetch("https://example.org", "a", "b", 2, False)) == [{"id":"x"}]
        req = action.call_args.args[0]
        query = parse_qs(urlsplit(req.full_url).query)
        assert query["cursor"] == ["abc="]
        assert "io" not in query["fields"][0].split(",")
        assert "private" not in req.full_url
        assert req.get_header("Authorization").startswith("Basic ")
        action.side_effect = [io.BytesIO(json.dumps(pages[0]).encode())]
        with pytest.raises(ConfigError, match="Page limit"):
            list(assess.fetch("https://example.org", "a", "b", 1, True))


@pytest.mark.parametrize("origin", ["http://example.org", "https://x@y", "https://a/b", "https://x?y"])
def test_bad_host(origin):
    with pytest.raises(ConfigError):
        list(assess.fetch(origin, "", "", 1, False))


@pytest.mark.parametrize("rows", [[{"id":"a"}]*2, [{"id":"x","totalCost":-1}], []])
def test_invalid(rows):
    with pytest.raises(ConfigError):
        assess.summarize(rows, False)


def test_local(tmp_path):
    p = tmp_path / "source.jsonl"
    p.write_text('{"request_id":"req","model":"m","spend":0}\n')
    assert assess.summarize(assess.records(p,"litellm"), False)[0][0]["priced"] == 1
    attr = {"key":"gen_ai.request.model","value":{"stringValue":"small"}}
    span = {"attributes":[attr],"spanId":"s","traceId":"t","name":"extract"}
    p.write_text(json.dumps({"resourceSpans":[{"scopeSpans":[{"spans":[span]}]}]}))
    assert assess.summarize(assess.records(p,"otel"),False)[0][0]["model"] == "small"
