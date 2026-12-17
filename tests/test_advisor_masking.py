"""Credential-like text is masked for the offline analysis, so a conversation is not cut off after it (invented values only)."""
import json

from onism import advisor, advisor_hardware as hw, advisor_report, advisor_sources, advisor_validate, sensitive, sessions
from tests.test_advisor import GPU

KEY = "gh" + "p_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0eF3hJ6"   # invented, in a code host token's shape
SID = "6f1c2d3e-0000-4000-8000-0000000000ee"


def _row(kind, uuid, parent, text, ts, msg=None):
    row = dict(sessionId=SID, isSidechain=False, type=kind, uuid=uuid, parentUuid=parent, timestamp=f"2026-12-01T00:00:{ts:02d}.000Z",
               message=dict(role=kind, content=text))
    if kind == "assistant":
        row["message"].update(id=msg, model="model-omega", content=[dict(type="text", text=text)],
                              usage={"input_tokens": 10, "output_tokens": 5})
    return row


def conversation(tmp_path):
    """The secret is pasted in the first user turn; three later turns follow it."""
    rows = [_row("user", "u1", None, f"Use the token {KEY} to clone the repo and summarize the README", 0),
            _row("assistant", "a1", "u1", "Cloned. Here is the summary.", 1, "m1"),
            _row("user", "u2", "a1", "Now translate the summary into plain English", 2),
            _row("assistant", "a2", "u2", "Done, it is translated.", 3, "m2"),
            _row("user", "u3", "a2", "Classify the README sections", 4),
            _row("assistant", "a3", "u3", "Three sections: setup, usage, license.", 5, "m3")]
    folder = tmp_path / "projects" / "-work-app"
    folder.mkdir(parents=True)
    path = folder / f"{SID}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _all_text(call):
    return "\n".join([call.system, call.prompt, call.output, *(t for _, t in call.messages)])


def test_every_turn_after_a_pasted_credential_is_analyzed_without_it(tmp_path):
    calls, stats = advisor_sources.read([conversation(tmp_path)])
    assert len(calls) == 3 and stats["masked_requests"] == 3
    assert "credentials" not in stats and "excluded_usage" not in stats
    assert all(c.masked for c in calls)
    for call in calls:
        assert KEY not in _all_text(call) and KEY[4:20] not in _all_text(call)
        assert not sensitive.find_secrets(_all_text(call))
    assert sensitive.MASK in calls[0].prompt and "clone the repo" in calls[0].prompt


def test_the_plain_scan_still_leaves_the_later_turns_out(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_sources, "SCAN", sensitive.load_scan({"log": {}}))
    calls, stats = advisor_sources.read([conversation(tmp_path)])
    assert calls == [] and stats["credentials"] == 3


def test_a_replay_never_masks(tmp_path):
    """The replay path keeps its own scan, which only finds: a request with a secret is never sent, masked or not."""
    assert sensitive.load_scan({"log": {}}).masking is False and sessions.AutoOptions.__dataclass_fields__["scan"].default.masking is False


def test_check_quality_never_picks_a_masked_request(tmp_path):
    calls, _ = advisor_sources.read([conversation(tmp_path)])
    row = dict(sensitive=False, tool_context=False)
    assert not any(advisor_validate._eligible(c, row, 10**6) for c in calls)
    from dataclasses import replace
    assert advisor_validate._eligible(replace(calls[0], masked=False), row, 10**6)


def test_the_report_says_how_many_requests_were_masked_and_never_shows_the_text(tmp_path):
    calls, stats = advisor_sources.read([conversation(tmp_path)])
    report = advisor.build(calls, stats, dict(metered=True), dict(GPU, manual=True), hw.MODELS)
    data = json.dumps(advisor_report.for_json(report))
    assert '"masked_requests": 3' in data and KEY not in data and "clone the repo" not in data
    for text in (advisor_report.summary(report), advisor_report.markdown(report), advisor_report.markdown(report)):
        flat = " ".join(text.split())
        assert "3 requests had credential-like text masked" in flat
        assert KEY not in text and "clone the repo" not in text


def test_mask_replaces_only_the_value_of_a_named_secret():
    value = "Zq8" + "Lm2Xv7Rt4Kp9Wn3Hb6"
    text, kinds = sensitive.mask(f"export API_TOKEN={value}  # set before running")
    assert kinds == ["named secret"] and value not in text
    assert text == f"export API_TOKEN={sensitive.MASK}  # set before running"


def test_mask_removes_a_whole_private_key_block_and_a_block_without_an_end():
    begin, end = "-----BEGIN RSA " + "PRIVATE KEY-----", "-----END RSA " + "PRIVATE KEY-----"
    body = "MIIEowIBAAKCAQEAuZ3x\nq9Yb7Kd2Lm5Np8Rs1Tu4"
    text, kinds = sensitive.mask(f"before\n{begin}\n{body}\n{end}\nafter")
    assert kinds == ["private key"] and text == f"before\n{sensitive.MASK}\nafter"
    text, _ = sensitive.mask(f"before\n{begin}\n{body}")
    assert text == f"before\n{sensitive.MASK}" and "MIIE" not in text


def test_mask_leaves_placeholders_and_ordinary_text_alone():
    for text in ("password = changeme", "API_KEY=${API_KEY}", "token: <your token here>", "Fix the failing parser test"):
        assert sensitive.mask(text) == (text, [])


def test_masked_text_is_not_found_again_for_every_built_in_kind():
    samples = [KEY, "AKIA" + "ABCDEFGHIJKLMNOP", "xox" + "b-1234567890-abcdef", "s" + "k-" + "a1B2c3D4e5F6g7H8i9J0k1L2",
               "ey" + "JhbGciOiJIUzI1NiJ9.ey" + "JzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk",
               "https://user:" + "pa55W0rdXy" + "@" + "example.com/x", "Bearer " + "a1B2c3D4e5F6g7H8i9J0k1L2m3"]
    for sample in samples:
        assert sensitive.find_secrets(sample), sample
        masked, kinds = sensitive.mask(f"see {sample} here")
        assert kinds and not sensitive.find_secrets(masked) and sample not in masked
