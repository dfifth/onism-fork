"""Regression tests for shapes that real public histories exposed. Every fixture here is a minimal synthetic reduction
written for the test: it keeps the structure that failed and contains no text from any real session."""
import json
from pathlib import Path

from onism import advisor_sources
from onism.advisor_sources import read

FIX = Path(__file__).resolve().parent.parent / "examples/advisor/sources"


def jl(path, *rows, raw=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "".join(raw), encoding="utf-8")
    return path


def user(i, parent, text, sid="s1", ts="2026-01-01T00:00:00Z"):
    return dict(type="user", uuid=i, parentUuid=parent, sessionId=sid, timestamp=ts, message=dict(role="user", content=text))


def assistant(i, parent, text, mid, sid="s1", tokens=(10, 5), ts="2026-01-01T00:00:01Z"):
    return dict(type="assistant", uuid=i, parentUuid=parent, sessionId=sid, timestamp=ts,
                message=dict(role="assistant", id=mid, model="m-1", content=[dict(type="text", text=text)],
                             usage=dict(input_tokens=tokens[0], output_tokens=tokens[1])))


# ---- lines -------------------------------------------------------------------------------------------------------

def test_a_cut_off_record_followed_by_a_whole_one_on_the_same_line_keeps_the_whole_record(tmp_path):
    whole = json.dumps(assistant("a1", "u1", "answer", "msg_aaaaaaaa1"))
    broken = '{"parentUuid":"x","type":"m' + whole  # two writers appended to one file
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps(user("u1", None, "question")) + "\n" + broken + "\n", encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and calls[0].output == "answer"
    assert stats["malformed"] == 1  # the lost fragment is still counted


def test_a_line_without_any_whole_record_is_malformed_and_nothing_is_invented(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps(user("u1", None, "q")) + "\n" + '{"a": {"b": ' * 50 + "\n", encoding="utf-8")
    calls, stats = read([f])
    assert calls == [] and stats["malformed"] == 1


def test_an_unreadable_or_redacted_timestamp_does_not_discard_the_file(tmp_path):
    rows = [user("u1", None, "q", ts="<REDACTED:date_time>650Z"), assistant("a1", "u1", "a", "msg_bbbbbbbb1", ts="not a time")]
    calls, stats = read([jl(tmp_path / "s.jsonl", *rows)])
    assert len(calls) == 1 and calls[0].timestamp is None and not stats.get("malformed")


# ---- limits ------------------------------------------------------------------------------------------------------

def test_a_long_session_is_cut_at_the_message_limit_instead_of_being_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_sources, "MAX_TURNS", 20)
    rows, parent = [], None
    for n in range(30):
        rows.append(user(f"u{n}", parent, f"question {n}"))
        rows.append(assistant(f"a{n}", f"u{n}", f"answer {n}", f"msg_cccccccc{n:02d}"))
        parent = f"a{n}"
    calls, stats = read([jl(tmp_path / "long.jsonl", *rows)])
    assert stats["truncated_sessions"] == 1 and stats.get("oversized_sessions", 0) == 0
    assert len(calls) == 10  # the first 20 messages: ten exact calls, the rest is reported
    assert {"code": "truncated_sessions"}.items() <= stats["coverage"]["excluded"][0].items()


def test_many_calls_of_one_session_do_not_exhaust_the_shared_byte_budget(tmp_path, monkeypatch):
    # Each call carries the whole earlier history. Charging that history again per call used up the budget on a few long
    # real sessions; charging each call for its own text keeps the budget linear in the size of the file.
    rows, parent, big = [], None, "x" * 5000
    for n in range(60):
        rows.append(user(f"u{n}", parent, big + str(n)))
        rows.append(assistant(f"a{n}", f"u{n}", big + "a", f"msg_dddddddd{n:02d}"))
        parent = f"a{n}"
    monkeypatch.setattr(advisor_sources, "MAX_TOTAL", 4_000_000)  # a quadratic charge would need about 18 MB here
    calls, stats = read([jl(tmp_path / "s.jsonl", *rows)])
    assert len(calls) == 60 and not stats.get("limit_reached")


def test_the_retained_context_is_bounded(tmp_path, monkeypatch):
    rows, parent = [], None
    for n in range(40):
        rows.append(user(f"u{n}", parent, "y" * 2000))
        rows.append(assistant(f"a{n}", f"u{n}", "ok", f"msg_eeeeeeee{n:02d}"))
        parent = f"a{n}"
    monkeypatch.setattr(advisor_sources, "MAX_RETAINED", 200_000)
    calls, stats = read([jl(tmp_path / "s.jsonl", *rows)])
    assert 0 < len(calls) < 40 and stats["limit_reached"] >= 1


# ---- rollouts ----------------------------------------------------------------------------------------------------

def rollout(*items):
    meta = [dict(timestamp="2026-01-01T00:00:00Z", type="session_meta", payload=dict(id="r1")),
            dict(timestamp="2026-01-01T00:00:00Z", type="turn_context", payload=dict(model="gpt-x"))]
    return meta + [dict(timestamp="2026-01-01T00:00:0%dZ" % (n % 10), **item) for n, item in enumerate(items)]


def item(kind, **payload):
    return dict(type="response_item", payload=dict(type=kind, **payload))


def tokens(inp, out, cached=0):
    return dict(type="event_msg", payload=dict(type="token_count", info=dict(
        last_token_usage=dict(input_tokens=inp, cached_input_tokens=cached, output_tokens=out))))


def msg(role, text):
    return item("message", role=role, content=[dict(type="input_text" if role == "user" else "output_text", text=text)])


def test_rollout_items_of_one_response_are_one_call_with_the_following_token_count(tmp_path):
    rows = rollout(msg("user", "do it"),
                   msg("assistant", "working"),                                            # commentary
                   item("reasoning", summary=[]),                                          # hidden
                   item("function_call", name="shell", arguments='{"cmd":"ls"}', call_id="c1"),
                   tokens(100, 20, 40),
                   item("function_call_output", call_id="c1", output="file.txt"),
                   item("custom_tool_call", name="apply_patch", input="*** patch", call_id="c2"),
                   tokens(150, 10, 100),
                   item("custom_tool_call_output", call_id="c2", output='{"ok":true}'),
                   msg("assistant", "done"),
                   tokens(180, 5, 150))
    calls, stats = read([jl(tmp_path / "rollout-1.jsonl", *rows)])
    assert len(calls) == 3 and stats["estimated"] == 0 and not stats.get("unsupported")
    assert [(c.input_tokens, c.output_tokens, c.cached_tokens) for c in calls] == [(100, 20, 40), (150, 10, 100), (180, 5, 150)]
    assert "working" in calls[0].output and "shell" in calls[0].output  # the commentary and the tool call are one answer
    assert "apply_patch" in calls[1].output and "[tool result]" in calls[2].messages[-1][1]


def test_rollout_with_empty_token_info_is_estimated_not_dropped(tmp_path):
    rows = rollout(msg("user", "q"), msg("assistant", "a"), dict(type="event_msg", payload=dict(type="token_count", info={})))
    calls, stats = read([jl(tmp_path / "rollout-2.jsonl", *rows)])
    assert len(calls) == 1 and stats["estimated"] == 1


# ---- OpenCode ----------------------------------------------------------------------------------------------------

def test_opencode_steps_after_a_tool_result_are_requests_of_their_own(tmp_path):
    def step(mid, parts, tin):
        return dict(info=dict(id=mid, role="assistant", modelID="m-1", time=dict(created=1_700_000_000_000),
                              tokens=dict(input=tin, output=7, reasoning=0, cache=dict(read=0, write=0))), parts=parts)
    tool = dict(type="tool", tool="bash", state=dict(status="completed", input=dict(command="ls"), output="a.txt"))
    export = dict(info=dict(id="ses_1"), messages=[
        dict(info=dict(id="msg_u", role="user", time=dict(created=1_700_000_000_000)), parts=[dict(type="text", text="list")]),
        step("msg_a1", [dict(type="step-start"), dict(type="reasoning", text="..."), tool, dict(type="step-finish")], 50),
        step("msg_a2", [dict(type="step-start"), tool, dict(type="step-finish")], 90),
        step("msg_a3", [dict(type="step-start"), dict(type="text", text="there is a.txt"), dict(type="step-finish")], 120)])
    f = tmp_path / "ses_1.json"
    f.write_text(json.dumps(export), encoding="utf-8")
    calls, stats = read([f])
    assert [c.input_tokens for c in calls] == [50, 90, 120] and not stats.get("unsupported")


# ---- other coding agents -----------------------------------------------------------------------------------------

def test_pi_sessions_tool_calls_results_usage_and_errors(tmp_path):
    def entry(i, parent, role, content, **extra):
        return dict(type="message", id=i, parentId=parent, timestamp="2026-01-01T00:00:00.000Z",
                    message=dict(role=role, content=content, **extra))
    usage = dict(input=30, output=9, cacheRead=100, cacheWrite=0, totalTokens=139)
    rows = [dict(type="session", version=3, id="p1", timestamp="2026-01-01T00:00:00.000Z", cwd="/work"),
            dict(type="model_change", id="m0", parentId=None, provider="x", modelId="m-1"),
            entry("e1", "m0", "user", [dict(type="text", text="read the file")]),
            entry("e2", "e1", "assistant", [dict(type="thinking", thinking="hmm"),
                                            dict(type="toolCall", id="t1", name="read", arguments=dict(path="a"))],
                  model="m-1", usage=usage, stopReason="toolUse"),
            entry("e3", "e2", "toolResult", [dict(type="text", text="contents")], toolCallId="t1", toolName="read"),
            entry("e4", "e3", "assistant", [dict(type="text", text="it says hi")], model="m-1",
                  usage=dict(input=5, output=4, cacheRead=140, cacheWrite=0), stopReason="stop"),
            entry("e5", "e4", "assistant", [], model="m-1", usage=dict(input=0, output=0), stopReason="error")]
    calls, stats = read([jl(tmp_path / "2026_p1.jsonl", *rows)])
    assert len(calls) == 2 and stats["estimated"] == 0 and stats["adapters"] == {"pi": 2}
    assert (calls[0].input_tokens, calls[0].cached_tokens, calls[0].output_tokens) == (130, 100, 9)
    assert stats["failed_requests"] == 1
    assert stats["coverage"]["adapter_evidence"] == {"pi": "implementation"}


def test_transcript_records_with_the_role_beside_the_message(tmp_path):
    rows = [dict(role="user", message=dict(content=[dict(type="text", text="question")])),
            dict(role="assistant", message=dict(content=[dict(type="text", text="answer")]))]
    calls, _ = read([jl(tmp_path / "t.jsonl", *rows)])
    assert len(calls) == 1 and calls[0].output == "answer"


# ---- conversation datasets and API logs --------------------------------------------------------------------------

def test_wildchat_style_rows(tmp_path):
    row = dict(conversation_hash="h1", model="gpt-x", timestamp="2023-04-09 14:33:01+00:00", language="English",
               conversation=[dict(role="user", content="q1", timestamp=None), dict(role="assistant", content="a1", timestamp=None),
                             dict(role="user", content="q2", timestamp=None), dict(role="assistant", content="a2", timestamp=None)])
    calls, stats = read([jl(tmp_path / "w.jsonl", row)])
    assert len(calls) == 2 and calls[0].model == "gpt-x" and calls[0].timestamp is not None
    assert stats["adapters"] == {"conversation-log": 2} and stats["estimated"] == 2


def test_sharegpt_style_rows_and_conversations_that_start_with_an_answer(tmp_path):
    ok = dict(id="g1", conversations=[dict(**{"from": "human"}, value="q"), dict(**{"from": "gpt"}, value="a")])
    split = dict(id="g2", conversations=[dict(**{"from": "gpt"}, value="a"), dict(**{"from": "human"}, value="q")])
    f = tmp_path / "sg.json"
    f.write_text(json.dumps([ok, split]), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and stats["unsupported"] == 1


def test_chat_logs_with_developer_and_tool_messages(tmp_path):
    row = dict(id="chatcmpl-abcdefgh1", model="gpt-x", usage=dict(prompt_tokens=30, completion_tokens=4),
               messages=[dict(role="developer", content="be brief"), dict(role="user", content="list"),
                         dict(role="assistant", content=None,
                              tool_calls=[dict(id="c1", type="function", function=dict(name="ls", arguments='{"p":"."}'))]),
                         dict(role="tool", tool_call_id="c1", content="a.txt"), dict(role="user", content="more")],
               choices=[dict(message=dict(role="assistant", content="done"))])
    calls, stats = read([jl(tmp_path / "log.jsonl", row)])
    assert len(calls) == 1 and not stats.get("malformed") and not stats.get("unsupported")
    assert calls[0].messages[0] == ("system", "be brief")
    assert ("assistant", '[tool call] ls {"p":"."}') in calls[0].messages and ("user", "[tool result] a.txt") in calls[0].messages


def span(model="m-1", resp="r1", start="2026-01-01T00:00:00+00:00", end="2026-01-01T00:00:02+00:00", **attrs):
    base = {"gen_ai.operation.name": "chat", "gen_ai.request.model": model, "gen_ai.usage.input_tokens": 40,
            "gen_ai.usage.output_tokens": 6, "gen_ai.response.id": resp,
            "gen_ai.input.messages": json.dumps([dict(role="developer", parts=[dict(type="text", content="rules")]),
                                                 dict(role="user", parts=[dict(type="text", content="hi")]),
                                                 dict(role="assistant", parts=[dict(type="tool_call", id="c", name="f", arguments={"a": 1})]),
                                                 dict(role="tool", parts=[dict(type="tool_call_response", id="c", response="r")])]),
            "gen_ai.output.messages": json.dumps([dict(role="assistant", parts=[dict(type="text", content="hello")])])}
    return dict(span_id="s" + resp, trace_id="t1", start_time=start, end_time=end, status=dict(code=1),
                attributes=dict(base, **attrs), resource_attributes={})


def test_opentelemetry_genai_spans_in_a_trace_row(tmp_path):
    row = dict(session_id="sess", spans=[span(resp="r1"), span(resp="r2", **{"gen_ai.usage.output_tokens": 9})])
    calls, stats = read([jl(tmp_path / "trace.jsonl", row)])
    assert len(calls) == 2 and stats["adapters"] == {"otel": 2} and stats["estimated"] == 0
    assert calls[0].input_tokens == 40 and calls[1].output_tokens == 9 and calls[0].output == "hello"
    assert calls[0].messages[0] == ("system", "rules")
    assert any(t.startswith("[tool result]") for _, t in calls[0].messages)
    assert stats["observations"]["latency_samples"] == 2


def test_opentelemetry_json_export_with_attribute_lists_and_error_status(tmp_path):
    def attrs(d):
        return [dict(key=k, value=dict(intValue=str(v)) if isinstance(v, int) else dict(stringValue=v)) for k, v in d.items()]
    ok = span(resp="r1")["attributes"]
    export = dict(resourceSpans=[dict(resource=dict(attributes=attrs({"service.name": "app", "user.id": "u-1"})), scopeSpans=[dict(spans=[
        dict(spanId="a", traceId="t", startTimeUnixNano=str(1_700_000_000 * 10**9), endTimeUnixNano=str(1_700_000_002 * 10**9),
             attributes=attrs({k: v for k, v in ok.items()}), status=dict(code=1)),
        dict(spanId="b", traceId="t", startTimeUnixNano=str(1_700_000_000 * 10**9), endTimeUnixNano=str(1_700_000_001 * 10**9),
             attributes=attrs(dict(ok, **{"gen_ai.response.id": "r9"})), status=dict(code=2))])])])
    f = tmp_path / "otlp.json"
    f.write_text(json.dumps(export), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and stats["failed_requests"] == 1
    assert stats["coverage"]["attribution"]["user"] == dict(distinct=1, calls_per_identifier=[1], calls=1)


def test_spans_without_messages_are_not_invented_into_calls(tmp_path):
    bare = span()
    bare["attributes"] = {k: v for k, v in bare["attributes"].items() if not k.startswith("gen_ai.input") and not k.startswith("gen_ai.output")}
    calls, _ = read([jl(tmp_path / "t.jsonl", dict(session_id="s", spans=[bare]))])
    assert calls == []


# ---- accounts ----------------------------------------------------------------------------------------------------

def test_attribution_counts_calls_per_identifier_and_stores_no_identifier(tmp_path):
    def row(i, **who):
        return dict(id=f"chatcmpl-aaaaaaa{i}", model="gpt-x", messages=[dict(role="user", content=f"q{i}")],
                    choices=[dict(message=dict(role="assistant", content="a"))], **who)
    rows = [row(1, organization_id="org-A", user="u1"), row(2, organization_id="org-A", user="u2"),
            row(3, organization_id="org-B", user="u1"), row(4), dict(row(5), metadata=dict(account_id="acct-9"))]
    calls, stats = read([jl(tmp_path / "log.jsonl", *rows)])
    cov = stats["coverage"]["attribution"]
    assert cov["organization"] == dict(distinct=2, calls_per_identifier=[2, 1], calls=3)
    assert cov["user"]["distinct"] == 2 and cov["account"]["distinct"] == 1 and cov["calls_without_identifier"] == 1
    text = json.dumps(stats["coverage"])
    assert not any(token in text for token in ("org-A", "org-B", "acct-9", "u1", "u2"))


def test_assistant_export_accounts_are_counted_per_account(tmp_path):
    def conversation(uid, account):
        m = lambda n, parent, sender, text: dict(uuid=f"{uid}-{n}", parent_message_uuid=parent, sender=sender,
                                                 created_at="2026-01-01T00:00:00Z",
                                                 content=[dict(type="text", text=text)], text=text)
        return dict(uuid=uid, account=dict(uuid=account), chat_messages=[
            m(1, "00000000-0000-4000-8000-000000000000", "human", "q"), m(2, f"{uid}-1", "assistant", "a")])
    f = tmp_path / "conversations.json"
    f.write_text(json.dumps([conversation("c1", "acct-1"), conversation("c2", "acct-1"), conversation("c3", "acct-2")]), encoding="utf-8")
    _, stats = read([f])
    cov = stats["coverage"]
    assert cov["ambiguity"]["multiple_accounts_possible"] is True
    assert cov["attribution"]["account"] == dict(distinct=2, calls_per_identifier=[2, 1], calls=3)


# ---- Aider history (real public repositories) ---------------------------------------------------------------------

def test_an_aider_launch_without_any_chat_is_an_empty_session_not_a_malformed_record(tmp_path):
    # Aider writes a header at every launch, and a launch that is closed at once leaves only notices.
    f = tmp_path / ".aider.chat.history.md"
    f.write_text("\n# aider chat started at 2026-01-01 10:00:00\n\n> Aider v0.1\n> Model: m-1\n\n"
                 "# aider chat started at 2026-01-01 11:00:00\n\n#### question\n\nanswer\n", encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and not stats.get("malformed") and not stats.get("unsupported")
    assert stats["incomplete_sessions"] == 1


def test_text_after_a_launch_command_with_a_newline_in_it_is_not_taken_as_a_reply(tmp_path):
    # A command line that holds a newline (a long --message) is echoed with the notice prefix on its first line only.
    f = tmp_path / ".aider.chat.history.md"
    f.write_text("# aider chat started at 2026-01-01 10:00:00\n\n> aider --yes --message first line\n\nsecond line of the argument\n"
                 "- a list item of the argument\n> Model: m-1\n\n#### do the task\n\nthe reply\n", encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and calls[0].output == "the reply" and not stats.get("unsupported")
    assert "second line" not in calls[0].output


# ---- Copilot Chat exports (real public repositories) --------------------------------------------------------------

def test_a_copilot_chat_export_without_session_id_or_version_is_read(tmp_path):
    # "Chat: Export Session" writes the serialized chat without sessionId and version, and names the model only in
    # result.details. The oldest files keep the message and the reply as plain strings.
    export = dict(requesterUsername="u", responderUsername="GitHub Copilot", requests=[
        dict(message=dict(text="first question", parts=[]), isCanceled=False,
             response=[dict(value="first "), dict(kind="inlineReference", inlineReference=dict(name="x")), dict(value="answer")],
             result=dict(details="Model A • 1x", timings=dict(totalElapsed=5))),
        dict(message="old question", response="old answer", isCanceled=False)])
    f = tmp_path / "chat.json"
    f.write_text(json.dumps(export), encoding="utf-8")
    calls, stats = read([f])
    assert [c.output for c in calls] == ["first answer", "old answer"]
    assert calls[0].model == "Model A" and stats["adapters"] == {"copilot-chat": 2}


def test_a_chat_session_file_without_any_request_is_an_empty_session_not_a_malformed_file(tmp_path):
    f = tmp_path / "empty.json"
    f.write_text(json.dumps(dict(version=3, sessionId="s", requesterUsername="u", responderUsername="r", requests=[])), encoding="utf-8")
    calls, stats = read([f])
    assert calls == [] and not stats.get("malformed") and stats["incomplete_sessions"] == 1


def test_a_worktree_folder_named_like_the_coding_agent_home_does_not_relabel_a_source(tmp_path):
    folder = tmp_path / (".cla" + "ude") / "worktrees" / "w1"
    folder.mkdir(parents=True)
    f = folder / ".aider.chat.history.md"
    f.write_text("# aider chat started at 2026-01-01 10:00:00\n\n#### q\n\na\n", encoding="utf-8")
    _, stats = read([f])
    assert stats["coverage"]["analyzed"] == {"aider": 1}


# ---- MLflow traces (real public repositories) ---------------------------------------------------------------------

def _chat_span(sid, output, usage=True):
    attrs = {"mlflow.spanType": json.dumps("CHAT_MODEL"), "mlflow.llm.model": json.dumps("m-1"),
             "mlflow.spanInputs": json.dumps(dict(messages=[dict(role="user", content="question")])),
             "mlflow.spanOutputs": json.dumps(output)}
    if usage:
        attrs["mlflow.chat.tokenUsage"] = json.dumps(dict(input_tokens=11, output_tokens=7, total_tokens=18))
    return dict(span_id=sid, trace_id="tr-1", name="s", attributes=attrs, status=dict(code="STATUS_CODE_OK"),
                start_time_unix_nano=1_700_000_000_000_000_000, end_time_unix_nano=1_700_000_001_000_000_000)


def test_the_trace_file_of_the_mlflow_file_store_has_its_spans_at_the_top_level(tmp_path):
    answer = dict(choices=[dict(message=dict(role="assistant", content="the answer"))])
    f = tmp_path / "traces.json"
    f.write_text(json.dumps(dict(spans=[_chat_span("a", answer)])), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and calls[0].output == "the answer" and (calls[0].input_tokens, calls[0].output_tokens) == (11, 7)
    assert stats["adapters"] == {"mlflow": 1} and not stats["estimated"]


def test_an_mlflow_chat_span_that_only_calls_a_tool_is_a_request_with_the_call_as_its_answer(tmp_path):
    answer = dict(choices=[dict(message=dict(role="assistant", content=None, tool_calls=[
        dict(id="c1", type="function", function=dict(name="lookup", arguments='{"q": "x"}'))]))])
    f = tmp_path / "trace.json"
    f.write_text(json.dumps(dict(info=dict(trace_id="tr-2"), data=dict(spans=[_chat_span("b", answer)]))), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and "lookup" in calls[0].output and not stats.get("malformed")


# ---- editor agent transcripts (real public repositories) -----------------------------------------------------------

def test_editor_transcript_tool_calls_without_results_are_separate_requests_and_the_gap_is_counted(tmp_path):
    rows = [dict(role="user", message=dict(content=[dict(type="text", text="do the task")])),
            dict(role="assistant", message=dict(content=[dict(type="text", text="step one"), dict(type="tool_use", name="read", input={})])),
            dict(role="assistant", message=dict(content=[dict(type="tool_use", name="edit", input={})])),
            dict(role="assistant", message=dict(content=[dict(type="text", text="all done")])),
            dict(role="assistant", message=dict(content=[dict(type="text", text="a text-only step with no recorded call")]))]
    f = jl(tmp_path / "agent-transcripts" / "s" / "s.jsonl", *rows)
    calls, stats = read([f])
    assert len(calls) == 4 and not stats.get("unsupported")
    assert all(c.tokens_estimated for c in calls) and "not recorded" in calls[2].messages[-1][1]
    assert stats["coverage"]["ambiguity"]["omitted_tool_results"] == 3


# ---- OpenCode session lines (real public traces) ------------------------------------------------------------------

def test_an_opencode_session_exported_as_one_message_per_line_is_read(tmp_path):
    def line(mid, role, parts, **more):
        return dict(id=mid, role=role, time=dict(created=1_700_000_000_000), parts=parts, **more)
    rows = [line("msg_u1", "user", [dict(type="text", text="do it")], agent="build",
                 model=dict(providerID="p", modelID="m-1")),
            line("msg_a1", "assistant", [dict(type="step-start"), dict(type="reasoning", text="hidden"),
                                         dict(type="tool", tool="bash", callID="c1",
                                              state=dict(input=dict(command="ls"), output="a.txt", status="completed")),
                                         dict(type="step-finish")],
                 modelID="m-1", providerID="p", parentID="msg_u1",
                 tokens=dict(input=100, output=20, reasoning=5, cache=dict(read=40, write=0))),
            line("msg_a2", "assistant", [dict(type="text", text="done")], modelID="m-1", providerID="p",
                 tokens=dict(input=130, output=4, reasoning=0, cache=dict(read=100, write=0))),
            line("msg_a3", "assistant", [], modelID="m-1", error=dict(name="Aborted"))]
    calls, stats = read([jl(tmp_path / "session_ses_x.redacted.jsonl", *rows)])
    assert len(calls) == 2 and not stats.get("malformed") and stats["estimated"] == 0
    assert calls[0].input_tokens == 140 and calls[0].output_tokens == 25
    assert "hidden" not in calls[0].output and "bash" in calls[0].output


# ---- Langfuse exports (real public repositories) ------------------------------------------------------------------

def _generation(oid, inputs, output, usage=None, **more):
    return dict(id=oid, traceId="t1", type="GENERATION", name="chat", model="m-1", startTime="2026-01-01T00:00:00Z",
                endTime="2026-01-01T00:00:02Z", input=inputs, output=output, usageDetails=usage or {}, **more)


def test_a_langfuse_trace_export_with_nested_observations_gives_one_request_per_generation(tmp_path):
    trace = dict(trace=dict(id="t1"), observations=[
        dict(id="s1", traceId="t1", type="SPAN", name="agent", startTime="2026-01-01T00:00:00Z", input="x", output="y"),
        _generation("g1", [dict(role="user", content="weather in town?"),
                           dict(role="tool", content=dict(type="function", result="sunny"))],
                    dict(role="assistant", content="", tool_calls=[dict(name="lookup", args=dict(q="town"), id="c1")]),
                    usage=dict(input=30, output=5, total=35)),
        _generation("g2", "plain text prompt", "plain answer", usage=dict(input=7, output=2))])
    f = tmp_path / "trace.json"
    f.write_text(json.dumps(trace), encoding="utf-8")
    calls, stats = read([f])
    assert [c.output.startswith("[tool call] lookup") or c.output for c in calls] == [True, "plain answer"]
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(30, 5), (7, 2)] and stats["estimated"] == 0
    assert stats["coverage"]["ambiguity"]["non_request_observations"] == 1 and not stats.get("malformed")


def test_langfuse_generations_may_hold_genai_message_parts_or_be_exported_without_content(tmp_path):
    rows = [_generation("g1", [dict(role="user", parts=[dict(type="text", content="question")])],
                        [dict(role="assistant", parts=[dict(type="text", content="the answer")])],
                        usage=dict(input=9, output=3)),
            _generation("g2", None, None)]
    f = tmp_path / "observations.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 1 and calls[0].output == "the answer" and calls[0].prompt == "question"
    assert len(stats["_metadata"]) == 1 and not stats.get("unsupported") and not stats.get("malformed")  # g2: metadata only


# ---- Gemini CLI sessions (real public recordings) -----------------------------------------------------------------

def test_gemini_tool_calls_keep_their_result_in_the_message_so_every_step_is_a_request(tmp_path):
    def step(n, text, calls, tin):
        return dict(id=f"g{n}", timestamp=f"2026-01-01T00:00:0{n}.000Z", type="gemini", content=text, model="gem-1",
                    tokens=dict(input=tin, output=5, cached=0, thoughts=2, tool=0, total=tin + 7), toolCalls=calls)
    result = [dict(functionResponse=dict(id="c1", name="read_file", response=dict(output="file body")))]
    session = dict(sessionId="s", projectHash="h", startTime="2026-01-01T00:00:00.000Z", lastUpdated="2026-01-01T00:00:09.000Z",
                   messages=[dict(id="u1", timestamp="2026-01-01T00:00:00.500Z", type="user", content="read the file"),
                             step(1, "reading", [dict(id="c1", name="read_file", args=dict(file_path="a.txt"),
                                                      result=result, status="success")], 100),
                             step(2, "done", [], 160)])
    f = tmp_path / "session-2026-01-01T00-00-abc.json"
    f.write_text(json.dumps(session), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 2 and not stats.get("unsupported") and stats["estimated"] == 0
    assert "read_file" in calls[0].output and "file body" in calls[1].messages[-1][1]
    assert [c.input_tokens for c in calls] == [100, 160]


# ---- Continue sessions (real public file) -------------------------------------------------------------------------

def test_a_continue_session_takes_the_model_of_a_reply_from_its_prompt_log(tmp_path):
    def item(role, text, **more):
        return dict(message=dict(role=role, content=text, id=f"{role}-{text}"), contextItems=[], **more)
    session = dict(sessionId="s1", title="t", workspaceDirectory="file:///w", history=[
        item("user", "q1"), item("assistant", "a1", promptLogs=[dict(modelTitle="Model One", prompt="p", completion="a1")]),
        item("user", "q2"), item("assistant", "a2", promptLogs=[dict(completionOptions=dict(model="m-2"), prompt="p", completion="a2")])])
    f = tmp_path / "s1.json"
    f.write_text(json.dumps(session), encoding="utf-8")
    calls, stats = read([f])
    assert [c.model for c in calls] == ["Model One", "m-2"] and stats["adapters"] == {"continue-session": 2}
    assert stats["coverage"]["analyzed"] == {"continue": 2}


# ---- Cline and Roo Code tasks (real public repositories) ----------------------------------------------------------

def test_a_request_without_counts_does_not_shift_the_counts_of_the_others(tmp_path):
    task = tmp_path / "tasks" / "1700000000000"
    task.mkdir(parents=True)
    api = [dict(role="user", content=[dict(type="text", text="q1")]), dict(role="assistant", content=[dict(type="text", text="a1")]),
           dict(role="user", content=[dict(type="text", text="q2")]), dict(role="assistant", content=[dict(type="text", text="a2")])]
    ui = [dict(type="say", say="api_req_started", ts=1, text=json.dumps(dict(request="r", tokensIn=100, tokensOut=10))),
          dict(type="say", say="api_req_started", ts=2, text=json.dumps(dict(request="r")))]  # cut off: no counts yet
    (task / "api_conversation_history.json").write_text(json.dumps(api), encoding="utf-8")
    (task / "ui_messages.json").write_text(json.dumps(ui), encoding="utf-8")
    calls, stats = read([task])
    assert len(calls) == 2 and [c.tokens_estimated for c in calls] == [False, True]
    assert calls[0].input_tokens == 100 and not stats["coverage"]["ambiguity"].get("usage_unmatched_requests")


# ---- the synthetic examples of the shapes above --------------------------------------------------------------------

def test_the_examples_of_the_newer_shapes_read_as_documented():
    expected = {"langfuse": ("langfuse", 2, 0), "mlflow-store": ("mlflow", 2, 0), "opencode-lines": ("opencode", 2, 0),
                "copilot-chat-export": ("copilot-chat", 2, 2), "gemini": ("gemini", 2, 0),
                "cursor": ("session-events", 3, 3), "copilot-cli": ("session-events", 2, 1), "continue-session": ("continue-session", 1, 1)}
    for folder, (adapter, count, estimated) in expected.items():
        calls, stats = read([FIX / folder])
        assert stats["adapters"] == {adapter: count} and stats["estimated"] == estimated, folder
        assert not stats.get("malformed") and not stats.get("unsupported"), folder


def test_langfuse_outputs_that_are_structured_answers_or_keep_tool_calls_in_extra_fields_are_requests(tmp_path):
    rows = [_generation("g1", [dict(role="user", content="decide")], dict(status="supported", rationale="because"),
                        usage=dict(input=5, output=3)),
            _generation("g2", [dict(role="user", content="search")],
                        dict(role="assistant", content="", additional_kwargs=dict(tool_calls=[dict(
                            id="c", type="function", function=dict(name="web_search", arguments=dict(query="x")))])),
                        usage=dict(input=6, output=2)),
            _generation("g3", [dict(role="user", content="json please")], '{"k": 1}', usage=dict(input=4, output=2))]
    f = tmp_path / "observations.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 3 and not stats.get("unsupported")
    assert "rationale" in calls[0].output and "web_search" in calls[1].output and calls[2].output == '{"k":1}'


def test_an_mlflow_chat_span_that_logs_the_message_or_a_structured_answer_is_a_request(tmp_path):
    spans = [_chat_span("m1", dict(role="assistant", content="plain answer")),
             _chat_span("m2", dict(role="assistant", content=None, tool_calls=[dict(id="c", type="function",
                                                                                   function=dict(name="lookup", arguments="{}"))])),
             _chat_span("m3", dict(verdict="ok", score=3))]
    f = tmp_path / "traces.json"
    f.write_text(json.dumps(dict(spans=spans)), encoding="utf-8")
    calls, stats = read([f])
    assert len(calls) == 3 and not stats.get("malformed")
    assert calls[0].output == "plain answer" and "lookup" in calls[1].output and "verdict" in calls[2].output


def test_continue_development_data_of_the_first_versions_names_its_event_only_by_the_file(tmp_path):
    folder = tmp_path / "dev_data" / "0.1.0"
    folder.mkdir(parents=True)
    line = json.dumps(dict(model="m-1", provider="p", promptTokens=900, generatedTokens=3))
    (folder / "tokensGenerated.jsonl").write_text(line + "\n" + line + "\n", encoding="utf-8")  # two equal requests
    calls, stats = read([folder])
    assert calls == [] and len(stats["_metadata"]) == 2 and stats["coverage"]["metadata_only"] == {"continue": 2}


# ---- GitHub Copilot CLI sessions (real public files) --------------------------------------------------------------

def test_copilot_cli_steps_that_only_call_tools_are_requests_and_their_results_are_the_next_input(tmp_path):
    def event(kind, **data):
        return dict(type=kind, id=f"e-{kind}-{len(data)}", timestamp="2026-01-01T00:00:00.000Z", data=data)
    rows = [event("session.start", sessionId="s1"),
            event("user.message", content="list the files", interactionId="i1"),
            event("assistant.message_delta", deltaContent="ignored"),
            event("assistant.message", messageId="m1", content="", model="m-1", apiCallId="api-1",
                  toolRequests=[dict(toolCallId="t1", name="bash", arguments=dict(command="ls"))]),
            event("assistant.usage", model="m-1", inputTokens=500, outputTokens=20, cacheReadTokens=100, cacheWriteTokens=0, apiCallId="api-1"),
            event("tool.execution_complete", toolCallId="t1", success=True, result=dict(content="a.txt")),
            event("assistant.message", messageId="m2", content="there is a.txt", model="m-1", toolRequests=[]),
            event("assistant.message", messageId="m3", content="delegated", model="m-1", toolRequests=[], parentToolCallId="t9")]
    f = jl(tmp_path / "session-state" / "s1" / "events.jsonl", *rows)
    calls, stats = read([f])
    assert len(calls) == 2 and not stats.get("unsupported") and not stats.get("malformed")
    assert "bash" in calls[0].output and "a.txt" in calls[1].messages[-1][1]
    assert (calls[0].input_tokens, calls[0].output_tokens, calls[0].cached_tokens) == (600, 20, 100) and not calls[0].tokens_estimated
    assert stats["coverage"]["ambiguity"]["skipped_subagent_messages"] == 1
