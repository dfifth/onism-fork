"""condense and setup-helper: the hybrid answer made into steps, with invented outputs and a fake local model server."""
import stat
import sys

import pytest

import fakeserver
from onism import advisor_condense as C
from onism import advisor_report as R
from onism import cli
from onism.errors import ConfigError

FAILED = "FAILED tests/test_app.py::test_total - AssertionError: 3 != 4"
LONG = "\n".join(["tests/test_app.py::test_ok PASSED"] * 400 + [FAILED, "1 failed, 399 passed in 2.1s"]) + "\n"
PY = sys.executable


def printing(text, code=0):
    """A command line that prints `text` and exits with `code`, run without a shell."""
    return [PY, "-c", f"import sys; sys.stdout.write({text!r}); sys.exit({code})"]


def reply(text):
    return lambda path, headers, body: (200, {"message": {"content": text}})


def run(capsys, *args):
    code = cli.main(list(args))
    return code, capsys.readouterr().out


def test_a_short_output_is_printed_unchanged_and_no_helper_is_called(capsys):
    with fakeserver.serve(reply("never")) as (url, seen):
        code, out = run(capsys, "condense", "--helper", "tiny", "--base-url", url, "--", *printing("3 passed\n", 0))
    assert (code, out, seen) == (0, "3 passed\n", [])


def test_a_long_output_comes_back_as_the_helpers_report_with_missed_error_lines_its_file_and_exit_code(tmp_path, capsys):
    with fakeserver.serve(reply("<think></think>One test failed in tests/test_app.py; 399 passed.")) as (url, seen):
        code, out = run(capsys, "condense", "--helper", "tiny", "--base-url", url, "--outputs", str(tmp_path / "o"),
                        "--", *printing(LONG, 1))
    assert code == 1
    assert out.startswith("One test failed in tests/test_app.py; 399 passed.\n")
    assert "Lines the report did not repeat that look like errors:\n  " + FAILED in out   # word for word, as the boss needs it
    assert "PASSED" not in out and "Exit code 1." in out
    sent = seen[0]["body"]["messages"]
    assert sent[0]["content"] == C.PROMPT and sent[1]["content"].endswith(LONG)
    saved = next((tmp_path / "o").iterdir())
    assert str(saved) in out and saved.read_text() == LONG
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600 and stat.S_IMODE((tmp_path / "o").stat().st_mode) == 0o700


def test_a_helper_that_cannot_be_reached_never_hides_the_output(tmp_path, capsys):
    with fakeserver.serve(lambda *args: (500, {})) as (url, _):
        code, out = run(capsys, "condense", "--helper", "tiny", "--base-url", url, "--retries", "0", "--outputs", str(tmp_path),
                        "--", *printing(LONG, 3))
    assert code == 3 and out.startswith(LONG) and "the helper did not answer (HTTP 500" in out


def test_a_hosted_helper_needs_approval_before_the_command_runs(tmp_path):
    marker = tmp_path / "ran"
    with pytest.raises(ConfigError, match="--hosted-approved"):
        C.condense(cli.build_parser().parse_args(["condense", "--helper", "m", "--base-url", "https://api.example.com/v1", "--",
                                                  PY, "-c", f"open({str(marker)!r}, 'w')"]))
    assert not marker.exists()
    with pytest.raises(ConfigError, match="spend cap"):
        C.condense(cli.build_parser().parse_args(["condense", "--helper", "m", "--base-url", "https://api.example.com/v1",
                                                  "--hosted-approved", "--", "true"]))


def test_an_output_that_looks_like_it_holds_a_credential_is_never_sent_to_a_hosted_helper(tmp_path, monkeypatch, capsys):
    key = "AKIA" + "Q7ZT3MXW8KPL2NRB"   # assembled, so the repository's own secret scan has nothing to find
    with fakeserver.serve(reply("never")) as (url, seen):
        port = int(url.rsplit(":", 1)[1])
        monkeypatch.setattr(C.V, "endpoint", lambda u, ok: dict(scheme="http", host="localhost", port=port, path="", local=False,
                                                                label="hosted"))
        monkeypatch.setattr(C, "_hosted", lambda a, t: ("k", dict(input=1., output=1.)))
        code, out = run(capsys, "condense", "--helper", "m", "--hosted-approved", "--max-usd", "1", "--outputs", str(tmp_path),
                        "--", *printing(LONG + f"key={key}\n"))
    assert seen == [] and code == 0 and "looks like it holds a credential" in out and out.startswith(LONG)


def test_a_hosted_call_over_its_spend_cap_is_not_made(tmp_path, monkeypatch, capsys):
    with fakeserver.serve(reply("never")) as (url, seen):
        port = int(url.rsplit(":", 1)[1])
        monkeypatch.setattr(C.V, "endpoint", lambda u, ok: dict(scheme="http", host="localhost", port=port, path="", local=False,
                                                                label="hosted"))
        monkeypatch.setattr(C, "_hosted", lambda a, t: ("k", dict(input=1000., output=1000.)))
        _, out = run(capsys, "condense", "--helper", "m", "--hosted-approved", "--max-usd", "0.01", "--outputs", str(tmp_path),
                     "--", *printing(LONG))
    assert seen == [] and "over the --max-usd 0.01 cap" in out


def test_one_quoted_argument_runs_in_the_shell_and_a_missing_command_says_so(capsys):
    with fakeserver.serve(reply("never")) as (url, _):
        assert run(capsys, "condense", "--helper", "t", "--base-url", url, "--", "echo a | tr a b") == (0, "b\n")
        code, out = run(capsys, "condense", "--helper", "t", "--base-url", url, "--", "no-such-command-xyz", "--flag")
    assert code == 127 and "command not found" in out


def test_a_cut_output_keeps_its_start_and_mostly_its_end():
    text = "".join(f"line {i}\n" for i in range(5000))
    sent, left = C.cut(text, 2000)
    assert sent.startswith("line 0\n") and sent.rstrip().endswith("line 4999") and f"[... {left:,} lines left out here ...]" in sent
    assert len(sent) <= 2000 * C.CHARS_PER_TOKEN + 100 and C.cut("short", 2000) == ("short", 0)


def test_missed_lines_are_error_lines_the_report_does_not_repeat():
    text = "ok\nERROR: db is down\nerror: db is down\nWarning: slow\nERROR: db is down\n"
    assert C.missed_lines(text, "Warning: slow, and the database is down") == ["ERROR: db is down", "error: db is down"]


def test_setup_helper_prints_pull_measure_try_and_the_rule_for_a_helper_you_run(capsys):
    code, out = run(capsys, "setup-helper", "--helper", "qwen3:8b", "--logs", "./logs")
    assert code == 0
    assert "ollama pull qwen3:8b" in out
    assert "onism check-helper ./logs --helper qwen3:8b --out helper" in out
    assert "onism analyze ./logs --helper-check helper/helper.json" in out
    assert "      ## Long command outputs" in out and "onism condense --helper qwen3:8b -- COMMAND" in out
    assert "--hosted-approved" not in out


def test_setup_helper_for_a_paid_helper_names_a_placeholder_address_a_key_variable_and_a_cap(capsys):
    _, out = run(capsys, "setup-helper", "--helper", "small-model", "--hosted")
    assert "ollama pull" not in out and "PROVIDER_URL" in out
    assert ("onism condense --helper small-model --base-url PROVIDER_URL --api openai --hosted-approved --api-key-env "
            "HELPER_API_KEY --max-usd 0.05 -- COMMAND") in out
    assert "--max-usd 1 --out helper" in out   # the measuring run has a cap of its own


def test_the_hybrid_plan_ends_with_the_setup_command_for_the_helper_it_starts_with():
    owned = dict(model="acme/small-27b", tag="small:27b", passes=True, fits_here=True)
    hosted = dict(kind="hosted, already used", model="vendor/cheap-1", net_share=[.1, .3])
    assert R.setup_command(dict(helpers=[hosted], owned_choice=owned)) == "onism setup-helper --helper cheap-1 --hosted"
    assert R.setup_command(dict(helpers=[], owned_choice=owned)) == "onism setup-helper --helper small:27b"
    measured = dict(kind="owned, measured", model="mine:7b", net_share=[.1, .2])
    assert R.setup_command(dict(helpers=[measured, hosted], owned_choice=owned)) == "onism setup-helper --helper mine:7b"
    # nothing to set up: a helper public tests cannot vouch for, or one that needs a machine that does not pay
    assert R.setup_command(dict(helpers=[], owned_choice=dict(owned, passes=False))) is None
    assert R.setup_command(dict(helpers=[], owned_choice=dict(owned, fits_here=False, worth_buying=False))) is None
