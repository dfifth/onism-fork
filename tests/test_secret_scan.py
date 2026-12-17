"""The credential scan: what each built-in pattern finds, what it leaves alone, what the settings add, and the benchmark that measures it.

Every credential-shaped value here is built from pieces at run time, so that no file of this repository holds one whole.
"""

import json
import stat
import sys

import pytest

import sessions_data as sess
from onism import sensitive
from onism.errors import ConfigError, LogFormatError
from onism.sensitive import NO_SCAN, Scan, find_secrets, load_scan, shannon_bits

MIX = "q7ZkR2mX9vB4tLc8Wp3HnD5sF6gJ1yU0aE"   # letters and digits that switch class often, as a random key does


def block(label, body):
    return "-----BEGIN " + label + "-----\n" + body + "\n-----END " + label + "-----"


SHAPES = [
    (block("RSA " + "PRIVATE KEY", MIX * 2), "private key"),
    (block("PGP " + "PRIVATE KEY BLOCK", MIX * 2), "private key"),
    ("AK" + "IA" + "QWERTYUIOP123456", "cloud access key id"),
    ("AS" + "IA" + "QWERTYUIOP123456", "cloud access key id"),
    ("gh" + "s_" + MIX, "code host token"),
    ("github" + "_pat_" + MIX + "_" + MIX, "code host token"),
    ("gl" + "pat-" + MIX[:22], "code host token"),
    ("xo" + "xb-" + "123456789012-123456789012-" + MIX[:24], "chat token"),
    ("https://hooks.slack" + ".com/services/T" + "01234567/B" + "0123456789/" + MIX[:24], "chat webhook"),
    ("s" + "k-" + MIX, "api key"),
    ("AI" + "za" + MIX + "ab", "api key"),
    ("gs" + "k_" + MIX * 2, "api key"),
    ("sk" + "_live_" + MIX[:24], "api key"),
    ("S" + "G." + MIX[:22] + "." + MIX + MIX[:10], "api key"),
    ("key" + "-" + "0123456789abcdef0123456789abcdef", "api key"),
    ("dapi" + "0123456789abcdef0123456789abcdef", "api key"),
    ("r" + "8_" + MIX + "abc", "api key"),
    ("do" + "p_v1_" + "0123456789abcdef" * 4, "api key"),
    ("sh" + "pat_" + "0123456789abcdef" * 2, "api key"),
    ("sq" + "0csp-" + MIX[:30], "api key"),
    ("sq" + "0atp-" + MIX[:30], "api key"),
    ("wh" + "sec_" + MIX[:30], "webhook secret"),
    ("h" + "f_" + "abcdefghijklmnopqrstuvwxyzABCDEFGH", "model hub token"),
    ("np" + "m_" + MIX + "ab", "package registry token"),
    ("py" + "pi-AgEIcHlwaS5vcmc" + MIX * 2, "package registry token"),
    ("ya" + "29." + MIX * 2, "access token"),
    ("ey" + "J" + MIX[:20] + ".ey" + "J" + MIX[:20] + "." + MIX[:20], "json web token"),
    ("MT" + "A" + MIX[:21] + "." + MIX[:6] + "." + MIX[:27], "bot token"),
    ("1234567890:AA" + MIX[:33], "bot token"),
    ("Account" + "Key=" + MIX * 2 + "==", "storage account key"),
    ("postgresql://app:" + MIX[:14] + "@db.example.org:5432/app", "password in a url"),
    ("Bea" + "rer " + MIX, "bearer token"),
    ("Basic " + "dXNlcjpwYXNzd29yZDEyMzQ1Ng==", "basic authorization"),
    ("DD_API_KEY=" + "0123456789abcdef0123456789abcdef", "named secret"),
    ('TWILIO_AUTH_TOKEN: "' + MIX + '"', "named secret"),
    ("export AWS_SECRET_ACCESS_KEY=" + MIX + "/+", "named secret"),
    ('DB_PASSWORD = "Qx7mK2pL9z"', "named secret"),
    ("password: Qx7mK2pL9z", "named secret"),
]


@pytest.mark.parametrize("text,kind", SHAPES, ids=[f"{kind}-{i}" for i, (_, kind) in enumerate(SHAPES)])
def test_each_pattern_finds_its_shape(text, kind):
    assert kind in find_secrets(text)


def test_the_scan_reports_the_kind_and_never_the_text():
    for text, _ in SHAPES:
        for kind in find_secrets(text):
            assert isinstance(kind, str) and MIX[:12] not in kind and text[:12] not in kind


QUIET = [
    "the token budget is large",
    "password reset flow",
    "api_key = None",
    "def parse(): return 1",
    "max_tokens = 4096",
    'api_key = "abcdefghijklmnop1234"',                        # letters then digits: a word with a number, not a mixture
    "token = self._get_token_from_cache(user)",
    "secret_key = settings.SECRET_KEY_FOR_APP2",
    "encoded_credentials = base64.b64encode(credentials.encode())",
    "password = request.form['password']",
    "password: ${DB_PASSWORD}",
    "password = get_password_from_user_2()",
    "password = Qx7mK2pL9z(user)",
    "token_id = n9",
    "session_token=0123456789abcdef",                          # sixteen hex digits are a number, not a run long enough to be a key                              # a call, not a value
    "https://user:password" + "@example.org/repo.git",
    "https://user:changeme" + "@example.org/repo.git",
    "Basic internationalization of strings, and basic configuration",
    "git checkout 0123456789abcdef0123456789abcdef01234567",
    "sk-short",
    "the Bearer scheme is described in the standard",
    "export PASSWORD=<your password>",
    "client_secret: xxxxxxxxxxxxxxxxxxxx",
    "api_key = your_api_key_" + MIX,                           # a placeholder that starts with "your" is not a key even when what follows looks random
]


@pytest.mark.parametrize("text", QUIET, ids=[text.replace("@", " at ") for text in QUIET])   # a test id with an address in it would end up in results/mutation-check.json
def test_ordinary_text_that_mentions_secrets_is_left_alone(text):
    assert find_secrets(text) == []


def test_a_long_run_of_hex_after_a_secret_name_is_a_secret_and_the_same_run_without_a_name_is_not():
    run = "0123456789abcdef0123456789abcdef"
    assert find_secrets(f"session_token={run}") == ["named secret"]
    assert find_secrets(f"commit {run}") == []


def test_what_separates_a_key_from_a_word_is_how_often_it_switches_between_letters_digits_and_cases():
    assert sensitive._switch_share(MIX) > 0.6
    assert sensitive._switch_share("base64" + "b64encode") < sensitive.MIN_SWITCH_SHARE
    assert sensitive._switch_share("a") == 0.0 and sensitive._switch_share("") == 0.0
    assert sensitive._switch_share("aA1") == 1.0
    assert sensitive._random_looking(MIX) and not sensitive._random_looking("abcdefghijklmnop1234") and not sensitive._random_looking("password")


def test_symbols_between_letters_do_not_count_as_a_class_of_their_own():
    assert sensitive._switch_share("ab" + "-" * 6 + "cd") == 0.0


def test_shannon_entropy_of_known_strings():
    assert shannon_bits("aaaa") == 0.0
    assert shannon_bits("abab") == pytest.approx(1.0)
    assert shannon_bits("abcdefgh") == pytest.approx(3.0)


# ---- what the settings add ----------------------------------------------------------------------------------------------


def log_block(**keys):
    return {"log": keys}


def test_with_no_secret_keys_the_scan_is_the_built_in_one():
    scan = load_scan(log_block(on_secrets="exclude"))
    assert scan.patterns == () and scan.entropy is None and scan.command is None
    assert scan.find("DD_API_KEY=" + "0123456789abcdef0123456789abcdef") == ["named secret"]


def test_a_pattern_of_your_own_is_reported_by_its_name_and_is_added_to_the_built_in_ones():
    scan = load_scan(log_block(secret_patterns=[{"name": "internal token", "regex": r"\bacme-[0-9]{6}\b"}, {"name": "internal host", "regex": r"\bvault\.acme\.test\b"}]))
    assert scan.find("use acme-123456 now") == ["internal token"]
    assert scan.find("ssh vault.acme.test and acme-654321") == ["internal token", "internal host"]
    assert scan.find("s" + "k-" + MIX) == ["api key"]
    assert scan.find("nothing here") == []


@pytest.mark.parametrize("value,fragment", [
    ([], "non-empty list"),
    ("x", "non-empty list"),
    ([{"name": "a"}], "exactly 'name' and 'regex'"),
    ([{"name": "a", "regex": "x", "flags": "i"}], "exactly 'name' and 'regex'"),
    ([{"name": "", "regex": "x"}], "non-empty text"),
    ([{"name": "a", "regex": ""}], "non-empty text"),
    ([{"name": "a", "regex": "x"}, {"name": "a", "regex": "y"}], "used twice"),
    ([{"name": "a", "regex": "("}], "does not compile"),
    ([{"name": "a", "regex": "x*"}], "matches the empty text"),
    (["x"], "exactly 'name' and 'regex'"),
])
def test_a_pattern_list_that_cannot_work_is_refused(value, fragment):
    with pytest.raises(ConfigError, match=fragment):
        load_scan(log_block(secret_patterns=value))


def test_the_entropy_rule_flags_a_long_mixed_run_that_is_random_enough_and_nothing_else():
    token = "aB3dE5fG7hJ9kL1mN2pQ4rS6tU8vW0xY2zA4bC6d"
    scan = Scan((), (20, 4.0), None)
    assert shannon_bits(token) >= 4.0
    assert scan.find(f"Here is the value: {token} (keep it private)") == ["high-entropy string"]
    assert scan.find("path /usr/local/lib/python3/site-packages/numpy/core/_multiarray_umath") == []     # no capitals, so it is a path
    assert scan.find("a_long_identifier_with_words_and_numbers_2024_in_it") == []                         # lower case only
    assert scan.find("deadbeefdeadbeefdeadbeefdeadbeef01234567") == []                                    # hex has no capitals
    assert Scan((), (60, 4.0), None).find(f"value {token}") == []                                        # shorter than the minimum length
    assert Scan((), (20, 5.5), None).find(f"value {token}") == []                                         # not random enough for the minimum
    assert NO_SCAN.find(f"value {token}") == []                                                           # the rule is off unless asked for


def test_a_run_needs_digits_lower_case_and_capitals_all_three():
    scan = Scan((), (20, 3.0), None)
    for token in ("ABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGH", "abcdefghijklmnopqrstuvwxyzabcdefgh", "ABCDEFGHIJKLMNOPQRSTuvwxyzabcdefgh", "ABCDEFGHIJKLMNOPQRST1234567890123"):
        assert scan.find(f"value {token} end") == [], token
    assert scan.find("value ABCDEFGHIJ" + "klmnopqrst" + "1234567890 end") == ["high-entropy string"]


def test_a_run_is_judged_whole_so_a_piece_of_a_longer_run_is_not_a_run():
    scan = Scan((), (30, 4.0), None)
    token = "aB3dE5fG7hJ9kL1mN2pQ4rS6tU8vW0xY2zA4bC6d"
    assert scan.find(f"x.{token}") == ["high-entropy string"]      # a dot ends a run
    assert scan.find(f"value {token[:20]} end") == []              # shorter than the minimum
    assert Scan((), (30, 4.0), None).find(f"{token[:25]}/{token[25:]}") == ["high-entropy string"]    # a slash is part of a base64 run


@pytest.mark.parametrize("value,fragment", [
    ([1], "exactly 'min_length' and 'min_bits_per_char'"),
    ({"min_length": 20}, "exactly 'min_length' and 'min_bits_per_char'"),
    ({"min_length": 20, "min_bits_per_char": 4.0, "x": 1}, "exactly 'min_length' and 'min_bits_per_char'"),
    ({"min_length": 4, "min_bits_per_char": 4.0}, ">= 8"),
    ({"min_length": 20.5, "min_bits_per_char": 4.0}, "whole number"),
    ({"min_length": 20, "min_bits_per_char": 0.5}, ">= 1.0"),
    ({"min_length": 20, "min_bits_per_char": 7}, "<= 6.0"),
    ({"min_length": True, "min_bits_per_char": 4.0}, "min_length"),
    ({"min_length": 20, "min_bits_per_char": None}, "not filled in|min_bits_per_char"),
])
def test_an_entropy_rule_that_cannot_work_is_refused(value, fragment):
    with pytest.raises(ConfigError, match=fragment):
        load_scan(log_block(secret_entropy=value))


def test_the_entropy_rule_loads_with_its_two_numbers():
    scan = load_scan(log_block(secret_entropy={"min_length": 24, "min_bits_per_char": 4.25}))
    assert scan.entropy == (24, 4.25)


# ---- a scanner command of your own ---------------------------------------------------------------------------------------


def scanner(tmp_path, body):
    path = tmp_path / "scan.py"
    path.write_text("import sys\ntext = sys.stdin.read()\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return {"argv": [sys.executable, str(path)], "timeout_seconds": 20}


def test_a_command_that_exits_1_flags_the_text_and_one_that_exits_0_does_not(tmp_path):
    command = scanner(tmp_path, "sys.exit(1 if 'forbidden-word' in text else 0)\n")
    scan = load_scan(log_block(secret_scanner=command))
    assert scan.find("an ordinary line") == []
    assert scan.find("a line with forbidden-word in it") == ["external scanner"]


def test_the_command_gets_the_text_on_its_standard_input_whole(tmp_path):
    seen = tmp_path / "seen.txt"
    command = scanner(tmp_path, f"open({str(seen)!r}, 'w', encoding='utf-8').write(text)\n")
    load_scan(log_block(secret_scanner=command)).find("line one\nline two é")
    assert seen.read_text(encoding="utf-8") == "line one\nline two é"


def test_the_command_is_not_asked_when_the_patterns_have_found_something(tmp_path):
    log_file = tmp_path / "calls.txt"
    command = scanner(tmp_path, f"open({str(log_file)!r}, 'a').write('x')\nsys.exit(0)\n")
    scan = load_scan(log_block(secret_scanner=command))
    assert scan.find("s" + "k-" + MIX) == ["api key"] and not log_file.exists()
    assert scan.find("nothing") == [] and log_file.read_text() == "x"


@pytest.mark.parametrize("body,fragment", [("sys.exit(2)\n", "ended with status 2"), ("sys.exit(127)\n", "ended with status 127")])
def test_a_command_that_does_not_end_cleanly_stops_the_run_and_never_counts_as_clean(tmp_path, body, fragment):
    scan = load_scan(log_block(secret_scanner=scanner(tmp_path, body)))
    with pytest.raises(LogFormatError, match=fragment):
        scan.find("text")


def test_a_command_that_crashes_is_told_from_a_finding_only_by_its_status_which_python_sets_to_1(tmp_path):
    """A scanner written in Python that raises an uncaught error exits with status 1, the status for 'found'. onism cannot tell the two
    apart, and the documentation says so: write the command so that a crash ends with another status."""
    scan = load_scan(log_block(secret_scanner=scanner(tmp_path, "raise RuntimeError('boom')\n")))
    assert scan.find("text") == ["external scanner"]


def test_the_error_of_a_command_does_not_repeat_what_it_printed(tmp_path):
    body = "print('FOUND ' + text)\nsys.stderr.write('FOUND ' + text)\nsys.exit(3)\n"
    scan = load_scan(log_block(secret_scanner=scanner(tmp_path, body)))
    with pytest.raises(LogFormatError) as caught:
        scan.find("the-secret-text-" + MIX)
    assert MIX not in str(caught.value) and "FOUND" not in str(caught.value)


def test_a_command_that_is_missing_or_too_slow_stops_the_run(tmp_path):
    missing = load_scan(log_block(secret_scanner={"argv": [str(tmp_path / "no-such-scanner")], "timeout_seconds": 5}))
    with pytest.raises(LogFormatError, match="could not be run"):
        missing.find("text")
    slow = load_scan(log_block(secret_scanner={**scanner(tmp_path, "import time\ntime.sleep(5)\n"), "timeout_seconds": 0.2}))
    with pytest.raises(LogFormatError, match="did not finish within 0.2 s"):
        slow.find("text")


@pytest.mark.parametrize("value,fragment", [
    ("scan", "exactly 'argv' and 'timeout_seconds'"),
    ({"argv": ["x"]}, "exactly 'argv' and 'timeout_seconds'"),
    ({"argv": ["x"], "timeout_seconds": 5, "shell": True}, "exactly 'argv' and 'timeout_seconds'"),
    ({"argv": [], "timeout_seconds": 5}, "non-empty list of text"),
    ({"argv": ["x", 1], "timeout_seconds": 5}, "non-empty list of text"),
    ({"argv": ["x", ""], "timeout_seconds": 5}, "non-empty list of text"),
    ({"argv": "scan --stdin", "timeout_seconds": 5}, "non-empty list of text"),
    ({"argv": ["x"], "timeout_seconds": 0}, ">= 0.001"),
    ({"argv": ["x"], "timeout_seconds": None}, "not filled in|timeout_seconds"),
])
def test_a_scanner_command_that_cannot_work_is_refused(value, fragment):
    with pytest.raises(ConfigError, match=fragment):
        load_scan(log_block(secret_scanner=value))


# ---- in a folder of sessions ----------------------------------------------------------------------------------------------


def session_file(tmp_path, secret_text):
    folder = tmp_path / "in"
    folder.mkdir()
    events = sess.events("s1")
    events[0] = json.loads(json.dumps(events[0]).replace("Fix the failing test in parser.py", secret_text))
    (folder / "s.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return folder


def read(folder, **log):
    from onism import ingest

    settings = sess.settings()
    settings["log"].update(log)
    return ingest.read_log([folder], settings)


def test_a_session_that_holds_a_pattern_of_your_own_is_left_out_and_the_reason_names_only_the_pattern(tmp_path):
    folder = session_file(tmp_path, "my key is acme-123456 for the build")
    assert read(folder).n_excluded == 0
    other = tmp_path / "in" / "clean.jsonl"
    other.write_text("".join(json.dumps(e) + "\n" for e in sess.events("s2")), encoding="utf-8")
    result = read(folder, secret_patterns=[{"name": "internal token", "regex": r"\bacme-[0-9]{6}\b"}])
    assert set(result.excluded) == {"possible credential (internal token)"} and result.n_excluded >= 1 and len(result.calls) >= 1
    assert all("acme-123456" not in reason for reason in result.excluded)
    with pytest.raises(LogFormatError, match=r"looks like it holds a credential \(internal token\)") as caught:
        read(folder, on_secrets="stop", secret_patterns=[{"name": "internal token", "regex": r"\bacme-[0-9]{6}\b"}])
    assert "acme-123456" not in str(caught.value)


def test_the_extra_scans_cannot_be_asked_for_when_every_credential_is_allowed(tmp_path):
    folder = session_file(tmp_path, "hello")
    for key, value in (("secret_patterns", [{"name": "a", "regex": "x"}]), ("secret_entropy", {"min_length": 20, "min_bits_per_char": 4.0}), ("secret_scanner", {"argv": ["x"], "timeout_seconds": 5})):
        with pytest.raises(ConfigError, match="log.on_secrets is 'allow'"):
            read(folder, on_secrets="allow", **{key: value})


def test_a_log_of_calls_in_the_same_folder_is_scanned_with_the_patterns_of_your_own_too(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    rows = data_native_with("a key acme-123456 appears here")
    (folder / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert read(folder).n_excluded == 0
    result = read(folder, secret_patterns=[{"name": "internal token", "regex": r"\bacme-[0-9]{6}\b"}])
    assert result.excluded == {"possible credential (internal token)": 1} and len(result.calls) == 2


def data_native_with(text):
    rows = sess.native(3)
    rows[1]["messages"] = [rows[1]["messages"][0], {"role": "user", "content": text}]
    return rows


def test_the_unknown_secret_key_is_still_refused(tmp_path):
    folder = session_file(tmp_path, "hello")
    with pytest.raises(ConfigError, match="unknown keys"):
        read(folder, secret_pattern=[])


def test_a_scanner_that_fails_stops_the_read_of_a_session_folder(tmp_path):
    folder = session_file(tmp_path, "hello")
    with pytest.raises(LogFormatError, match="ended with status 2"):
        read(folder, secret_scanner=scanner(tmp_path, "sys.exit(2)\n"))


def test_redaction_placeholders_in_urls_are_not_secrets():
    from onism import sensitive
    scan = sensitive.load_scan({"log": {}})
    for text in ("postgres://user:[REDACTED-SECRET]@host/db", "https://u:${DB_PASS}@h", "a://u:<REDACTED:secret>@h"):
        assert not scan.find(text)
    assert scan.find("https://u:realpassw0rdX9@h/x")
