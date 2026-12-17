"""A heuristic scan for text that looks like a credential (used on logs of coding sessions before anything is replayed).

A replay sends the sampled prompts to the servers named in the settings. A coding session often holds keys that were
pasted, printed or read from a file. This scan looks for the shapes of common credentials, for assignments of a value
to a name that says it is a secret, and, when the settings ask for it, for random-looking strings, for patterns you
wrote, and for what a scanner you chose reports. It is a net with holes: a secret in a shape it does not know passes,
and an ordinary string can match. It lowers the chance of a leak; it does not rule one out. `bench/secret_scan.py`
measures what it finds and what it flags, on values invented in the formats it lists and on public text.

What a match is reported as is its kind (`code host token`), never its text.
"""

import math
import re
import subprocess

from . import config as cfg
from .errors import ConfigError, LogFormatError

PLACEHOLDER = re.compile(r"(?i)^(?:\*+|x+|<[^>]*>|\$\{[^}]*\}|\$[A-Z_]+|\[[^\]]*\]|\{\{[^}]*\}\}|%\w+%|redacted[\w:-]*|your[_-]?\w*|pass(?:word)?|secret|changeme|example|token|none|null|redacted|true|false)$")
NAME = r"[A-Za-z0-9_.-]*(?:api[_-]?key|apikey|secret|token|passwd|password|pwd|credential|private[_-]?key|auth[_-]?key|access[_-]?key)[A-Za-z0-9_.-]*"


HEX_RUN = re.compile(r"[0-9a-fA-F]{24,}")
MIN_SWITCH_SHARE = 0.4   # of the steps between letters and digits, the share that change between lower case, upper case and digit


def _switch_share(value):
    """Of the steps between neighbouring letters and digits of `value`, the share that change class (lower case, upper case, digit).
    A random string of letters and digits changes class at about 60 % of its steps, a word or a name with a number in it at far fewer."""
    kinds = ["l" if c.islower() else "u" if c.isupper() else "d" for c in value if c.isalnum()]
    if len(kinds) < 2:
        return 0.0
    return sum(1 for a, b in zip(kinds, kinds[1:]) if a != b) / (len(kinds) - 1)


def _random_looking(value):
    """What separates a key from a word, a name or a number: not a placeholder, and either a long run of hex digits, or a mix of
    letters and digits that switches class often."""
    if PLACEHOLDER.match(value):
        return False
    if HEX_RUN.fullmatch(value):
        return True
    return any(c.isalpha() for c in value) and any(c.isdigit() for c in value) and _switch_share(value) >= MIN_SWITCH_SHARE


def _not_placeholder(value):
    return not PLACEHOLDER.match(value)


# (kind, pattern, group holding the value that must pass `accept`, accept)
PATTERNS = (
    ("private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"), None, None),
    ("cloud access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), None, None),
    ("code host token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), None, None),
    ("code host token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"), None, None),
    ("code host token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}"), None, None),
    ("chat token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), None, None),
    ("chat webhook", re.compile(r"hooks\.slack\.com/services/T[A-Z0-9]{6,}/B[A-Z0-9]{6,}/[A-Za-z0-9]{20,}"), None, None),
    ("api key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"), None, None),
    ("api key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}"), None, None),
    ("api key", re.compile(r"\b(?:gsk_[A-Za-z0-9]{40,}|r8_[A-Za-z0-9]{36,}|dapi[0-9a-f]{32}\b|dop_v1_[0-9a-f]{64}|shpat_[0-9a-f]{32}\b|sq0(?:atp|csp)-[A-Za-z0-9_-]{22,})"), None, None),
    ("api key", re.compile(r"\b[rs]k_live_[A-Za-z0-9]{16,}"), None, None),
    ("api key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{30,}"), None, None),
    ("api key", re.compile(r"\bkey-[0-9a-f]{32}\b"), None, None),
    ("webhook secret", re.compile(r"\bwhsec_[A-Za-z0-9]{24,}"), None, None),
    ("model hub token", re.compile(r"\bhf_[A-Za-z]{30,}"), None, None),
    ("package registry token", re.compile(r"\b(?:npm_[A-Za-z0-9]{36}|pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,})"), None, None),
    ("access token", re.compile(r"\bya29\.[0-9A-Za-z_-]{30,}"), None, None),
    ("json web token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), None, None),
    ("bot token", re.compile(r"\b[MNO][A-Za-z0-9_-]{22,25}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}"), None, None),
    ("bot token", re.compile(r"\b[0-9]{8,10}:AA[A-Za-z0-9_-]{33}\b"), None, None),
    ("storage account key", re.compile(r"\bAccountKey=[A-Za-z0-9+/]{40,}"), None, None),
    ("password in a url", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@'\"<>]{1,64}:(?P<v>[^\s/@'\"<>]{6,})@[^\s/'\"<>]+"), "v", _not_placeholder),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{24,}"), None, None),
    ("basic authorization", re.compile(r"(?i)\bBasic\s+(?=[A-Za-z0-9+/]*[0-9+/])[A-Za-z0-9+/]{16,}={0,2}"), None, None),
    ("named secret", re.compile(r"(?i)(?<![A-Za-z0-9])" + NAME + r"[\"']?\s*[:=]\s*[\"']?(?P<v>[^\s\"'`(){}\[\]<>,;]{16,})"), "v", _random_looking),
    ("named secret", re.compile(r"(?i)(?<![A-Za-z0-9])[A-Za-z0-9_.-]*(?:passwd|password|pwd)[A-Za-z0-9_.-]*[\"']?\s*[:=]\s*(?P<q>[\"'])(?P<v>[^\s\"'`]{8,64})(?P=q)"), "v", _random_looking),
    ("named secret", re.compile(r"(?i)(?<![A-Za-z0-9])[A-Za-z0-9_.-]*(?:passwd|password|pwd)[A-Za-z0-9_.-]*\s*[:=]\s*(?P<v>[A-Za-z0-9_\-/+=.!@#%^&*]{8,64})(?![A-Za-z0-9_\-/+=.!@#%^&*(])"), "v", _random_looking),
)


# Patterns every match of which contains one of these words, ignoring case: a text with none of them skips the pattern. The
# named-secret patterns are the slowest to search, and most text holds none of the words.
_NAME_WORDS = ("api", "secret", "token", "passw", "pwd", "credential", "private", "auth", "access")
_REQUIRES = {pattern: (_NAME_WORDS if NAME in pattern.pattern else ("passw", "pwd"))
             for kind, pattern, _, _ in PATTERNS if kind == "named secret"}
# For each pattern in PATTERNS, text every match of which contains one of these, as written; None for no such text. A text
# with none of them skips the pattern, which most text does for almost every pattern.
_LITERALS = (
    ("-----BEGIN ",), ("AKIA", "ASIA"), ("gh",), ("github_pat_",), ("glpat-",), ("xox",), ("hooks.slack.com/services/T",),
    ("sk-",), ("AIza",), ("gsk_", "r8_", "dapi", "dop_v1_", "shpat_", "sq0"), ("k_live_",), ("SG.",), ("key-",), ("whsec_",),
    ("hf_",), ("npm_", "pypi-AgEIcHlwaS5vcmc"), ("ya29.",), ("eyJ",), None, (":AA",), ("AccountKey=",), ("://",), ("Bearer",),
    None, None, None, None,
)
assert len(_LITERALS) == len(PATTERNS)
_NEEDS = {pattern: literals for (_, pattern, _, _), literals in zip(PATTERNS, _LITERALS) if literals}


def _folded(text):
    # Case-insensitive matching treats dotless i and dotted capital I as i. Casefold keeps dotless i apart and turns dotted
    # capital I into i and a combining dot, which would split a word such as CREDENTİAL.
    return text.casefold().replace("\u0131", "i").replace("i\u0307", "i")


def _matches(text):
    """The kind of every built-in pattern that matches, in order of PATTERNS and without repeats."""
    kinds = []
    folded = None
    for kind, pattern, group, accept in PATTERNS:
        if kind in kinds:
            continue
        literals = _NEEDS.get(pattern)
        if literals and not any(w in text for w in literals):
            continue
        words = _REQUIRES.get(pattern)
        if words:
            folded = _folded(text) if folded is None else folded
            if not any(w in folded for w in words):
                continue
        for match in pattern.finditer(text):
            if accept is None or accept(match.group(group)):
                kinds.append(kind)
                break
    return kinds


def find_secrets(text):
    """The kinds of credential `text` looks like it holds by the built-in patterns alone."""
    return _matches(text)


def shannon_bits(token):
    """The Shannon entropy of the characters of `token`, in bits per character."""
    counts = {}
    for char in token:
        counts[char] = counts.get(char, 0) + 1
    total = len(token)
    return -sum(n / total * math.log2(n / total) for n in counts.values())


class Scan:
    """The built-in patterns, plus what the settings add: patterns, an entropy rule and a scanner command."""
    masking = False

    def __init__(self, patterns, entropy, command):
        self.patterns = patterns      # ((name, compiled regex), ...)
        self.entropy = entropy        # None, or (minimum length, minimum bits per character)
        self.command = command        # None, or (argv, timeout seconds)
        self._token = None if entropy is None else re.compile(r"[A-Za-z0-9+/=_-]{%d,}" % entropy[0])

    def find(self, text):
        kinds = _matches(text)
        for name, pattern in self.patterns:
            if name not in kinds and pattern.search(text):
                kinds.append(name)
        if self.entropy is not None and "high-entropy string" not in kinds:
            minimum_bits = self.entropy[1]
            for match in self._token.finditer(text):
                token = match.group(0)
                if any(c.isdigit() for c in token) and any(c.islower() for c in token) and any(c.isupper() for c in token) and shannon_bits(token) >= minimum_bits:
                    kinds.append("high-entropy string")
                    break
        if self.command is not None and not kinds:
            if _run_command(self.command, text):
                kinds.append("external scanner")
        return kinds


NO_SCAN = Scan((), None, None)

MASK = "[credential-like text masked]"
# A private key block is masked to its END line, or to the end of the text when the block has none, so its body never stays.
_KEY_BLOCK = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|\Z)")


def _mask_pattern(text, kind, pattern, group, accept, kinds):
    def sub(match):
        value = match.group(group) if group else match.group(0)
        if accept is not None and not accept(value):
            return match.group(0)
        if kind not in kinds:
            kinds.append(kind)
        if not group:
            return MASK
        whole, start = match.group(0), match.start()
        return whole[:match.start(group) - start] + MASK + whole[match.end(group) - start:]
    return pattern.sub(sub, text)


def mask(text):
    """(text with what the built-in patterns match replaced by MASK, the kinds that were masked). Where a pattern names the
    value inside a match (a named secret, a password in a URL), only that value is replaced."""
    kinds = []
    for kind, pattern, group, accept in PATTERNS:
        text = _mask_pattern(text, kind, _KEY_BLOCK if kind == "private key" else pattern, group, accept, kinds)
    return text, kinds


class MaskingScan(Scan):
    """A scan for an analysis that sends no text anywhere: what it can locate is masked and the rest of the conversation is kept.
    `find` on masked text then finds only what masking cannot locate (an external scanner's report), which is still left out."""
    masking = True

    def mask(self, text):
        text, kinds = mask(text)
        for name, pattern in self.patterns:
            text = _mask_pattern(text, name, pattern, None, None, kinds)
        if self.entropy is not None:
            minimum_bits = self.entropy[1]
            text = _mask_pattern(text, "high-entropy string", self._token, None,
                                 lambda t: any(c.isdigit() for c in t) and any(c.islower() for c in t) and any(c.isupper() for c in t)
                                 and shannon_bits(t) >= minimum_bits, kinds)
        return text, kinds


def masking(scan):
    """The same scan, masking instead of only finding."""
    return MaskingScan(scan.patterns, scan.entropy, scan.command)


def _run_command(command, text):
    """True when the scanner reported something (exit status 1), False when it reported nothing (0). Any other end is an error:
    a scanner that did not run is not a scan that found nothing, and what it printed is not shown, as it may hold the secret."""
    argv, timeout = command
    try:
        done = subprocess.run(list(argv), input=text, capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise LogFormatError(f"log.secret_scanner: the command did not finish within {timeout:g} s, so this text was not scanned") from exc
    except OSError as exc:
        raise LogFormatError(f"log.secret_scanner: the command could not be run ({type(exc).__name__}), so nothing was scanned") from exc
    if done.returncode == 0:
        return False
    if done.returncode == 1:
        return True
    raise LogFormatError(f"log.secret_scanner: the command ended with status {done.returncode} (0 = nothing found, 1 = found); its output is not shown, as it may hold what it found")


def load_scan(settings):
    """The Scan the `log` block asks for. Every key is optional; one that is present has no defaults inside."""
    log = settings["log"]
    patterns, entropy, command = (), None, None
    if "secret_patterns" in log:
        raw = log["secret_patterns"]
        if not isinstance(raw, list) or not raw:
            raise ConfigError("log.secret_patterns must be a non-empty list of {name, regex}")
        built, names = [], set()
        for index, item in enumerate(raw):
            where = f"log.secret_patterns[{index}]"
            if not isinstance(item, dict) or set(item) != {"name", "regex"}:
                raise ConfigError(f"{where} must be an object with exactly 'name' and 'regex'")
            name, regex = item["name"], item["regex"]
            if not isinstance(name, str) or not name.strip() or not isinstance(regex, str) or not regex:
                raise ConfigError(f"{where}: 'name' and 'regex' must be non-empty text")
            if name in names:
                raise ConfigError(f"{where}: the name {name!r} is used twice")
            names.add(name)
            try:
                compiled = re.compile(regex)
            except re.error as exc:
                raise ConfigError(f"{where}: the regex does not compile ({exc})") from exc
            if compiled.search(""):
                raise ConfigError(f"{where}: the regex matches the empty text, so it would flag everything")
            built.append((name, compiled))
        patterns = tuple(built)
    if "secret_entropy" in log:
        raw = log["secret_entropy"]
        if not isinstance(raw, dict) or set(raw) != {"min_length", "min_bits_per_char"}:
            raise ConfigError("log.secret_entropy must be an object with exactly 'min_length' and 'min_bits_per_char'")
        length = cfg.get_number(settings, "log.secret_entropy.min_length", low=8)
        bits = cfg.get_number(settings, "log.secret_entropy.min_bits_per_char", low=1.0, high=6.0)
        if int(length) != length:
            raise ConfigError("log.secret_entropy.min_length must be a whole number")
        entropy = (int(length), float(bits))
    if "secret_scanner" in log:
        raw = log["secret_scanner"]
        if not isinstance(raw, dict) or set(raw) != {"argv", "timeout_seconds"}:
            raise ConfigError("log.secret_scanner must be an object with exactly 'argv' and 'timeout_seconds'")
        argv = raw["argv"]
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
            raise ConfigError("log.secret_scanner.argv must be a non-empty list of text: the command and its arguments, run without a shell, with the text on its standard input")
        seconds = cfg.get_number(settings, "log.secret_scanner.timeout_seconds", low=0.001)
        command = (tuple(argv), float(seconds))
    return Scan(patterns, entropy, command)
