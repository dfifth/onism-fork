"""Scan files and commit history for credentials, personal or machine addresses and stray data.

Forbidden strings are assembled from pieces so that this file does not contain them itself. The scans are functions
of a folder, so the same code that checks this repository is also run on a planted repository to show it can fail.
"""

import re
import subprocess
import warnings
from pathlib import Path

import pytest

from onism import datafiles

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_WORDS = [
    "cla" + "ude",
    "anth" + "ropic",
    "co-auth" + "ored-by",
    "gener" + "ated with",
    "ai-assis" + "ted",
    "/ho" + "me/",
    "/t" + "mp/",
    "/ro" + "ot/",
]
FORBIDDEN_PATTERNS = {
    "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}"),
    "IPv4 address": re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    "API key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "cloud key": re.compile(r"\b(?:AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|xox[abprs]-[A-Za-z0-9-]{10,})"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "session id": re.compile(r"\bsession_[0-9A-Za-z]{16,}"),
}
# The public model and price catalog lists hosted models by their providers' own names, which are the two vendor words
# above. Only these named files are exempt, and only from those two words: every other word and pattern still applies
# to them, and every other file is scanned for all of it.
VENDOR_WORDS = FORBIDDEN_WORDS[:2]
VENDOR_WORD_EXEMPT_FILES = frozenset({datafiles.latest("catalog", ROOT / "onism" / "data").relative_to(ROOT).as_posix()})
NOREPLY_SUFFIX = "@users.noreply.github.com"
NOREPLY_ALIAS = "norep" + "ly@git" + "hub.com"
MAX_FILE_BYTES = 1_000_000
BANNED_NAMES = {"matrix.csv", "questions.csv", "pool.json", "frozen_params.json", ".env", "AGE" + "NTS.md", "CLA" + "UDE.md"}
BANNED_SUFFIXES = {".parquet", ".pem", ".key", ".p12"}
# The only binary files allowed: images and video for the docs. Their name must match their content, and the readable
# strings in them (chunk names, tags and encoder settings) are scanned like text.
MEDIA_MAGIC = {".gif": (0, b"GIF8"), ".mp4": (4, b"ftyp"), ".png": (0, b"\x89PNG")}
STRING_RUN = re.compile(rb"[\x20-\x7e]{6,}")


def tracked_files(root):
    """Files git tracks or would track (not ignored), so uncommitted files are covered too."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return [Path(root) / line for line in out.stdout.splitlines() if (Path(root) / line).is_file()]


def text_of(path):
    """What a scan reads: the text of a text file, or the printable strings of an allowed media file."""
    if path.suffix in MEDIA_MAGIC:
        return "\n".join(run.decode("ascii") for run in STRING_RUN.findall(path.read_bytes()))
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        pytest.fail(f"{path.name} is not UTF-8 text; binary files are not allowed here")


def scan_words(root):
    found = {}
    for path in tracked_files(root):
        relative = str(path.relative_to(root))
        body = text_of(path).lower()
        for word in FORBIDDEN_WORDS:
            if relative in VENDOR_WORD_EXEMPT_FILES and word in VENDOR_WORDS:
                continue
            if word in body or word in relative.lower():
                found.setdefault(word, []).append(relative)
    return found


def scan_patterns(root):
    found = {}
    for path in tracked_files(root):
        for label, pattern in FORBIDDEN_PATTERNS.items():
            for match in pattern.finditer(text_of(path)):
                if label == "e-mail address" and match.group(0).endswith(NOREPLY_SUFFIX):
                    continue
                found.setdefault(label, []).append(f"{path.relative_to(root)}: {match.group(0)[:12]}...")
    return found


def scan_files(root):
    problems = []
    for path in tracked_files(root):
        if path.name in BANNED_NAMES:
            problems.append(f"{path.name} must not be in the repository")
        if path.stat().st_size > MAX_FILE_BYTES:
            problems.append(f"{path.name} is over {MAX_FILE_BYTES} bytes")
        if path.suffix in BANNED_SUFFIXES:
            problems.append(f"{path.name} has a banned suffix")
        if path.suffix in MEDIA_MAGIC:
            offset, magic = MEDIA_MAGIC[path.suffix]
            if path.read_bytes()[offset : offset + len(magic)] != magic:
                problems.append(f"{path.name} does not start like a {path.suffix[1:]} file")
    return problems


def scan_history(root):
    out = subprocess.run(["git", "log", "--format=%H%n%ae%n%ce%n%B%x00"], cwd=root, capture_output=True, text=True)
    if out.returncode != 0:
        return None
    problems = []
    for entry in out.stdout.split("\x00"):
        if not entry.strip("\n"):
            continue
        commit, author, committer, message = entry.lstrip("\n").split("\n", 3)
        for role, email in (("author", author), ("committer", committer)):
            if not (email.endswith(NOREPLY_SUFFIX) or email == NOREPLY_ALIAS):
                problems.append(f"{commit} {role} address outside the no-reply form")
        problems += [f"{commit} {word!r} in a commit message" for word in FORBIDDEN_WORDS if word in message.lower()]
    return problems


# ---------------------------------------------------------------- this repository

def test_there_are_files_to_check():
    assert len(tracked_files(ROOT)) > 10


def test_forbidden_words_appear_nowhere():
    assert scan_words(ROOT) == {}


def test_the_vendor_word_exemption_covers_only_named_catalog_files():
    for name in VENDOR_WORD_EXEMPT_FILES:
        path = Path(name)
        assert path.parent == Path("onism/data") and path.name.startswith("catalog-") and path.suffix == ".json", name
        assert "*" not in name and (ROOT / path).is_file(), name
    assert VENDOR_WORD_EXEMPT_FILES and len(VENDOR_WORD_EXEMPT_FILES) <= 2


def test_forbidden_patterns_appear_nowhere():
    assert scan_patterns(ROOT) == {}


def test_no_data_files_secrets_or_large_files_are_tracked():
    assert scan_files(ROOT) == []


def check_history(root):
    problems = scan_history(root)
    if problems is None:
        pytest.skip("no commits yet")
    # GitHub published the author address when merging PR #6. Keep reporting it
    # until history is cleaned. Every other finding, including new merges, fails.
    published = "3a0091d532c9f5ea4d7dd086685d591a25f4a7c6 author address outside the no-reply form"
    if published in problems:
        warnings.warn(published)
        problems.remove(published)
    assert problems == []


def test_no_new_personal_addresses_or_forbidden_messages_in_history():
    check_history(ROOT)


def test_the_remote_url_carries_no_credentials():
    out = subprocess.run(["git", "config", "--get-regexp", r"^remote\..*\.url$"], cwd=ROOT, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        authority = line.split(maxsplit=1)[1].split("://", 1)[-1].split("/", 1)[0]
        assert "@" not in authority, "the remote URL contains credentials"


# ---------------------------------------------------------------- the scans can fail

def git(root, *args, **kw):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, **kw)


@pytest.fixture
def planted(tmp_path):
    root = tmp_path / "planted"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "someone")
    git(root, "config", "user.email", "someone" + "@" + "example.org")
    files = {
        "words.txt": " ".join(FORBIDDEN_WORDS),
        "patterns.txt": "\n".join(
            [
                "someone" + "@" + "example.org",
                "host 10." + "1.2.3 here",
                "hf_" + "a" * 30,
                "ghp_" + "b" * 30,
                "sk-" + "c" * 30,
                "AKIA" + "D" * 16,
                "-----BEGIN " + "RSA PRIVATE KEY-----",
                "session_" + "e" * 20,
            ]
        ),
        "matrix.csv": "a,b\n",
        "table.parquet": "x",
    }
    for name, body in files.items():
        (root / name).write_text(body, encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "work\n\n" + FORBIDDEN_WORDS[2] + ": a name")
    return root


def test_the_word_scan_finds_every_planted_word(planted):
    assert set(scan_words(planted)) == set(FORBIDDEN_WORDS)


def test_the_pattern_scan_finds_every_planted_pattern(planted):
    assert set(scan_patterns(planted)) == set(FORBIDDEN_PATTERNS)


def test_the_file_scan_finds_planted_data_files(planted):
    problems = scan_files(planted)
    assert any("matrix.csv" in p for p in problems) and any("parquet" in p for p in problems)


def test_the_history_scan_finds_a_personal_address_and_a_trailer(planted):
    problems = scan_history(planted)
    assert all("@" not in problem for problem in problems)
    assert any("author address outside the no-reply form" in p for p in problems)
    assert any("committer address outside the no-reply form" in p for p in problems)
    assert any("commit message" in p for p in problems)


def test_a_new_merge_with_a_personal_author_address_still_fails(tmp_path):
    root = tmp_path / "merge"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "someone")
    git(root, "config", "user.email", "someone" + NOREPLY_SUFFIX)
    git(root, "commit", "-q", "--allow-empty", "-m", "first")
    git(root, "checkout", "-qb", "topic")
    git(root, "commit", "-q", "--allow-empty", "-m", "second")
    git(root, "checkout", "-q", "-")
    git(root, "-c", "author.email=someone" + "@" + "example.org", "merge", "--no-ff", "-m", "Merge pull request #6", "topic")
    assert len(scan_history(root)) == 1
    with pytest.raises(AssertionError, match="author address outside the no-reply form"):
        check_history(root)


def test_a_clean_repository_passes_all_scans(tmp_path):
    root = tmp_path / "clean"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "nmayp")
    git(root, "config", "user.email", "1234+nmayp" + NOREPLY_SUFFIX)
    (root / "a.txt").write_text("nothing to see: version 1.2.3, ratio 0.20073937405575484\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "first")
    assert scan_words(root) == {} and scan_patterns(root) == {} and scan_files(root) == [] and scan_history(root) == []


def planted_media(tmp_path, name, header, hidden):
    root = tmp_path / "media"
    root.mkdir()
    git(root, "init", "-q")
    (root / name).write_bytes(header + b"\x00\x01\xff\xfe" + hidden + b"\x00\x02")
    return root


def test_the_scans_read_strings_inside_a_gif_or_an_mp4(tmp_path):
    word = FORBIDDEN_WORDS[0].encode()
    token = ("ghp_" + "b" * 30).encode()
    gif = planted_media(tmp_path, "demo.gif", b"GIF89a", b" see " + word + b" and " + token + b" ")
    assert scan_words(gif) == {FORBIDDEN_WORDS[0]: ["demo.gif"]}
    assert set(scan_patterns(gif)) == {"GitHub token"}
    assert scan_files(gif) == []


def test_a_media_file_must_start_like_its_name_says(tmp_path):
    root = planted_media(tmp_path, "clip.mp4", b"not a video at all", b"")
    assert any("clip.mp4" in p and "does not start like" in p for p in scan_files(root))


def test_a_clean_media_file_passes_every_scan(tmp_path):
    root = planted_media(tmp_path, "clip.mp4", b"\x00\x00\x00\x18ftypisom", b"Lavc libx264 handler VideoHandler")
    assert scan_words(root) == {} and scan_patterns(root) == {} and scan_files(root) == []


def test_every_bundled_data_file_is_tracked():
    """A local ignore rule once hid onism/data/label-precision.json, so the pushed package lacked it."""
    import shutil
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        return
    tracked = set(subprocess.run(["git", "ls-files", "onism/data"], cwd=ROOT, capture_output=True, text=True).stdout.split())
    on_disk = {f"onism/data/{p.name}" for p in (ROOT / "onism" / "data").glob("*") if p.is_file()}
    assert on_disk - tracked == set(), "untracked bundled data: " + ", ".join(sorted(on_disk - tracked))


def test_the_exemption_is_narrow(planted):
    """A vendor word is found in any file but a named catalog file; the catalog files still fail on every other word."""
    exempt = next(iter(VENDOR_WORD_EXEMPT_FILES))
    (planted / "onism" / "data").mkdir(parents=True)
    (planted / exempt).write_text(" ".join(VENDOR_WORDS), encoding="utf-8")
    (planted / "onism" / "data" / "catalog-other.json").write_text(VENDOR_WORDS[0], encoding="utf-8")
    git(planted, "add", "-A")
    found = scan_words(planted)
    assert exempt not in found.get(VENDOR_WORDS[0], []) and exempt not in found.get(VENDOR_WORDS[1], [])
    assert "onism/data/catalog-other.json" in found[VENDOR_WORDS[0]] and "words.txt" in found[VENDOR_WORDS[0]]
    (planted / exempt).write_text(" ".join(FORBIDDEN_WORDS), encoding="utf-8")
    other = [w for w in FORBIDDEN_WORDS if w not in VENDOR_WORDS]
    assert all(exempt in scan_words(planted)[w] for w in other)
