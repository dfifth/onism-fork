"""Onism's answer as a band: a few lines, or one, that a terminal, a status line or an app can keep in view.

`onism analyze ... --band FILE` saves the answer's band beside the usual output, and the whole report beside the band
(band.json, band.md); `onism band` shows the band: the answer and its plan, step by step (the default), one line for a
status line or a shell prompt (`--line`), JSON for an app or an editor (`--json`), or the whole report (`--report`).
`onism band --demo` shows the demo's answer and reads none of your files.

Every word is read from the report; nothing is recomputed. The band file holds the answer's headline, its kind, how sure
it is and why (one sentence), its plan (the first sentence of each step, or of each reason), the two monthly costs it compares, a mix's saving and
the command to run next: no prompts, no outputs and no file paths. It does name models and amounts, so keep it, and the
report beside it, as private as the report.
"""

import json
import os
import re
import shutil
import sys
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from . import __version__, advisor_report
from .errors import ConfigError

KIND = "onism-band"
VERSION = 1
ENV = "ONISM_BAND"
OLD_DAYS = 30
FILL, TRACK = "━", "─"

# The website's look (onism.online), kept to its bones: the words bold in the terminal's own black or white, with blank
# rows between them, and red only for a few marks (the colon of o:, the dot before what to run next, the answer's bar).
RED = (208, 38, 32)
DOT = "●"
MARK = "O: ONISM"

# The band's one drawing, in red braille dots, kept to a corner: a butterfly, and a smaller one flying off beside it.
# Blank cells are the empty braille cell, so the rows line up whatever the font.
FLIGHT = ("⠸⣿⣿⣿⣦⡀⢀⣴⣿⣿⣿⠇" + "⠀" * 8, "⠀⠈⠻⠿⣿⣿⣿⣿⠿⠟⠁⠀⠀⠀⠸⢿⣿⣿⡿⠇",
          "⠀⠀⢀⣴⣶⢿⡿⣶⣦⡀⠀⠀⠀⠀⠀⠴⢿⡿⠦⠀", "⠀⠀⠘⠟⠋⠀⠀⠙⠻⠃⠀⠀" + "⠀" * 8)

LABELS = {"frontier": "KEEP", "own": "RUN YOUR OWN", "split": "SPLIT", "hybrid": "HYBRID", "measure first": "MEASURE FIRST"}
ORDER = ("measure first", "hybrid", "split", "own", "frontier")   # a verdict's first words, longest match first


def _verdict(text):
    return next((key for key in ORDER if str(text).startswith(key)), None)


def _costs(w):
    """The two monthly costs the answer compares, as the "How sure" line reads them (advisor_confidence._cost): what the
    covered work costs you now, and what running it yourself costs. None on a fixed plan or when either is unknown."""
    bill, machine = w.get("billing") or {}, w.get("machine") or {}
    kept = (w.get("plain") or {}).get("kept_hosted")
    if not bill and kept:
        bill = dict(basis="fixed plan" if kept["fixed"] else "metered", avoidable=kept["cost"], local_monthly=kept["owning"])
    if not bill or bill.get("basis") == "fixed plan":
        return None
    now = bill.get("covered_api") if bill.get("basis") == "list estimate" else bill.get("avoidable")
    other = bill.get("local_monthly") if bill.get("local_monthly") is not None else (machine.get("cheapest") or {}).get("monthly")
    if now is None or other is None or now <= 0:
        return None
    return dict(now=_cents(now), yourself=_cents(other))


def _cents(x):
    """Half-cents round up, as everywhere in the report, so the band's amounts read as the answer's own."""
    return float(Decimal(str(round(x, 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


# The steps of the plan, or the reasons, as the plain summary lists them under one of these heads.
PLAN_HEADS = ("Your plan, from your logs:", "Why:")
# A step's own lines end where its reasons begin.
_ASIDE = re.compile(r"(Why|Also|Not|Only|Public|What it does)\b")


def _sentence(words):
    """The first sentence of `words`."""
    end = re.search(r"(?<=[.!?])\s+(?=[A-Z])", words)
    return words[:end.start()] if end else words


def plan(rows):
    """The plan in the plain summary's rows: its head without the colon and the first sentence of each step. A step
    that only names choices (Which helper:) gets the first sentence of each choice after it. None without a plan."""
    at = next((i for i, row in enumerate(rows) if row.strip() in PLAN_HEADS), None)
    if at is None:
        return None
    steps, step, choice = [], None, None
    for row in rows[at + 1:]:
        if not row.strip():
            break
        if m := re.match(r"  (\d+)\. (.*)$", row):
            step, choice = dict(own=[m.group(2)], choices=[], open=True), None
            steps.append(step)
        elif step is None:
            break
        elif m := re.match(r" {5}[a-z]\. (.*)$", row):
            choice = [m.group(1)]
            step["choices"].append(choice)
            step["open"] = False
        elif _ASIDE.match(row.strip()):
            step["open"], choice = False, None
        elif choice is not None:
            choice.append(row.strip())
        elif step["open"]:
            step["own"].append(row.strip())
    out = []
    for step in steps:
        words = _sentence(" ".join(step["own"]))
        if step["choices"] and words.endswith(":"):
            picks = [re.sub(r"^(\w+): ", lambda m: m.group(1).lower() + " ", _sentence(" ".join(c)).rstrip("."))
                     for c in step["choices"]]
            words = f"{words} {'; '.join(picks)}."
        out.append(words)
    return dict(title=rows[at].strip().rstrip(":"), steps=out) if out else None


def why(rows):
    """Why the answer holds, in one sentence: what the plain summary says after "How sure: LEVEL." None without it."""
    at = next((i for i, row in enumerate(rows) if row.startswith("How sure:")), None)
    if at is None:
        return None
    words = []
    for row in rows[at:]:
        if not row.strip():
            break
        words.append(row.strip())
    said = re.sub(r"^How sure: [^.]*\.\s*", "", " ".join(words))
    return _sentence(said) or None


def summarize(report, demo=False, today=None):
    """The band for a report, or one that says there is no answer yet."""
    d = report.get("own_or_frontier") or {}
    workflows = d.get("workflows") or []
    created = (today or datetime.now(timezone.utc).date()).isoformat()
    band = dict(kind=KIND, version=VERSION, onism=__version__, created=created, demo=bool(demo),
                requests=(report.get("stats") or {}).get("requests", 0), verdict=None, label="NO ANSWER YET",
                headline=report.get("answer") or "No answer yet.", sure=None, why=None, plan=None, costs=None,
                saving=None, next=None)
    if not workflows:
        return band
    main = workflows[0]
    parts = main.get("parts") or []
    # Agent jobs judged in parts follow the planner's mix, as the plain summary's headline does.
    mixed = next((x for x in parts if str(x.get("verdict", "")).startswith("hybrid") and x.get("offload")), None)
    verdict = "hybrid" if mixed else _verdict(main.get("verdict"))
    plain = advisor_report.plain_summary(report)
    # The answer's first paragraph: the plain summary comes wrapped for a terminal, one line of text per item.
    first = []
    for row in plain[2:]:
        if not row.strip():
            break
        first.append(row.strip())
    headline = " ".join(first) or d.get("summary") or band["headline"]
    offload = main.get("offload") or (mixed or {}).get("offload") or {}
    saving = offload.get("saved_share") if verdict == "hybrid" else None
    items = advisor_report.verify_items(report)
    after = items[0][1]["command"] if items else (advisor_report.setup_command(offload) if verdict == "hybrid" and offload else None)
    band.update(verdict=verdict, label=LABELS.get(verdict, str(main.get("verdict", "")).upper()), headline=headline,
                sure=(main.get("confidence") or {}).get("level"), why=why(plain), plan=plan(plain), costs=_costs(main),
                saving=[round(x, 4) for x in saving] if saving else None, next=after)
    return band


def save(path, band):
    """Write the band to `path`, replacing an earlier one in one step, so a status line never reads half a file."""
    path = Path(path).expanduser()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(band, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(part, path)
    except OSError as exc:
        raise ConfigError(f"Could not write the band to {path}: choose a writable file for --band") from exc


def report_path(path):
    """Where the whole report goes beside a band file: band.json, band.md."""
    path = Path(path).expanduser()
    return path.with_name(path.stem + ".md") if path.suffix != ".md" else path.with_name(path.name + ".report.md")


def save_report(path, markdown):
    """Write the whole report beside the band at `path`, in one step as the band is."""
    to = report_path(path)
    try:
        to.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        part = to.with_name(to.name + ".part")
        part.write_text(markdown if markdown.endswith("\n") else markdown + "\n", encoding="utf-8")
        os.replace(part, to)
    except OSError as exc:
        raise ConfigError(f"Could not write the report to {to}: choose a writable file for --band") from exc
    return to


def load(path):
    try:
        band = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"No band at {path}. Write one with onism analyze ... --band {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{path} is not a band file. Write one with onism analyze ... --band FILE") from exc
    if not isinstance(band, dict) or band.get("kind") != KIND:
        raise ConfigError(f"{path} is not a band file. Write one with onism analyze ... --band FILE")
    if band.get("version") != VERSION:
        raise ConfigError(f"{path} was written by another Onism version. Run onism analyze ... --band {path} again")
    return band


def age(band, today=None):
    """Days since the band was written, or None when its date cannot be read."""
    try:
        made = date.fromisoformat(band.get("created") or "")
    except (TypeError, ValueError):
        return None
    return ((today or datetime.now(timezone.utc).date()) - made).days


def caps(words):
    """Every word with its first letter in capitals, as the band writes its words. Commands, and names with a digit in
    them such as gpt-5.6-luna or small:8b, are left as they are typed."""
    return re.sub(r"(^|[\s(\"'])([a-z]\S*)",
                  lambda m: m.group(1) + (m.group(2) if re.search(r"\d", m.group(2)) else m.group(2)[0].upper() + m.group(2)[1:]),
                  words)


def title(label):
    """The answer's name with each word capitalized: RUN YOUR OWN → Run Your Own."""
    return caps(label.lower())


def _wrap(words, n):
    out, cur = [], ""
    for word in words.split():
        if cur and len(cur) + 1 + len(word) > n:
            out.append(cur); cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    return out + ([cur] if cur else [])


# Onism's own commands, and pip's install: a sentence keeps one of these as it is typed, with what goes on it.
COMMANDS = {"onism": {"demo", "analyze", "refresh-prices", "refresh-catalog", "band", "cloud-steps", "next", "ledger",
                      "check-quality", "check-helper", "condense", "setup-helper"}, "pip": {"install"}}
# Onism's flags that take no value: the word after one is the sentence again.
SWITCHES = {"--demo", "--line", "--json", "--report", "--help", "-h", "--version", "--hosted"}


def _on_command(word, before):
    """A word that goes on a command after its subcommand: `...`, a flag, a FILE placeholder, a path or a model name, or
    a plain word right after a flag that takes a value, or after `install`."""
    return (word == "..." or re.fullmatch(r"--?[\w-]+", word) or re.fullmatch(r"[A-Z][A-Z_]*", word) or re.search(r"[/.:]", word)
            or (re.fullmatch(r"[a-z][\w-]*", word) and ((before.startswith("-") and before not in SWITCHES) or before == "install")))


def say(words):
    """A sentence for the band: every word capitalized as `caps` does, but a command in it (onism or pip, its subcommand
    and what goes on it, up to a comma or the sentence's end) kept exactly as it is typed."""
    words, out, i = words.split(" "), [], 0
    while i < len(words):
        if words[i] in COMMANDS and i + 1 < len(words) and words[i + 1].rstrip(",;.") in COMMANDS[words[i]]:
            out += words[i:i + 2]
            i += 1
            while not words[i].endswith((",", ";", ".")) and i + 1 < len(words):
                raw = words[i + 1]
                word = raw if raw == "..." else raw.rstrip(",;.")
                if not _on_command(word, words[i]):
                    break
                out.append(raw)
                i += 1
        else:
            out.append(caps(words[i]))
        i += 1
    return " ".join(out)


def steps(band):
    """The plan's steps the band lists: the command to run next has a line of its own, so the step that only names it
    is left out."""
    p = band.get("plan") or {}
    after = band.get("next")
    return [x for x in p.get("steps") or [] if not (after and after in x and x.endswith(after))]


def heading(title):
    """The plan's head as the band writes it: the report's reasons, under "Why", are the band's Reasons, since the band's
    Why line says why in one sentence."""
    return "Reasons" if title == "Why" else title


def notes(band):
    """What the title line says after O: ONISM: the kind of answer, how sure, and whether it is the demo."""
    return ([title(band["label"])] + ([f"How Sure: {caps(band['sure'])}"] if band.get("sure") else [])
            + (["Demo, Invented Data"] if band.get("demo") else []))


def text(band, color=False, today=None, columns=80):
    """The band: O: ONISM with the kind of answer and how sure; why, in one sentence; the plan, step by step (or the
    headline, for a band file without one); what to run next; and the answer's date with where the whole report is. Each part two blank rows from
    the next. In color, in a terminal of 84 columns or more, the butterflies sit to the right of the rows under the mark."""
    drawn = color and columns >= 84
    bold = (lambda t: f"\033[1m{t}\033[0m" if t else t) if color else (lambda t: t)
    red = (lambda t: f"\033[1;38;2;{RED[0]};{RED[1]};{RED[2]}m{t}\033[0m" if t else t) if color else (lambda t: t)
    gap = ["", ""]
    out = [bold("O") + red(":") + bold(" ONISM   " + " · ".join(notes(band))), *gap]
    p, listed = band.get("plan"), steps(band)
    room = max(20, min(76, columns))
    if band.get("why"):
        out += [bold(t) for t in _wrap(say(f"Why: {band['why']}"), min(room, columns - (24 if drawn else 0)))] + gap
    if p and listed:
        out += [bold(say(heading(p["title"]))), ""]
        for i, step in enumerate(listed, 1):
            for j, row in enumerate(_wrap(say(step), room - 3)):
                out.append((red(f"{i:<3}") if j == 0 else "   ") + bold(row))
    else:
        out += [bold(t) for t in _wrap(say(band["headline"]), min(room, columns - (24 if drawn else 0)))]
    if band.get("next"):
        out += [*gap, f"{red(DOT)} {bold(band['next'])}"]
    days = age(band, today)
    when = f"Report From {band.get('created')}" + (f", {days} Days Ago" if days and days > 1 else "")
    out += [*gap, bold(f"{when} · {band.get('requests', 0):,} Requests · " + (
        "Refresh It With onism analyze ... --band FILE" if days is not None and days >= OLD_DAYS else "All Of It: onism band --report"))]
    if drawn and len(out) >= 1 + len(FLIGHT):
        seen = lambda t: len(re.sub(r"\033\[[0-9;]*m", "", t))
        at = max(max(seen(t) for t in out[1:1 + len(FLIGHT)]) + 4, min(columns - len(FLIGHT[0]) - 2, 80))
        for i, row in enumerate(FLIGHT, start=1):
            out[i] += " " * (at - seen(out[i])) + red(row)
    return "\n".join(out)


def line(band, today=None):
    """One line for a status line, a terminal multiplexer or a shell prompt: O: ONISM, the answer, how sure, the plan's
    first step up to its colon, and the answer's age once it is 30 days old."""
    parts = [MARK + (" Demo" if band.get("demo") else ""), title(band["label"])]
    if band.get("sure"):
        parts.append(caps(band["sure"]))
    first = (steps(band) or [""])[0]
    if ":" in first:
        parts.append(say(first.split(":")[0]))
    days = age(band, today)
    if days is not None and days >= OLD_DAYS:
        parts.append(f"{days} Days Old")
    return " · ".join(parts)


def register(sub):
    b = sub.add_parser("band", help="show Onism's last answer as a band, for a terminal, a status line or an app")
    b.add_argument("--from", dest="source", type=Path,
                   help=f"band file written by onism analyze --band (or set {ENV})")
    b.add_argument("--demo", action="store_true", help="show the demo's answer; reads none of your files")
    form = b.add_mutually_exclusive_group()
    form.add_argument("--line", action="store_true", help="one line, for a status line or a shell prompt")
    form.add_argument("--json", action="store_true", help="the band as JSON, for an app or an editor")
    form.add_argument("--report", action="store_true", help="the whole report the band came from, in Markdown")
    b.set_defaults(func=run)


def run(args):
    if args.demo:
        from . import advisor_demo
        report = advisor_demo.example_report()
        if args.report:
            print(advisor_report.markdown(report), end="")
            return 0
        band = summarize(report, demo=True)
    else:
        source = args.source or (Path(os.environ[ENV]) if os.environ.get(ENV) else None)
        source = source.expanduser() if source else None   # a path from a plugin's settings reaches here unexpanded
        if source is None:
            if args.line:   # a status line redraws often: a hint, not an error
                print(f"{MARK} · no answer yet: onism analyze --band FILE")
                return 0
            raise ConfigError(f"Say which answer to show: onism band --from FILE, or set {ENV}. Write one with "
                              "onism analyze ... --band FILE. onism band --demo shows invented data.")
        if args.line and not source.exists():
            print(f"{MARK} · no answer yet: onism analyze --band FILE")
            return 0
        band = load(source)
        if args.report:
            whole = report_path(source)
            try:
                print(whole.read_text(encoding="utf-8"), end="")
            except FileNotFoundError as exc:
                raise ConfigError(f"No report beside {source} yet. Write it with onism analyze ... --band {source}") from exc
            except (OSError, UnicodeError) as exc:
                raise ConfigError(f"Could not read the report at {whole}") from exc
            return 0
    if args.json:
        print(json.dumps(band, indent=2, allow_nan=False))
    elif args.line:
        print(line(band))
    else:
        columns = shutil.get_terminal_size((80, 24)).columns
        color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        print(text(band, color=color, columns=columns))
    return 0
