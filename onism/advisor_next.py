"""`onism next`: what is still open in an answer, and exactly what would settle it. Reads a report; runs nothing.

Every part Onism could not settle names the public score it lacks and the result that would flip it. A test on your own
requests can settle it sooner; it is shown as an option, with its command, and never run from here.
"""
import json
import textwrap
from pathlib import Path

from . import advisor_report
from .errors import ConfigError

MAX_REPORT = 32 << 20


def register(sub):
    n = sub.add_parser("next", help="what is still open in the answer, and what would settle it (reads a report, runs nothing)")
    n.add_argument("report", nargs="?", type=Path,
                   help="an analyze output folder or its report.json (default: the newest onism-report-* folder here)")
    n.set_defaults(func=run)


def _find(path):
    if path is None:
        folders = sorted(Path().glob("onism-report-*"), key=lambda p: p.stat().st_mtime)
        if not folders:
            raise ConfigError("No report found here. Add --next to onism analyze, or pass a saved --out folder to onism next.")
        path = folders[-1]
    path = path / "report.json" if path.is_dir() else path
    if not path.is_file():
        raise ConfigError(f"No report.json at {path}. Pass the folder that onism analyze wrote (its --out).")
    if path.stat().st_size > MAX_REPORT:
        raise ConfigError("That report is too large to be one Onism wrote")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError(f"Cannot read {path} as an Onism report") from exc
    if not isinstance(report, dict) or "answer" not in report:
        raise ConfigError(f"{path} is not an Onism report (no answer in it); run onism analyze again with this version")
    return report


def verify_lines(report):
    """The check that measures each "run your own model" answer before anything changes."""
    out = []
    for name, t in advisor_report.verify_items(report):
        out += ["", f"Before you switch {name}: check {t['task']} on your own requests (it runs a model, and shows a preview first):"]
        out += ["     " + c for c in (t.get("pull"), t["command"], t["then"]) if c]
        out.append(f"   Result: {t['flips']}.")
    return out


def lines(report):
    items = advisor_report.open_items(report)
    out = ["ONISM NEXT", "", "The answer: " + str(report.get("answer") or "")]
    if not items:
        if report.get("stats", {}).get("requests") == 0:
            out += ["", "Add a history with individual requests to check which tasks could move."]
        elif advisor_report.verify_items(report):
            out += verify_lines(report)
        else:
            out += ["", "Nothing is left open in the routing checks. Verify quality and cost on your own work before switching."]
        return out
    out += ["", f"{len(items)} {'part is' if len(items) == 1 else 'parts are'} still open. Until each is settled it stays on the "
                "model you use now."]
    for i, (name, item) in enumerate(items, 1):
        what = "the helper for its long tool outputs" if item["about"] == "helper" else f"your {item['about']} requests"
        out += ["", f"{i}. {name}: {what}"]
        if item.get("conflict"):
            out.append(f"   Public evidence disagrees: {item['missing']}.")
            out.append(f"   It flips {item['public']}.")
        else:
            out.append(f"   Missing on public tests: {item['missing']}.")
            out.append(f"   It flips when one is published: {item['public']}.")
        out.append("   To pick up newer public scores: install a newer Onism, or from a clone run python "
                   "bench/advisor_bench/refresh.py --raw data/advisor_bench and pass the new table with --benchmarks.")
        t = item.get("test")
        if t:
            build = f" The build is {t['build']}." if t.get("build") else ""
            out.append("   Or settle it now on your own requests (optional; it runs a model, and shows a preview first):")
            out += ["     " + c for c in (t.get("pull"), t["command"], t["then"]) if c]
            out.append(f"   Result: {t['flips']}.{build}")
    return out + verify_lines(report)


def run(args):
    return show(_find(args.report))


def show(report):
    """Print the same guidance from the current analysis or an explicit export."""
    for x in lines(report):
        lead = x[:len(x) - len(x.lstrip())]
        if advisor_report.is_command(x):
            print(x)
            continue
        print("\n".join(textwrap.wrap(advisor_report._plain(x), width=78, initial_indent=lead, subsequent_indent=lead + "  ",
                                      break_on_hyphens=False)) if x else "")
    return 0
