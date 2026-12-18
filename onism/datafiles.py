"""Find the bundled data snapshots in onism/data, which are named <stem>-YYYY-MM-DD.json.

Code asks for a stem and gets the newest file of that stem. A data refresh then only adds a newer file and removes the
old one: no module names a date. A stem matches exactly, so `catalog` never picks up `catalog-gguf-...`. Nothing here
reads the network or anything outside the package's data folder.
"""
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
_DATED = re.compile(r"^(?P<stem>[a-z0-9-]+?)-(?P<date>\d{4}-\d{2}-\d{2})\.json$")


def dated(stem, folder=None):
    """Every snapshot of one stem, oldest first, as [(date, path)]."""
    out = []
    for path in Path(folder or DATA).glob(f"{stem}-*.json"):
        match = _DATED.match(path.name)
        if match and match["stem"] == stem:
            out.append((match["date"], path))
    return sorted(out)


def latest(stem, folder=None):
    """The newest snapshot of one stem, or None when there is none."""
    files = dated(stem, folder)
    return files[-1][1] if files else None


def stems(folder=None):
    """{stem: [dates]} for every dated snapshot in the folder."""
    out = {}
    for path in sorted(Path(folder or DATA).glob("*.json")):
        match = _DATED.match(path.name)
        if match:
            out.setdefault(match["stem"], []).append(match["date"])
    return out
