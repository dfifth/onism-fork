"""Bundled public benchmark table: lookup, validation and conservative comparison. No network.

The table (`onism/data/benchmarks-*.json`) is built by `bench/advisor_bench/refresh.py` from public leaderboards whose
licenses allow redistribution of aggregate scores. Every score row carries its source, and every catalog model gets a
score only through an exact, unique name rule. This module never guesses a model name and never invents a score.

A comparison is usable only when the candidate and the incumbent both have one unambiguous score on the same
protocol for at least `min_benchmarks` relevant benchmarks. Anything else is reported as context or refused, with
the reason. A public score is not a quality claim about the user's own work.
"""
import hashlib
import json
from pathlib import Path

from .errors import ConfigError

SCHEMA = 1
BUNDLED = Path(__file__).with_name("data") / "benchmarks-2026-12-17.json"
CATALOG = Path(__file__).with_name("data") / "catalog-2026-12-14.json"
MAX_BYTES = 4 << 20
MAX_ROWS = 20000


def _fail(message):
    raise ConfigError("Invalid benchmark table: " + message)


def _text(value, name, empty=False):
    if not isinstance(value, str) or (not value and not empty) or len(value) > 600:
        _fail(f"{name} must be a short string")
    return value


def validate(table):
    """Check structure and provenance. Raises ConfigError. Returns the table unchanged."""
    if not isinstance(table, dict) or table.get("schema") != SCHEMA or table.get("kind") != "public_benchmark_table":
        _fail("expected schema 1 of kind public_benchmark_table")
    for key in ("version", "retrieved"):
        _text(table.get(key), key)
    sources, benchmarks, families = table.get("sources"), table.get("benchmarks"), table.get("families")
    if not all(isinstance(x, dict) and x for x in (sources, benchmarks, families)):
        _fail("sources, benchmarks and families are required")
    for sid, s in sources.items():
        if not isinstance(s, dict):
            _fail(f"source {sid}")
        for key in ("name", "url", "license", "retrieved"):
            _text(s.get(key), f"source {sid} {key}")
    for bid, b in benchmarks.items():
        if not isinstance(b, dict) or b.get("source") not in sources:
            _fail(f"benchmark {bid} needs a listed source")
        _text(b.get("name"), f"benchmark {bid} name")
        if b.get("higher_is_better") is not True:
            _fail(f"benchmark {bid}: only higher-is-better success rates are supported")
    seen = {}
    for fid, f in families.items():
        if not isinstance(f, dict) or not isinstance(f.get("labels"), list) or not isinstance(f.get("benchmarks"), list):
            _fail(f"family {fid}")
        if (type(f.get("min_benchmarks")) is not int or f["min_benchmarks"] < 1
                or any(b not in benchmarks for b in f["benchmarks"]) or not f["benchmarks"]):
            _fail(f"family {fid} lists an unknown benchmark or an invalid minimum")
        for label in f["labels"]:
            if not isinstance(label, str) or label in seen:
                _fail(f"task label {label!r} must map to one family")
            seen[label] = fid
    rows = table.get("scores")
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        _fail("scores must be a list")
    for r in rows:
        if (not isinstance(r, dict) or set(r) - {"m", "b", "v", "s", "p", "r"} or r.get("b") not in benchmarks
                or not isinstance(r.get("m"), str) or not r["m"]
                or type(r.get("v")) not in (int, float) or not 0 <= r["v"] <= 1
                or not isinstance(r.get("r"), str)
                or any(not isinstance(r.get(k, ""), str) for k in ("s", "p"))):
            _fail("each score needs m (model id), b (benchmark), v (fraction 0-1) and r (source name)")
    return table


def load(path=None):
    """Read and validate a table. The bundled table is used when no file is named."""
    path = Path(path) if path else BUNDLED
    try:
        if path.stat().st_size > MAX_BYTES:
            _fail("file is larger than 4 MiB")
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ConfigError(f"Cannot read benchmark table {path.name}: {type(exc).__name__}") from exc
    validate(table)
    return index(table)


REF = "catalog#"


def catalog_ref(model_id):
    """A stable reference to a catalog id that the table may not spell out (see bench/advisor_bench/build.py)."""
    return REF + hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16]


def _catalog_ids():
    try:
        snapshot = json.loads(CATALOG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e["id"] for e in snapshot.get("hosted", []) + snapshot.get("open_weights", []) if isinstance(e, dict) and e.get("id")]


def index(table):
    """Attach lookup maps without changing the serialisable content. Hashed catalog references are resolved to their ids."""
    refs = {catalog_ref(i): i for i in _catalog_ids()} if any(r["m"].startswith(REF) for r in table["scores"]) else {}
    rows = [dict(r, m=refs.get(r["m"], r["m"])) for r in table["scores"]]
    table = dict(table, scores=rows)
    by_model = {}
    for r in table["scores"]:
        by_model.setdefault((r["m"], r["b"]), []).append(r)
    labels = {label: fid for fid, f in table["families"].items() for label in f["labels"]}
    table["_by_model"], table["_labels"] = by_model, labels
    return table


def family_of(table, task):
    return table["_labels"].get(task)


def _distinct(rows):
    return sorted({(r.get("s", ""), r.get("p", ""), r["v"]) for r in rows})


def _source_line(table, ids):
    return [dict(id=i, name=table["sources"][i]["name"], url=table["sources"][i]["url"],
                 license=table["sources"][i]["license"], retrieved=table["sources"][i]["retrieved"]) for i in sorted(ids)]


def compare(table, task, candidate, incumbent):
    """Public scores for a candidate and an incumbent on the benchmarks mapped to this task label.

    status: no_family (the label maps to no benchmark), no_scores (neither model has a bundled score),
            insufficient (too few comparable benchmarks), usable.
    """
    fid = family_of(table, task)
    if fid is None:
        return dict(status="no_family", task=task, reason=f"No bundled benchmark is mapped to the task label '{task}'.")
    family = table["families"][fid]
    rows, ambiguous, used = [], [], set()
    for bid in family["benchmarks"]:
        c = table["_by_model"].get((candidate, bid), [])
        i = table["_by_model"].get((incumbent, bid), [])
        name = table["benchmarks"][bid]["name"]
        if not c and not i:
            continue
        entry = dict(benchmark=bid, name=name, candidate=None, incumbent=None, gap=None, note=None)
        for side, group in (("candidate", c), ("incumbent", i)):
            distinct = _distinct(group)
            if len(distinct) == 1:
                entry[side] = distinct[0][2]
            elif distinct:
                lo, hi = min(d[2] for d in distinct), max(d[2] for d in distinct)
                entry[side + "_range"] = [lo, hi]
        used.add(table["benchmarks"][bid]["source"])
        if not c or not i:
            entry["note"] = "only one of the two models has a bundled score"
        elif entry["candidate"] is None or entry["incumbent"] is None:
            entry["note"] = "scores differ by setting or harness, so no single score can be chosen"
            ambiguous.append(bid)
        elif _distinct(c)[0][1] != _distinct(i)[0][1]:
            entry["note"] = "different evaluation protocols (shots, harness or version), not comparable"
        else:
            entry["gap"] = entry["candidate"] - entry["incumbent"]
        rows.append(entry)
    if not rows:
        return dict(status="no_scores", family=fid, task=task,
                    reason="Neither model has a bundled public score on a benchmark mapped to this task.")
    usable = [r for r in rows if r["gap"] is not None]
    out = dict(family=fid, task=task, rows=rows, sources=_source_line(table, used),
               version=table["version"], retrieved=table["retrieved"],
               min_benchmarks=family["min_benchmarks"], mapping=family.get("rationale", ""))
    if len(usable) < family["min_benchmarks"]:
        out.update(status="insufficient",
                   reason=f"{len(usable)} comparable benchmark(s); at least {family['min_benchmarks']} are required.")
        return out
    mc = sum(r["candidate"] for r in usable) / len(usable)
    mi = sum(r["incumbent"] for r in usable) / len(usable)
    gaps = [r["gap"] for r in usable]
    out.update(status="usable", n_benchmarks=len(usable), candidate_mean=mc, incumbent_mean=mi, gap=mc - mi,
               gap_range=[min(gaps), max(gaps)], sign_agrees=all(g >= 0 for g in gaps) or all(g <= 0 for g in gaps))
    return out
