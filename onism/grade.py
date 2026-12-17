"""Graders for replay (stage 3). A candidate passes a call when its output agrees with the reference output.

Deterministic graders come first; a model-based judge (see `onism.judge`) is the last resort and is trusted only after
its agreement with human labels has been measured.

    exact          equal after trimming, collapsing whitespace and ignoring case
    json_equal     both parse as JSON and are equal as values (true is not 1; 1 is 1.0)
    json_fields    both parse as JSON and agree on the listed fields:   {"type": "json_fields", "fields": ["vendor", "total"]}
    number_close   both are numbers and close:                         {"type": "number_close", "rel_tol": 0.01, "abs_tol": 0}
    regex_extract  the same text is captured from both:                {"type": "regex_extract", "pattern": "answer: (.+)", "group": 1}
    judge          a named model decides; configured under `judge` in the settings

A grader is given by name (a string) or as an object with a `type`. A tolerance, a field list or a pattern changes
results, so none of them has a default.

When the candidate's output is the problem (not JSON, no number, no match, a field missing) the call fails. When the
reference is the problem (a logged output that is not JSON, not a number, with no match) nothing can be said about the
candidate: a ReplayError is raised and the call is recorded as an error, never as a pass or a failure.
"""

import json
import math
import re

from .errors import ConfigError, ReplayError

DETERMINISTIC = ("exact", "json_equal", "json_fields", "number_close", "regex_extract", "tool_calls")
GRADERS = DETERMINISTIC + ("judge",)

TOOL_COMPARE = ("names", "names_and_arguments")
TOOL_LINE = re.compile(r"^\[tool call\] (\S+)(?: (.*))?$")

_KEYS = {
    "exact": (),
    "json_equal": (),
    "json_fields": ("fields",),
    "number_close": ("rel_tol", "abs_tol"),
    "regex_extract": ("pattern", "group"),
    "tool_calls": ("compare",),
    "judge": (),
}


def normalize_spec(spec, where="grader"):
    """A grader name or object to a checked dict `{"type": ..., ...}`."""
    if isinstance(spec, str):
        spec = {"type": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        raise ConfigError(f"{where} must be a grader name or an object with a 'type'")
    kind = spec["type"]
    if kind not in GRADERS:
        raise ConfigError(f"unknown grader {kind!r} in {where}; choose one of {', '.join(GRADERS)}")
    extra = set(spec) - {"type"} - set(_KEYS[kind])
    if extra:
        raise ConfigError(f"{where}: grader {kind!r} does not take {sorted(extra)}")
    for key in _KEYS[kind]:
        if key not in spec:
            raise ConfigError(f"{where}: grader {kind!r} needs '{key}'")
    if kind == "json_fields":
        fields = spec["fields"]
        if not isinstance(fields, list) or not fields or not all(isinstance(f, str) and f for f in fields):
            raise ConfigError(f"{where}: 'fields' must be a non-empty list of field paths")
    if kind == "number_close":
        for key in ("rel_tol", "abs_tol"):
            value = spec[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or not math.isfinite(value):
                raise ConfigError(f"{where}: '{key}' must be a number >= 0")
    if kind == "tool_calls" and spec["compare"] not in TOOL_COMPARE:
        raise ConfigError(f"{where}: 'compare' must be one of {', '.join(TOOL_COMPARE)}")
    if kind == "regex_extract":
        try:
            compiled = re.compile(spec["pattern"])
        except (re.error, TypeError) as exc:
            raise ConfigError(f"{where}: 'pattern' is not a valid regular expression ({exc})") from exc
        group = spec["group"]
        if isinstance(group, bool) or not isinstance(group, int) or not 0 <= group <= compiled.groups:
            raise ConfigError(f"{where}: 'group' must be an integer from 0 to {compiled.groups} for this pattern")
    return dict(spec)


def tool_calls_of(text):
    """The tool calls of a rendered turn (`[tool call] NAME {json}` lines), as (name, arguments) pairs in text order.
    Arguments that are not JSON stay as their text, so they equal only themselves."""
    found = []
    for line in text.splitlines():
        match = TOOL_LINE.match(line)
        if match:
            raw = match.group(2) or "{}"
            try:
                found.append((match.group(1), json.loads(raw)))
            except ValueError:
                found.append((match.group(1), raw))
    return found


def _norm(text):
    return " ".join(text.split()).casefold()


def _same(a, b):
    """JSON equality that lets neither true equal 1 nor false equal 0, at any depth."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _parse_reference(reference):
    try:
        return json.loads(reference)
    except ValueError as exc:
        raise ReplayError("the reference output is not valid JSON, so this call cannot be graded") from exc


def _parse_candidate(output):
    try:
        return True, json.loads(output)
    except ValueError:
        return False, None


def _number(text):
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def grade(spec, output, reference):
    """True when `output` agrees with `reference` under `spec`; False when it does not. ReplayError when the
    reference itself cannot be graded against."""
    from .ingest import get_path  # the same path syntax as the log mapping

    spec = normalize_spec(spec)
    kind = spec["type"]
    if kind == "judge":
        raise ConfigError("the judge decides through a model; the replay runs it, `grade` does not")
    if kind == "exact":
        return _norm(output) == _norm(reference)
    if kind == "json_equal":
        want = _parse_reference(reference)
        ok, got = _parse_candidate(output)
        return ok and _same(got, want)
    if kind == "json_fields":
        want = _parse_reference(reference)
        ok, got = _parse_candidate(output)
        passed = True
        for path in spec["fields"]:
            found_ref, ref_value = get_path(want, path)
            if not found_ref:
                raise ReplayError(f"the reference output has no field {path!r}, so this call cannot be graded")
            found, value = get_path(got, path) if ok else (False, None)
            if not found or not _same(value, ref_value):
                passed = False
        return passed
    if kind == "tool_calls":
        want = tool_calls_of(reference)
        if not want:
            raise ReplayError("the reference output has no tool call, so this call cannot be graded with tool_calls")
        got = tool_calls_of(output)
        if spec["compare"] == "names":
            return sorted(name for name, _ in got) == sorted(name for name, _ in want)
        key = lambda pair: (pair[0], json.dumps(pair[1], sort_keys=True))  # noqa: E731
        return len(got) == len(want) and all(_same(a[1], b[1]) and a[0] == b[0] for a, b in zip(sorted(got, key=key), sorted(want, key=key)))
    if kind == "number_close":
        want = _number(reference)
        if want is None:
            raise ReplayError("the reference output is not a number, so this call cannot be graded")
        got = _number(output)
        return got is not None and math.isclose(got, want, rel_tol=spec["rel_tol"], abs_tol=spec["abs_tol"])
    in_reference = re.search(spec["pattern"], reference)
    if in_reference is None:
        raise ReplayError("the pattern does not match the reference output, so this call cannot be graded")
    in_output = re.search(spec["pattern"], output)
    return in_output is not None and _norm(in_output.group(spec["group"])) == _norm(in_reference.group(spec["group"]))


def graders_for(settings):
    """(default grader spec, {workflow: spec}) from `replay.grader` and the optional `replay.workflow_graders`."""
    from . import config as cfg

    default = normalize_spec(cfg.get(settings, "replay.grader", (str, dict)), "replay.grader")
    extra = settings["replay"].get("workflow_graders", {})
    if not isinstance(extra, dict):
        raise ConfigError("replay.workflow_graders must be an object of workflow name to grader")
    return default, {name: normalize_spec(spec, f"replay.workflow_graders.{name}") for name, spec in extra.items()}


def grader_of(settings, workflow):
    default, special = graders_for(settings)
    return special.get(workflow, default)
