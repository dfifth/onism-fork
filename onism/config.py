"""Strict settings loading. There are no defaults for anything that changes a result: a missing key stops the run."""

import json

from .errors import ConfigError


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"settings file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc


def get(settings, dotted, kind):
    """Return settings[a][b]... for 'a.b', checking its type. `kind` is a type or a tuple of types."""
    node = settings
    walked = []
    for part in dotted.split("."):
        walked.append(part)
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing setting '{'.'.join(walked)}' (needed: '{dotted}')")
        node = node[part]
    if node is None:
        raise ConfigError(f"setting '{dotted}' is not filled in (it is null)")
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(node, bool) and bool not in kinds:
        raise ConfigError(f"setting '{dotted}' must be {_names(kinds)}, got a boolean")
    if not isinstance(node, kinds):
        raise ConfigError(f"setting '{dotted}' must be {_names(kinds)}, got {type(node).__name__}")
    return node


def get_number(settings, dotted, low=None, high=None):
    """A number (int or float, never a boolean) with optional inclusive bounds."""
    value = get(settings, dotted, (int, float))
    if low is not None and value < low:
        raise ConfigError(f"setting '{dotted}' must be >= {low}, got {value}")
    if high is not None and value > high:
        raise ConfigError(f"setting '{dotted}' must be <= {high}, got {value}")
    return value


def _names(kinds):
    return " or ".join(k.__name__ for k in kinds)


def nulls(node, prefix=""):
    """The dotted paths of every null in a settings tree, in order. A draft written by `onism init` has them where a value is yours to give."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            found += nulls(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found += nulls(value, f"{prefix}[{index}]")
    elif node is None:
        found.append(prefix)
    return found


# every number the core stages read, with its inclusive bounds: (dotted name, low, high)
REQUIRED_NUMBERS = (
    ("profile.min_window_days", 0, None), ("profile.json_min_share", 0.0, 1.0), ("profile.label_max_distinct", 1, None), ("profile.label_max_chars", 1, None),
    ("quality.tau", 0.0, 1.0), ("quality.alpha", 1e-12, 0.4999), ("quality.min_replay_n", 1, None),
    ("decision.min_calls", 1, None), ("decision.min_saving_share", 0.0, 1.0),
    ("replay.sample_per_workflow", 1, None), ("replay.seed", None, None), ("replay.temperature", 0, None), ("replay.max_tokens", 1, None),
    ("reference.in_per_mtok", 0, None), ("reference.out_per_mtok", 0, None),
    ("finetune.min_accepted_examples", 0, None), ("finetune.min_monthly_calls", 0, None), ("finetune.coverage_gap_max", 0.0, 1.0), ("finetune.horizon_months", 0, None),
    ("finetune.train_gpu_hours", 0, None), ("finetune.train_gpu_hourly_usd", 0, None), ("finetune.engineering_hours", 0, None), ("finetune.engineering_hourly_usd", 0, None),
    ("finetune.serve_gpu_hourly_usd", 0, None), ("finetune.serve_gpu_tokens_per_second", 0, None), ("finetune.serve_utilization", 0, 1),
    ("finetune.hours_per_month", 0, None), ("finetune.ops_hours_per_month", 0, None), ("finetune.ops_hourly_usd", 0, None),
)
