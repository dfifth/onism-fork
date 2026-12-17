"""Profile fields for measured quality: counts from your own requests and the bar they must clear."""
from .errors import ConfigError
from .stats import cp_lower

FIELDS = {"minimum_success", "outcomes", "incumbent_outcomes", "unified", "machine", "explain_labels", "validation", "helper_check"}


def number(n, high=1e12):
    return type(n) in (float, int) and 0 <= n <= high


def _object(row, required, optional=()):
    if not isinstance(row, dict) or set(required) - row.keys() or row.keys() - set(required) - set(optional):
        raise ConfigError("Expected fields " + ", ".join(sorted(required)) + " and optional " + ", ".join(sorted(optional)))


def validate(p):
    if "minimum_success" in p and not number(p["minimum_success"], 1):
        raise ConfigError("Invalid minimum_success")
    if "validation" in p and (not isinstance(p["validation"], list) or len(p["validation"]) > 10
                              or not all(isinstance(v, (str, dict)) for v in p["validation"])):
        raise ConfigError("validation needs a list of at most 10 validation files")
    if not isinstance(p.get("outcomes", []), list) or len(p.get("outcomes", [])) > 100:
        raise ConfigError("outcomes needs a list of at most 100 records")
    if "unified" in p and type(p["unified"]) is not bool:
        raise ConfigError("unified must be true or false")
    for item in p.get("outcomes", []):
        _object(item, {"task", "model", "route", "successes", "total"}, {"latency_ms"})
        if (not all(isinstance(item[k], str) for k in ("task", "model", "route"))
                or item["route"] not in ("hosted", "local", "rented")
                or type(item["total"]) is not int or type(item["successes"]) is not int
                or not 1 <= item["total"] <= 10000 or not 0 <= item["successes"] <= item["total"]
                or not number(item.get("latency_ms", 0))):
            raise ConfigError("Invalid independent outcome counts or latency")
    if not isinstance(p.get("incumbent_outcomes", []), list) or len(p.get("incumbent_outcomes", [])) > 100:
        raise ConfigError("incumbent_outcomes needs a list of at most 100 records")
    for item in p.get("incumbent_outcomes", []):
        _object(item, {"task", "model", "successes", "total"}, set())
        if (not all(isinstance(item[k], str) and item[k] for k in ("task", "model"))
                or type(item["total"]) is not int or type(item["successes"]) is not int
                or not 1 <= item["total"] <= 10000 or not 0 <= item["successes"] <= item["total"]):
            raise ConfigError("Invalid incumbent_outcomes: use task, model (your current model), successes and total, measured on the same requests as the candidate")


def _route_ok(spec, route):
    """A hosted route needs a list price; a local route needs a model you can run: a local build, or open weights (which a
    provider may also host for a price)."""
    if route == "hosted":
        return spec.get("input") is not None
    return spec.get("input") is None or bool(spec.get("open_weight"))


def prepare(profile, canonical, catalog, tasks):
    """Outcome counts keyed by task, catalog model and deployment, each with its one-sided 95% lower bound."""
    p = profile.copy()
    results, seen = [], set()
    for item in p.get("outcomes", []):
        model = canonical(item["model"])
        key = item["task"], model, item["route"]
        if (key in seen or model not in catalog or item["task"] not in tasks
                or not _route_ok(catalog[model], item["route"])):
            raise ConfigError("Use unique outcomes keyed by a supported task, deployment and catalog model")
        seen.add(key)
        results.append(dict(item, model=model, lower=cp_lower(item["successes"], item["total"], .05)))
    p["outcomes"] = results
    incumbent = {}
    for item in p.get("incumbent_outcomes", []):
        key = item["task"], canonical(item["model"])
        if key in incumbent or item["task"] not in tasks:
            raise ConfigError("Use unique incumbent_outcomes keyed by a supported task and your current model")
        incumbent[key] = dict(item, lower=cp_lower(item["successes"], item["total"], .05))
    p["_incumbent_quality"] = incumbent
    return p, results
