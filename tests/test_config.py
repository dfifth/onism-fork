"""Settings are read strictly: a missing key, a null, a boolean where a number belongs and a number out of range all stop the run."""

import pytest

from onism import config as cfg
from onism.errors import ConfigError


def test_a_missing_key_is_named_with_the_path_that_was_walked():
    with pytest.raises(ConfigError, match=r"missing setting 'a.b' \(needed: 'a.b.c'\)"):
        cfg.get({"a": {}}, "a.b.c", int)
    with pytest.raises(ConfigError, match=r"missing setting 'a'"):
        cfg.get({}, "a", int)
    with pytest.raises(ConfigError, match=r"missing setting 'a.b'"):
        cfg.get({"a": 5}, "a.b", int)           # a is not a mapping, so b cannot be in it


def test_a_null_is_named_as_a_value_that_was_not_filled_in():
    with pytest.raises(ConfigError, match=r"setting 'a.b' is not filled in \(it is null\)"):
        cfg.get({"a": {"b": None}}, "a.b", int)
    with pytest.raises(ConfigError, match=r"not filled in"):
        cfg.get_number({"x": None}, "x")


def test_a_boolean_is_not_a_number_but_is_a_boolean_where_one_is_asked_for():
    for flag in (True, False):
        with pytest.raises(ConfigError, match="got a boolean"):
            cfg.get_number({"x": flag}, "x")
        with pytest.raises(ConfigError, match="got a boolean"):
            cfg.get({"x": flag}, "x", int)
        assert cfg.get({"x": flag}, "x", bool) is flag
        assert cfg.get({"x": flag}, "x", (bool, int)) is flag


def test_the_wrong_type_is_named():
    with pytest.raises(ConfigError, match="must be int, got str"):
        cfg.get({"x": "3"}, "x", int)
    with pytest.raises(ConfigError, match="must be int or float, got list"):
        cfg.get_number({"x": [1]}, "x")


def test_bounds_are_inclusive_at_both_ends_and_strict_beyond_them():
    settings = {"x": 0.0}
    assert cfg.get_number(settings, "x", low=0.0, high=1.0) == 0.0
    assert cfg.get_number({"x": 1.0}, "x", low=0.0, high=1.0) == 1.0
    with pytest.raises(ConfigError, match=r"must be >= 0.0, got -1e-09"):
        cfg.get_number({"x": -1e-9}, "x", low=0.0, high=1.0)
    with pytest.raises(ConfigError, match=r"must be <= 1.0, got 1.000000001"):
        cfg.get_number({"x": 1.000000001}, "x", low=0.0, high=1.0)
    assert cfg.get_number({"x": -5}, "x") == -5 and cfg.get_number({"x": 10**9}, "x", low=0) == 10**9


def test_nulls_are_listed_by_their_paths_in_order():
    tree = {"a": None, "b": {"c": [1, None, {"d": None}], "e": 0}, "f": False}
    assert cfg.nulls(tree) == ["a", "b.c[1]", "b.c[2].d"]
    assert cfg.nulls({"a": 1}) == [] and cfg.nulls(None) == [""]
