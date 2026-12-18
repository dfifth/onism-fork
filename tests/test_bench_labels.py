import collections
import json
from pathlib import Path

import pytest

from bench.labels import label

DATA = json.loads((Path(__file__).resolve().parents[1] / "bench/labels/ai-labels-2026-12-17.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("typed,parsed", [
    ("19", ("writing", [], False)), ("writing", ("writing", [], False)), ("21+20", ("question", ["explanation"], False)),
    ("u", (None, [], True)), ("u 1", ("coding", [], True)), ("1+1", ("coding", [], False)),
    ("bogus", None), ("99", None), ("19+nope", None),
])
def test_typed_answers(typed, parsed):
    assert label.parse(typed) == parsed


def test_the_ai_labels_hold_only_ids_and_rubric_labels_and_match_their_strata():
    rows = DATA["rows"]
    assert len({r["id"] for r in rows}) == len(rows) and "AI models, not people" in DATA["labelled_by"]
    assert all(r["label"] in label.LABELS and set(r["also"]) <= set(label.LABELS) for r in rows)
    assert all(set(r) <= {"id", "offset", "half", "stratum", "label", "also", "unclear", "labeller", "second"} for r in rows)
    drawn = collections.Counter(r["half"] + "|" + r["stratum"] for r in rows)
    assert drawn == {k: v["sampled"] for k, v in DATA["strata"].items()}
    assert all(v["sampled"] == min(v["pool"], 30) for v in DATA["strata"].values())
