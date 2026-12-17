"""A small synthetic matrix in the same file layout as the pinned dataset, for testing the validation pipeline."""

import csv
import hashlib
import json
import random

POOL = ["P0", "P1", "P2", "P3", "P4", "P5"]
CANDIDATES = ["P3", "P4", "P5"]
SKILLS = {"alpha": 24, "beta": 24}
DELTA = 0.3
# mean score per model: P0..P2 set the reference; P3 is as good, P4 a little worse, P5 poor
MEANS = {"P0": 4.5, "P1": 4.4, "P2": 4.3, "P3": 4.3, "P4": 3.9, "P5": 2.5}


def make_scores(seed=5):
    rng = random.Random(seed)
    scores, skill = {}, {}
    for workflow, count in SKILLS.items():
        for i in range(count):
            qid = f"{workflow}/{i}"
            skill[qid] = workflow
            scores[qid] = {m: round(min(5.0, max(1.0, rng.gauss(MEANS[m], 0.35))), 3) for m in POOL}
    return scores, skill


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(directory, scores, skill, delta=DELTA, empty=(), fill_rows=(("OUT1", 3.0), ("OUT2", 4.0))):
    """Write the four files; return (vcfg, status_path) describing them exactly."""
    with open(directory / "questions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prompt_id", "intended_skill"])
        for qid, workflow in skill.items():
            writer.writerow([qid, workflow])
    rows = 0
    with open(directory / "matrix.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prompt_id", "model", "score", "source"])
        for qid, per_model in scores.items():
            for model, value in per_model.items():
                blank = (qid, model) in empty
                writer.writerow([qid, model, "" if blank else value, "original"])
                rows += 1
        first = next(iter(scores))
        for model, value in fill_rows:
            writer.writerow([first, model, value, "fill"])
            rows += 1
    (directory / "pool.json").write_text(json.dumps({"answer_models": POOL}), encoding="utf-8")
    (directory / "frozen_params.json").write_text(json.dumps({"delta_signal": delta}), encoding="utf-8")
    status = {
        "date_checked": "2026-12-12",
        "candidates": [{"name": m, "hf_repo": f"org/{m}", "license": "mit", "source": "model card"} for m in CANDIDATES],
    }
    status_path = directory / "status.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    vcfg = {
        "protocol": "synthetic",
        "files": {name: {"bytes": (directory / name).stat().st_size, "sha256": sha(directory / name)}
                  for name in ("matrix.csv", "questions.csv", "pool.json", "frozen_params.json")},
        "expected": {
            "matrix_rows": rows,
            "pool_models": len(POOL),
            "pool_rows": len(scores) * len(POOL),
            "fill_rows": len(fill_rows),
            "fill_models": len(fill_rows),
            "empty_pool_scores": len(empty),
            "questions": len(skill),
            "workflows": {w: sum(1 for s in skill.values() if s == w) for w in sorted(set(skill.values()))},
        },
        "delta_key": "delta_signal",
        "delta_expected": delta,
        "top_k": 3,
        "tau": 0.8,
        "alpha": 0.025,
        "interval_alpha": 0.025,
        "n_values": [10],
        "draws": 300,
        "seed": 99,
        "gates": {
            "false_ownable_max": 0.05,
            "coverage_min": 0.93,
            "informative_pairs_min": 2,
            "informative_band": 0.10,
            "control_false_ownable_min": 0.10,
            "random_ownable_max": 0.01,
            "mutants_required": 5,
        },
    }
    return vcfg, status_path
