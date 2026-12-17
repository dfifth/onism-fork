"""A model as judge (stage 3): the last resort, used only where no deterministic grader fits.

A judge is a model, and models are wrong in ways nobody has measured until someone measures them. So:

* the judge is named in the report, with its criteria, and a warning is printed when it is the model whose output is the
  reference or one of the candidates it grades (a model tends to favour its own kind of answer);
* it is asked the same question every time, at the temperature the settings give, and must reply PASS or FAIL: any other
  reply is an error, which is counted apart and never scored;
* its verdicts count only after a person has labelled a sample of its judgments blind, and `onism judge-check` has
  measured how many of the judge's PASS verdicts a person rejected. Until the exact upper bound of that share is below
  the limit the settings give, a workflow graded by the judge cannot be given any verdict that rests on the pass rate.

The judge does not turn a pass rate into truth. It turns it into an estimate whose error has been measured on the labelled
sample and no further.
"""

import hashlib
import json
import random

from . import config as cfg
from .backends import build_named
from .errors import ConfigError, IntegrityError, ReplayError
from .grade import graders_for
from .logs import Call
from .stats import cp_upper

PROMPT_VERSION = "judge-v1"
TEMPLATE = (
    "You are grading one answer against a reference answer.\n\n"
    "Criteria: {criteria}\n\n"
    "Task the model was given:\n{task}\n\n"
    "Reference answer:\n{reference}\n\n"
    "Candidate answer:\n{candidate}\n\n"
    "Reply with exactly one word: PASS if the candidate answer meets the criteria, FAIL if it does not."
)
TEMPLATE_SHA256 = hashlib.sha256(TEMPLATE.encode("utf-8")).hexdigest()


def judge_settings(settings):
    """The `judge` block, checked."""
    block = cfg.get(settings, "judge", dict)
    out = {
        "model": cfg.get(settings, "judge.model", str),
        "backend": cfg.get(settings, "judge.backend", str),
        "criteria": cfg.get(settings, "judge.criteria", str),
        "temperature": cfg.get_number(settings, "judge.temperature", low=0),
        "max_tokens": cfg.get_number(settings, "judge.max_tokens", low=1),
        "min_pass_labels": cfg.get_number(settings, "judge.min_pass_labels", low=1),
        "max_false_pass_share": cfg.get_number(settings, "judge.max_false_pass_share", low=0.0, high=1.0),
        "in_per_mtok": cfg.get_number(settings, "judge.in_per_mtok", low=0),
        "out_per_mtok": cfg.get_number(settings, "judge.out_per_mtok", low=0),
    }
    if not out["criteria"].strip():
        raise ConfigError("judge.criteria is empty; say what a passing answer is")
    extra = sorted(set(block) - set(out))
    if extra:
        raise ConfigError(f"judge has unknown keys {extra}")
    return out


def judge_workflows(settings, workflows):
    """The workflows (of those given) that are graded by the judge."""
    default, special = graders_for(settings)
    return sorted(w for w in workflows if special.get(w, default)["type"] == "judge")


def criteria_sha256(settings):
    return hashlib.sha256(judge_settings(settings)["criteria"].encode("utf-8")).hexdigest()


def warnings(settings):
    """Plain-language warnings about the choice of judge."""
    j = judge_settings(settings)
    names = {cfg.get(settings, "reference.name", str)}
    names |= {c.get("model", c["name"]) for c in settings.get("candidates", []) if isinstance(c, dict) and "name" in c}
    out = []
    if j["model"] in names:
        out.append(f"the judge ({j['model']}) is also the reference or a candidate it grades; a model tends to favour its own kind of answer")
    return out


class Judge:
    def __init__(self, backend, model, criteria, temperature, max_tokens):
        self.backend, self.model, self.criteria = backend, model, criteria
        self.temperature, self.max_tokens = temperature, max_tokens

    def grade(self, call, output, reference):
        """True for PASS, False for FAIL. Anything else is a ReplayError."""
        text = TEMPLATE.format(criteria=self.criteria, task=call.prompt, reference=reference, candidate=output)
        asked = Call(f"judge:{call.call_id}", self.model, "", text, (("user", text),), "", 0, 0, None, "", None)
        reply = self.backend.complete(self.model, asked, self.temperature, self.max_tokens)
        word = reply.strip().rstrip(".").strip().upper()
        if word == "PASS":
            return True
        if word == "FAIL":
            return False
        raise ReplayError("the judge's reply was neither PASS nor FAIL")


def build_judge(settings):
    j = judge_settings(settings)
    return Judge(build_named(settings, j["backend"]), j["model"], j["criteria"], j["temperature"], j["max_tokens"])


# ---- labelling and checking ---------------------------------------------------------------------------------------


def label_sheet(records, calls_by_id, settings, n_pass, n_fail, seed):
    """Rows for a person to label, drawn at random from the judge's PASS verdicts and from its FAIL verdicts, shuffled,
    without the judge's verdict. Needs the candidate outputs, so the replay must have run with `replay.store_outputs`."""
    graded = set(judge_workflows(settings, {r["workflow"] for r in records}))
    pool = [r for r in records if r["workflow"] in graded and r["passed"] is not None]
    if any("output" not in r for r in pool):
        raise ConfigError("the replay file holds no candidate outputs; run the replay with replay.store_outputs set to true")
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}|judge-sheet".encode()).digest()[:8], "big"))
    chosen = []
    for verdict, n in ((True, n_pass), (False, n_fail)):
        group = sorted((r for r in pool if r["passed"] is verdict), key=lambda r: (r["workflow"], r["call_id"], r["candidate"]))
        if len(group) < n:
            raise ConfigError(f"asked for {n} judge {'PASS' if verdict else 'FAIL'} verdicts to label, but the replay holds {len(group)}")
        chosen += rng.sample(group, n)
    rng.shuffle(chosen)
    rows = []
    for r in chosen:
        call = calls_by_id[r["call_id"]]
        rows.append({"workflow": r["workflow"], "call_id": r["call_id"], "candidate": r["candidate"], "task": call.prompt,
                     "reference": call.output, "candidate_output": r["output"], "human_pass": None})
    return rows


def read_labels(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IntegrityError(f"{path} line {number}: not valid JSON") from exc
            if not isinstance(row, dict) or not all(k in row for k in ("workflow", "call_id", "candidate", "human_pass")):
                raise IntegrityError(f"{path} line {number}: a label row needs workflow, call_id, candidate and human_pass")
            if row["human_pass"] is not None and not isinstance(row["human_pass"], bool):
                raise IntegrityError(f"{path} line {number}: human_pass must be true, false or null (not yet labelled)")
            rows.append(row)
    return rows


def check_labels(records, labels, settings, alpha):
    """How many of the judge's verdicts a person disagreed with, per workflow.

    For each workflow: among the labelled calls the judge passed, how many a person failed (`false_pass`, with the exact
    one-sided upper bound at `alpha`), and among those it failed, how many a person passed (`false_fail`, informative:
    a harsh judge makes a verdict more cautious, not less). The sample is stratified by the judge's verdict, so no pooled
    agreement or kappa is given: neither would describe the population.
    """
    by_key = {}
    for r in records:
        by_key[(r["workflow"], r["call_id"], r["candidate"])] = r
    seen, unlabelled, skipped, counts = set(), 0, {"no replay record": 0, "errored in replay": 0, "not graded by the judge": 0}, {}
    graded = set(judge_workflows(settings, {r["workflow"] for r in records}))
    for row in labels:
        key = (row["workflow"], row["call_id"], row["candidate"])
        if key in seen:
            raise IntegrityError(f"call {key[1]!r} of {key[0]!r} for {key[2]!r} is labelled twice")
        seen.add(key)
        if row["human_pass"] is None:
            unlabelled += 1
            continue
        record = by_key.get(key)
        if record is None:
            skipped["no replay record"] += 1
        elif record["workflow"] not in graded:
            skipped["not graded by the judge"] += 1
        elif record["passed"] is None:
            skipped["errored in replay"] += 1
        else:
            cell = counts.setdefault(key[0], {"judge_pass_human_pass": 0, "judge_pass_human_fail": 0, "judge_fail_human_pass": 0, "judge_fail_human_fail": 0})
            cell[f"judge_{'pass' if record['passed'] else 'fail'}_human_{'pass' if row['human_pass'] else 'fail'}"] += 1
    per_workflow = {}
    for workflow, c in sorted(counts.items()):
        n_pass = c["judge_pass_human_pass"] + c["judge_pass_human_fail"]
        n_fail = c["judge_fail_human_pass"] + c["judge_fail_human_fail"]
        per_workflow[workflow] = {
            "counts": c,
            "false_pass": {"k": c["judge_pass_human_fail"], "n": n_pass, "upper": cp_upper(c["judge_pass_human_fail"], n_pass, alpha) if n_pass else None},
            "false_fail": {"k": c["judge_fail_human_pass"], "n": n_fail, "upper": cp_upper(c["judge_fail_human_pass"], n_fail, alpha) if n_fail else None},
        }
    return {
        "judge": {"model": judge_settings(settings)["model"], "criteria_sha256": criteria_sha256(settings), "prompt_version": PROMPT_VERSION, "template_sha256": TEMPLATE_SHA256},
        "alpha": alpha,
        "labelled": sum(c["judge_pass_human_pass"] + c["judge_pass_human_fail"] + c["judge_fail_human_pass"] + c["judge_fail_human_fail"] for c in counts.values()),
        "unlabelled_rows": unlabelled,
        "skipped": skipped,
        "per_workflow": per_workflow,
    }


def status(settings, workflow, check, file_sha256):
    """(ok, notes) for one judge-graded workflow: has a person's labelling shown the judge's PASS verdicts to be sound?"""
    j = judge_settings(settings)
    head = f"graded by the judge {j['model']} (criteria: {j['criteria']!r})"
    if check is None:
        return False, [head, "no human-label check was given (see `onism judge-check`), so a verdict that rests on its pass rate cannot be issued"]
    if check.get("bound_to") != file_sha256:
        return False, [head, "the judge check was made on a different replay file than this one"]
    snap = check["judge"]
    if (snap["model"], snap["criteria_sha256"], snap["prompt_version"], snap["template_sha256"]) != (j["model"], criteria_sha256(settings), PROMPT_VERSION, TEMPLATE_SHA256):
        return False, [head, "the judge check was made with a different judge model, criteria or prompt than the settings hold now"]
    stats = check["per_workflow"].get(workflow)
    if stats is None or stats["false_pass"]["n"] < j["min_pass_labels"]:
        have = 0 if stats is None else stats["false_pass"]["n"]
        return False, [head, f"only {have} of the judge's PASS verdicts for this workflow were labelled by a person; judge.min_pass_labels={j['min_pass_labels']}"]
    fp = stats["false_pass"]
    if fp["upper"] > j["max_false_pass_share"]:
        return False, [head, f"a person rejected {fp['k']} of {fp['n']} labelled PASS verdicts; the exact upper bound {fp['upper']:.3f} of that share exceeds judge.max_false_pass_share={j['max_false_pass_share']}"]
    return True, [head, f"a person rejected {fp['k']} of {fp['n']} labelled PASS verdicts; the exact upper bound {fp['upper']:.3f} of that share is within judge.max_false_pass_share={j['max_false_pass_share']}"]
