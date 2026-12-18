"""The hand-set bars behind every verdict, in one place, and the benchmark families that judge each kind of work.

Each bar is a round value, stated and not derived (docs/reference/ADVISOR-LIMITATIONS.md). advisor_decide,
advisor_offload, advisor_training and advisor_confidence read them from here, and advisor_sensitivity moves each one up
and down to show which of them an answer depends on. The hand-off overheads come from published experiments
(onism/data/delegation-evidence-*.json). Nothing here reads a user's history.
"""
import json

from . import datafiles

ROUTINE = 0.15      # routine work needs an owned model within 15 points of your current model
GAP = 0.10          # other work: within 10 points
STRICT = 0.05       # work where one failure is expensive: within 5 points
LONG_LOOP = 10      # tool calls in a row: from here a failed step costs a long retry
CORRECTIONS = 0.10  # share of prompts that correct an earlier answer, from which writing is quality-sensitive
TASK_GAP = 1800     # seconds: a pause this long starts a new task in the same session
OWN_ALL = 0.90      # share of a workflow's requests an owned model must cover to own the workflow
SPLIT_MIN = 0.50    # share it must cover to split the workflow
MINOR = 0.05        # task groups under this share of a workflow are summed up in one line
MIN_OWN = 150.      # USD per month: below this, buying and running a machine for the work is not plausible
TRAIN_MIN = 200     # repeats of one routine template before training a small model on it is worth planning
TOOL_MIN = 2000     # tool calls before a narrow tool-use specialist is worth considering
MIN_TRAIN = 500     # examples of one job before fine-tuning a model on it is worth planning (rule of thumb, unverified)
MIN_HOLDOUT = 100   # of them kept aside to test the trained model against what you use now
TRAIN_REACH = 0.15  # points: training on your own examples is only worth trying on a base this close to the bar
WORKSTATION = 96    # GB: the largest model one person can reasonably fine-tune and run (one workstation)
CORRECTIONS_MIN = 50  # corrected answers before tuning a writer on your corrections is worth planning
PEERS = 2.0         # closed models priced within this factor of your current model are its peers
PEER_DAYS = 365     # and released within a year of it
MIN_PEERS = 3       # a benchmark counts for the reference only with at least three peer scores
SUBAGENT_FAMILIES = ("tool_calling", "summarization")
KEEP_MIN = 0.80   # a measured helper must keep this share of the key facts (errors, file names, counts) to be trusted
SUMMARY_HIGH, SUMMARY_LOW = 0.25, 0.10   # a subagent's summary as a share of the raw output: a range, not one figure
MIN_HANDOFF = 0.05  # share of a job's cost: a hand-off plan that saves less even at its hopeful end is not worth the change


def _delegation():
    """Overheads of a hand-off, from published experiments (onism/data/delegation-evidence-*.json)."""
    try:
        doc = json.loads(datafiles.latest("delegation-evidence").read_text())
        par = doc["parameters"]
        return int(par["helper_start_tokens"]["value"]), float(par["boss_extra_output_per_helper_token"]["high"])
    except (OSError, ValueError, KeyError, AttributeError):
        return 30_000, 0.018


# A helper cannot read the boss's cache: each hand-off starts by writing its own instructions and tools (median about 30,000
# tokens, measured). The boss also writes more: briefs, reading reports back, re-checking. Measured, from none to 1.8% of what
# the helper reads, as extra boss output. Both are subtracted from what a hand-off saves.
SUBAGENT_BASE, BOSS_EXTRA = _delegation()
MIN_OUTPUT = 2_000      # tokens: shorter tool outputs stay with the planner; a hand-off would cost about as much as it saves
MAX_STEP = 200_000      # a rise above this between two requests is not one step's output
MIN_BASE = 3        # billion parameters: the smallest model offered as a base to measure or train
DEFAULT_SUCCESS = 0.9   # share of your own requests a candidate must pass (95% lower bound) when the profile states none


JUDGED = {
    "agent: build and run": dict(families=("agentic", "code"), label="tool loops and edits", agent=True),
    "planner": dict(families=("agentic", "code"), label="planning and checking subagent work", agent=True),
    "subagents": dict(families=("agentic", "code"), label="bounded steps handed out by the planner", agent=True),
    "agent: research and reading": dict(families=("long_context", "knowledge"), label="reading and searching", agent=True),
    # Not the summarization family: its one benchmark (faithfulness of short summaries) runs opposite to people's votes on
    # real prompts across 252 open-closed pairs (bench/public_preference/run.py), so it judges summaries only.
    "conversation and writing": dict(families=("instruction_following",), label="writing and answers", agent=False),
    "quick question": dict(families=("knowledge",), label="short requests", agent=False),
}
