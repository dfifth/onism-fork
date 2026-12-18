# Checked on other people's sessions

Onism's rules were first checked on one person's history and on invented examples. To see whether its decisions hold on
other people's work, it was run on seven public datasets of real agent sessions, from different people and tools, with
the same profile (64 GB RAM, a 24 GB GPU, a $100 flat plan). Rerun it with `python -I bench/public_check/run.py DATA_DIR`;
it downloads the datasets at pinned revisions and prints counts and decisions only.

## Beta rerun

The seven pinned samples contain 7,260 requests across 331 sessions. Onism found prices for 5,776 requests. Five samples had complete list prices. The remaining two were Mimo (0 of 567) and OpenCode (208 of 1,125). For incomplete samples the first workflow is selected by volume. The table shows its verdict. With a fixed plan, the percentages below estimate capacity freed on the selected workload. **No participant bill or change in task quality was measured here.**

| Dataset | Tool | Requests | Sessions | Main work | Verdict | How sure | Estimated capacity freed | Train a helper |
|---|---|---:|---:|---|---|---|---|---|
| wisp | coding agent | 1,954 | 52 | agent jobs | hybrid | close call | 8% to 11% | not yet |
| mimo | coding agent | 567 | 120 | agent jobs | frontier (model unpriced) | clear | unknown | — |
| codex-repro | Codex | 1,417 | 48 | agent jobs | hybrid | close call | 1% to 11% | worth trying |
| pi-sessions | pi | 1,450 | 26 | agent jobs | hybrid | clear | 19% to 29% | not yet |
| pi-sessions-2 | pi | 177 | 5 | agent jobs | hybrid | clear | 11% to 21% | not yet |
| opencode-export | OpenCode | 1,125 | 77 | agent jobs | hybrid | clear | 26% to 35% | not yet |
| codex-scrub | Codex | 570 | 3 | agent jobs | hybrid | clear | 23% to 32% | not yet |

"How sure" is the label every answer now carries ([guide](../guides/ADVISOR.md), step 13). wisp and codex-repro are close calls for different reasons. On wisp, glm-5.3 is 8 points below the boss on public agent tests where this work allows 5, so a few points more would let it run the whole job. On codex-repro, the hand-offs save 1% to 11%: the cautious end is under the 5% a mix needs and the hopeful end clears it, so measuring how short a helper's summaries are (`onism check-helper`) decides it. mimo is clear only because the flat plan's fee stays the same wherever the work runs. No verdict here changed with the 5% minimum: every hybrid saves 11% or more at its hopeful end.

"Hybrid" means: keep the paid model as the boss and hand long tool outputs to a helper. In every hybrid row the owned
helper that fits this computer is qwen3.8-27b, which public tests vouch for: it keeps a coding agent's commitments and
planted facts after summarizing its own history about as well as the median model on those tests (0.70 against 0.58),
from a paper that also scored a frontier model. A cheaper paid helper is named too where one pays.

Changes since the first run, in order: (1) the hand-off costs measured in published delegation experiments
(`onism/data/delegation-evidence-2026-12-16.json`) made the paid helper stop paying on wisp and codex-repro, which became
"measure first" on qwen3-32b, a helper with no public compaction score; (2) owned helpers are now judged like paid ones,
so a compaction score vouches for a helper without a tool-use score, a vouched helper that fits comes first, and the bar
is your boss model's score on each test it took and the median model on the others. That moved wisp, codex-repro and
opencode-export to hybrid with qwen3.8-27b, and no dataset is left with an open part.

What held: on every dataset the paid model stays the boss of agent jobs (long tool loops, no open model close enough
that fits one workstation), and an open boss is never worth training. The hand-off saving follows each dataset's own
long tool outputs, from 1% to 35% at the cautious and hopeful ends. Training a helper is "worth trying" only where the logs hold 500 long outputs of one
tool.

What the run found and fixed:
- A tool call written after a sentence ("I'll read the file." then the call) was not seen as a tool call. Codex sessions
  looked like writing, and hand-offs were undercounted everywhere. Fixed.
- A job whose planner and helper parts got different verdicts was called "split" even when nothing was owned. Fixed.
- With a model that has no listed price, the answer said owning "would not do this work as well" while an open model
  scored about as well, and the benchmark reference claimed to match its price. It now says Onism cannot tell whether a
  machine would pay, and asks for the model's prices.

What this does not show: public sessions are often demos or benchmark runs rather than someone's daily work, none of
them say what anyone paid, and the helper and boss decisions still rest on public scores until measured with
`onism check-helper` or `onism check-quality`.

One answer per person, on two public traces of daily use, and a check of the quality bars against merged pull requests: [PUBLIC-USERS](PUBLIC-USERS.md).
