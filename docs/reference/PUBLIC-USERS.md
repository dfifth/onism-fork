# Checked on real users and real outcomes

[PUBLIC-CHECK](PUBLIC-CHECK.md) runs Onism on seven public session datasets, one answer per dataset. This page goes
further, with public data only: one answer per real person in two public traces of daily coding-agent use, and a check of
Onism's quality bars against what happened to the work (was the pull request merged?). Nothing here comes from running a
model. Every count can be rerun; the scripts download the data at pinned revisions and print counts only.

## One answer per person

The research scripts use PyArrow for TraceLab and zstandard for FreeInference. These are separate from the installed advisor. Run each command in an environment containing its research dependency.

```sh
python -I bench/public_users/run.py DATA_DIR --dataset tracelab
python -I bench/public_users/run.py DATA_DIR --dataset freeinference
```

Neither trace releases message text. Each person's sessions are rebuilt in the agent-log format `onism analyze` reads, from
structure only: one assistant message per model request, with its model, token counts, time and tool calls by name, and a
tool result after each call. The text is neutral filler that never repeats. Everyone gets the same profile: 64 GB of RAM,
a 24 GB GPU, no plan stated, so Onism names the cheapest plan that would hold their busiest windows.

| | TraceLab (UW SyFI, CC BY 4.0) | FreeInference (Harvard MadSys, CC BY 4.0) |
|---|---|---|
| What it is | two coding agents' traffic, 2025-09 to 2026-07 | agent sessions through a free gateway to open models, four weeks of 2026-07/08 |
| People analyzed | 51 of 52 (one had under 20 requests) | 116 of 127 |
| Main work | agent build and run 42, orchestration 8, research 1 | agent build and run 105, orchestration 6, research 3, other 2 |
| Main answer | hybrid 35, own on a rented machine 13, frontier 3 | hybrid 87, frontier 26, own on a rented machine 2, split 1 |
| How sure, hybrid answers | clear 21, close call 14 | clear 76, close call 11 |
| How sure, other answers | own: clear 10, close call 3; frontier: clear 2, open 1 | frontier: open 17, close call 6, clear 2, none 1; own: close call 2; split: clear 1 |
| Owned helper that fits this computer | qwen3.8-27b for 50 | qwen3.8-27b for 107 |
| Paid helper vouched for | 45 | 46 |
| Hand-off saving, hopeful end, median | 22% | 14% |
| People with an open part | 0 | 0 |
| Train a helper | worth trying 3, not yet 48 | worth trying 1, not yet 101 |
| Train an open boss | not worth it 51 | not worth it 113 |
| Cheapest plan that holds | Ultra 20, Pro 10, Max 5x 8, Plus 1, none 12 | none 116 |
| Every request priced | 45 | 90 |

### What the beta rerun establishes

Both scripts finished without per-user processing errors. There were 167 eligible histories, of which 135 had complete prices. The pinned FreeInference release contained 27 of the 28 requested daily files. August 8 was unavailable. The aggregate counts above cover the available files only.

The main workflow is now selected by request count when prices are incomplete. Compared with the previous run, the FreeInference totals have one more hybrid answer and one fewer frontier answer. The same 51 TraceLab histories produced the same distribution of answers.

No user in this analysis was asked to install a model, verify quality or change a subscription. In particular, FreeInference models were priced at public rates for a hypothetical comparison. A person using that gateway for free should enter `--monthly 0` when checking their own spending.

- **A mix has to save 5%.** Until this round any hand-off saving above zero made an answer hybrid. A mix now needs its best helper to save at least 5% of the job's cost at the hopeful end; otherwise the answer stays frontier and says how little the hand-offs would save. That moved 2 TraceLab and 18 FreeInference people from hybrid to frontier, every one with a best case under 5% (the largest 4.7%). No other answer changed.
- **How sure.** Each answer now carries one label from the distance between the person's own figures and the bar that decided it ([guide](../guides/ADVISOR.md), step 13). The same verdict is not equally firm for everyone: of the 122 hybrid answers, 25 are close calls and 97 clear. The 17 open FreeInference answers are frontier answers with no fair public score or no price to judge them by.
- **Do close calls flip more easily?** `bench/public_users/stability.py` reruns every person five times with their inputs nudged at random: every public score by up to 3 points, every price by one factor up to a quarter either way, and a fifth of their sessions left out. Then it counts how often the main answer changes.

  | Published label | TraceLab: people, flips | FreeInference: people, flips |
  |---|---|---|
  | clear | 33, 7.3% of 165 runs | 79, 1.5% of 395 runs |
  | close call | 17, 9.4% of 85 runs | 19, 9.5% of 95 runs |
  | open | 1, none of 5 | 17, 7.1% of 85 runs |

  Over both traces a close call flipped about three times as often as a clear answer (9.4% against 3.2%). On TraceLab alone the two are close (9.4% against 7.3%): there, clear answers flip too, so the label separates fragile answers well on one trace and weakly on the other. The script prints what each answer flipped to, for anyone who wants to dig into why.
- **One machine for everyone.** Every person is run with the same computer (a 24 GB GPU), so the owned helper is the same for nearly all of them: qwen3.8-27b is the vouched helper that fits that machine. It is not a judgement that one helper suits everyone's work; with their own machine in the profile, people get the helper that fits theirs.
- **Who is told to own, and on what.** The 13 "own" answers on TraceLab are people on older paid models that an open
  model matches on public agent tests (mostly glm-5.3-flash). For the 10 whose main work is priced this way, the
  cheapest machine that holds the model is rented (eight RTX A5000 for 9 of them, eight A100 for one), for the hours
  their logs show them working: a median of about $156 a month against $348 for that work now, at public prices.
  Buying a machine that holds it costs more for every one of them.
- **Benchmark coverage.** Before this round, 9 TraceLab and 66 FreeInference people had a "measure first": the helper
  that fits this computer (qwen3-32b) had no public compaction score. qwen3.8-27b has one, from a paper that also scored
  a frontier model, so the benchmark gate passes. Actual performance on these jobs remains unmeasured.
- **Long prompts are priced.** 84,000 requests over 200,000 tokens were unpriced because the public price list does not
  say whether long prompts cost more. Each provider's own page now settles it (flat, or a higher tier above a length);
  20 such requests remain. Model names the catalog does not list exactly (a gateway alias, two coding models sold only
  inside a subscription) stay unpriced.
- **Training is rare.** A helper is "worth trying" only for people with 500 long outputs of one tool; an open boss is
  never worth training for this work.
- **Plans.** TraceLab users are on paid models with flat plans, and their busiest weeks span every tier. FreeInference
  users use open models whose providers have no measured plan limits, so no plan is named; that is not a recommendation.

Limits: the prompts are filler, so the task label rests on tool names and shapes only; everyone gets the same machine; no
trace says what anyone paid; FreeInference users already pay nothing at the gateway, so cost advice reads as list prices.
Speed is estimated from public llama.cpp results only where the GPU is on the public boards, and it can only lower how sure an answer is; no answer here changed because of it.

## Do the quality bars hold? Merged pull requests

`python -I bench/public_outcomes/run.py DATA_DIR`

AgentLogs (RISE Lab) holds about 100,000 opening agent sessions that each led to a pull request, with whether it was
merged. Sessions are grouped by the output price of the model that did the work (small: up to $5 per million output
tokens, large: $20 or more, middle in between) and by the label Onism gives the task. If Onism's bars were too loose, work
it calls routine would be merged much less often on small models than on large ones.

| Group | Small model merged | Large model merged | Large minus small |
|---|---|---|---|
| All (98,320 priced) | 77.9% (n = 1,307) | 74.3% (n = 16,268) | −3.6 points |
| Elevated difficulty | 86.8% (n = 76) | 75.3% (n = 1,310) | −11.5 points |
| Routine | none on small models | 5 of 15 | — |

Large models were not merged more often in any group with enough sessions; the gaps per task run from −12.5 points
(agent work) to +4.1 (documentation). This is no evidence that Onism's bars are too loose. It is also not proof that they
are tight enough: who chooses a small model and for what is not random, and a merge is a coarse outcome. The routine label
fired on only 77 sessions: in coding-agent work it is rare, so the agent-work decisions (helpers and hand-offs) matter more.

## Do the bars agree with people's votes?

`python -I bench/public_preference/run.py` (offline, from the bundled files)

Onism's own-or-frontier verdict rests on one rule: an open model is good enough when it comes within a bar (5, 10 or 15
points) of what you use now on public benchmarks. The Arena leaderboard (LMArena, CC BY 4.0) is the largest public record
of people judging two answers to their own prompt, so it can test that rule from the outside. Its ratings (style
control, published 2026-12-15) state the share of votes one model is expected to win against another. For every pair of
a closed model you might use now and an open model you might own, both rated and both scored, the script compares the
benchmark gap with that vote share on the matching category of prompts.

"Contradicted" means the open model passes on benchmarks, yet the closed model would still win more than half the votes
plus the bar (60% at the 10-point bar) with both 95% intervals read in the open model's favour. "Turned down" means the
open model fails on benchmarks although people prefer it at least as often.

| Work (benchmark family) | Votes on | Pairs | Gap orders the votes (Spearman) | 10-point bar: pass, contradicted, turned down |
|---|---|---:|---:|---|
| Quick questions, explanations, research (knowledge) | hard prompts | 358 | +0.78 | 114, 0, 28 |
| Math | math | 21 | +0.86 | 15, 0, 0 |
| Writing and editing (instruction following) | instruction following | 11 | +0.44 | 9, 0, 0 |
| Code, agent work: for information | coding | 28 | +0.93 | 23, 0, 0 |
| Agent jobs, agent work: for information | coding | 115 | +0.62 | 58, 0, 11 |
| Summaries (faithfulness of short summaries) | all prompts | 168 | −0.40 | 168, 61, 0 |
| Everyday chat, earlier rule (with summary faithfulness) | all prompts | 177 | −0.33 | 176, 61, 0 |
| Everyday chat, current rule | all prompts | 11 | +0.47 | 9, 0, 0 |

What it shows:

- **Where public benchmarks judge the work, the bars hold up.** Gaps order the vote shares well, and of 219 passes at the
  10-point bar outside summaries, people's votes contradict none (at the 5-point bar, 2 of 158). The bars lean
  cautious: for questions, 28 open models fail at 10 points although people like them as much. That costs savings, not
  quality.
- **Everyday chat was judged by the wrong test.** Requests with no specific label (about a third of chat prompts) fell back
  to instruction following plus summary faithfulness. Few models have instruction-following scores, so faithfulness of
  short summaries decided alone, and it runs opposite to people's votes: small models make fewer factual slips in short
  summaries and lose most head-to-head votes. With it, Onism told a person using a frontier model for everyday chat to
  switch to a 4-billion-parameter model. Everyday chat is now judged by instruction following only, which most often
  leaves no fair reference, so the answer keeps your current model until a test on your own requests says otherwise.
- **The votes now cross-check every non-agent "own".** An open model the votes contradict is set aside, and if none is
  left the answer is "measure first", with the `onism check-quality` command for your own requests. Summaries keep their
  faithfulness benchmark, so for them the cross-check can turn an "own" into "measure first" (61 of 168 pairs here).

What it does not show: pairs share models, so they are not independent; the votes come from other people's prompts and
are adjusted for answer length and formatting; Arena's text prompts do not represent agent jobs, so the agent rows are
for information and votes never decide agent work; only models both rated and scored appear (writing and math have few).
Agreement with votes is evidence that the bars are sensible, not proof that a model is good enough for your requests:
that still takes `onism check-quality`.

## Task labels on real prompts

WildBench v2 (Ai2, CC BY 4.0) holds 1,024 real WildChat tasks, each filed under one of 12 categories by a model. It is
the independent check for the label fixes of 2026-12-17, which were found on the two hand-labeled WildChat samples
([TASKS](../guides/TASKS.md)). Share of each label whose task WildBench files under the same category, before and after:
coding 97/144 to 96/138, math 33/106 to 31/60, writing 54/76 to 57/83, editing 21/31 to 21/32. About a third of the
prompts get no specific label ("unknown"), and "analysis" stays weak (about one in five). Labels decide which benchmark
family a request is compared on; only labels whose measured precision clears the bar (writing and conversation) can make
a request routine, so a wrong label never makes work cheaper on its own.
