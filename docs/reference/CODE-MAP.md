# Code map

Where things are, for a first change. Every module opens with a docstring that says what it does and what it never does;
read that first. Line counts move, so this page names functions, not lines.

## One run of `onism analyze`

```
cli.main                      parse the command
  advisor.run                 find histories, read the profile, detect hardware, print or write the report
    advisor_sources.read      discover and read logs of any app (limits, masking, counting)
      advisor_formats.*       turn one app's records into shared shapes (pure, one function per format)
    advisor.build             everything below, in this order, into one report dict
      advisor_tasks.analyze       a task label per request (rules, then the small model in advisor_lang)
      advisor_agent.profile       what agent sessions do, from structure only
      advisor_workflows.analyze   kinds of session and what each costs
      advisor_economics           which requests have prices; plan against metered
      advisor_decide.decide       one verdict per workflow (below)
      advisor_planload            how hard the use presses on a flat plan's limits
    advisor_report.plain_summary  the answer in plain words; summary() and markdown() for --details and --out
    advisor_exchange.share        the short --share result
```

## How a verdict is made (`advisor_decide.py`, with `advisor_offload.py` and `advisor_training.py`)

`decide` groups sessions into workflows and calls `_judge` once per workflow, or once per part (planner, subagents) for
jobs that hand work to helper agents. `_judge` runs the steps of [ADVISOR.md](../guides/ADVISOR.md#own-or-frontier) in
order:

1. the work's profile: context needed and carried, tool loops, corrections, and whether the bar is strict;
2. per task: benchmarks (`_Bench.families`), the reference (`_Bench.reference`, `strict_reference`), the bar, then the
   open models that pass and hold the context (`_Bench.gap`, `_Bench.memory`);
3. whether each chosen model fits this computer (`advisor_hardware.place`) or its work pays for a machine
   (`advisor_machines.price`);
4. coverage (own, split, measure first, frontier) and the bill (`portfolio.RoutingCosts` through `compare`);
5. speed where the answer puts the model (`_speed`, which calls `advisor_speed`);
6. a helper for long tool outputs (`advisor_offload.offload`, with `_hosted_helper` and `_owned_helper`) for agent work;
7. training directions (`advisor_training._training`).

Every hand-set bar those steps use is in `advisor_bars.py`, read by all of them and by `advisor_confidence`. When an
answer says to run your own model and nothing measured it yet, `decide` adds `verify`: the `onism check-quality`
command that measures it, which the plain answer prints before its reasons.

After all workflows, `advisor_confidence.assess` labels each answer (measured, clear, close call, open) from figures the
decision already holds. It recomputes nothing: a new deciding figure needs a field in the decision first.

## Where to change what

| To change | Look in | Tests |
|---|---|---|
| A new log format | `advisor_formats.py` (converter), `advisor_sources._adapt` or `read` (dispatch) | `test_advisor_sources_formats.py`, `test_advisor_sources_real.py` |
| Where an app keeps its logs | `advisor_sources._roots`, `discover` | `test_advisor_sources.py` |
| A task label or cue | `advisor_tasks.py`, `advisor_lang.py` | `test_advisor_tasks.py`, `test_advisor_classifier.py` |
| A bar or a threshold | `advisor_bars.py` (one place for all of them) | `test_advisor_decide.py`, `test_advisor_personas.py` |
| A verdict rule | `advisor_decide._judge`; hand-offs in `advisor_offload.py`; training in `advisor_training.py` | `test_advisor_decide.py`, `test_advisor_helper.py` |
| What a hybrid answer tells you to set up | `advisor_report.setup_command` (the plan's last step), `advisor_condense.py` (`setup-helper`, `condense`) | `test_advisor_condense.py` |
| People's votes as a cross-check of an "own" | `advisor_votes.py` (reads `preference-votes-*.json`, built by `bench/advisor_bench/votes.py`) | `test_advisor_votes.py` |
| How sure an answer is | `advisor_confidence.py` (reads its bars from `advisor_bars.py`) | `test_advisor_confidence.py` |
| Memory: what fits | `advisor_hardware.place`, `fit` | `test_advisor_hardware.py`, `test_advisor_hardware_real.py` |
| Speed | `advisor_speed.py`, `onism/data/speed-reference-*.json` | `test_advisor_speed.py`, `bench/speed_check/run.py` |
| Machine prices | `advisor_machines.py`, `onism/data/machine-prices-*.json` | `test_advisor_machines.py` |
| Plan limits | `advisor_planload.py`, `onism/data/plan-limits-*.json` | `test_advisor_planload.py` |
| The words of the answer | `advisor_report.plain_summary` | `test_advisor_plain.py`, `test_advisor_report.py` |
| The short shared result | `advisor_exchange.share` (fixed phrases only) | `test_exchange.py` |
| The band (`onism band`, `analyze --band`) | `advisor_band.py` (reads only figures the report holds) | `test_advisor_band.py` |
| Public scores | `advisor_bench.py`, `bench/advisor_bench/` (refresh, build, check) | `test_advisor_bench.py`, `python -m bench.publish --check` |
| Model catalog | `advisor_catalog.py`, `bench/catalog/` | `test_advisor_catalog.py` |
| Quality checks on your own requests | `advisor_validate.py`, `backends.py`, `grade.py`, `judge.py` | `test_advisor_validate.py` |

## Bundled data

Everything in `onism/data/` is public, dated in its file name, and loaded as the newest file of its kind
(`datafiles.latest`; no module names a date, and `test_datafiles.py` keeps it so). Each has a script or a source note
that rebuilds it: scores in `bench/advisor_bench/`, the catalog in `bench/catalog/`, machine and plan prices and
long-context terms with their sources inside the file, speeds in `THIRD_PARTY_NOTICES.md`. `bench/refresh_data.py`
rebuilds the catalog, the scores and the public votes in one run; `.github/workflows/refresh-data.yml` runs it every week and opens a pull
request with the test result, listing the hand-copied tables that have grown old.
`test_hygiene.py` checks that every bundled file is tracked and that no file holds personal data.

## Checks on real data

The tests use invented data only. Real data is checked by scripts that download public datasets into a folder you name
and print counts only: `bench/public_check/run.py` (seven datasets of agent sessions), `bench/public_users/run.py`
(one answer per person in two public traces), `bench/public_users/stability.py` (whether close calls flip more easily
than clear answers), `bench/public_outcomes/run.py` (quality bars against merged pull requests),
`bench/public_preference/run.py` (quality bars against people's votes, offline from the bundled files) and
`bench/speed_check/run.py` (the speed rule against measured runs, no download).
