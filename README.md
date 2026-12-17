# Onism

[![Tests](https://github.com/nmayp/onism/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nmayp/onism/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/onism?color=345c70)](https://pypi.org/project/onism/)
[![Python 3.10 or later](https://img.shields.io/badge/python-3.10+-345c70)](https://github.com/nmayp/onism/blob/main/pyproject.toml)
[![MIT license](https://img.shields.io/badge/code-MIT-a83323)](https://github.com/nmayp/onism/blob/main/LICENSE)
[![Runs offline](https://img.shields.io/badge/local_analysis-offline-32634a)](https://github.com/nmayp/onism/blob/main/SECURITY.md)


**Which AI tasks should you run locally, and which are worth paying for?**

Onism reads your AI history and recommends a setup for each kind of work. It can suggest keeping a hosted model, moving a repeated task to your computer, or splitting work between them. For long agent jobs, it can identify which tool outputs a smaller model could summarize. It also checks whether you have enough examples to explore training.

## Try it without sharing a conversation

Use Python 3.10 or later. The installed CLI has no runtime dependencies.

```sh
python3 -m pip install onism    # or: pipx install onism
onism demo
```

For the latest unreleased version, install from source with `python3 -m pip install git+https://github.com/nmayp/onism.git` (needs Git). If you already have the source, run `python3 -m pip install .` inside the project directory instead.

The demo uses invented logs, hardware, rates and quality results. It reads no personal history and leaves no report behind.

| In the demo | What it means |
|---|---|
| 150 of 170 requests are invoice extractions | A local model passes the example quality check for those requests. Keep debugging hosted. |
| Extraction costs about $6.53 per 30 days | The remaining 20 debugging requests cost $9.90. Moving 88% of requests would remove about 40% of API spending. |
| Running locally costs $3 per month | Estimated saving is about $3.53. At $10 per month, keep the current setup. |

[Get started](https://github.com/nmayp/onism/blob/main/docs/guides/ADVISOR.md) · [Agent skill](https://github.com/nmayp/onism/blob/main/skills/onism/SKILL.md) · [ccusage and llmfit](https://github.com/nmayp/onism/blob/main/docs/guides/COMPANIONS.md) · [Public results](https://github.com/nmayp/onism/blob/main/docs/reference/PUBLIC-CHECK.md) · [Contributing](https://github.com/nmayp/onism/blob/main/CONTRIBUTING.md)

## Check your own usage

Choose one command. Start with a folder you control, or list the apps Onism detects.

```sh
onism analyze --list-sources
onism analyze ./my-logs --ask
onism analyze ./chat-export.zip --monthly 20
onism analyze ./api-logs --metered --local-monthly 3
```

Run `onism analyze --ask` with no path to read detected histories. Questions are optional. An unknown bill leaves your savings unknown. Use `--monthly 0` for free access. Use `--metered` only when **every** logged request is charged per token. For a mixture of subscription-covered and metered requests, separate the histories by billing type before making a spending decision.

Onism analyzes local files offline and prints the answer in your terminal. It saves no report by default. Add `--details` for the reasoning or `--next` to see what would change an uncertain recommendation. Cloud imports from configured services, data refreshes and optional model checks are separate actions.

**How to read the recommendation.** Check the task label, the model and the cost of the requests that would move. A smaller workload on a retained subscription frees capacity and leaves the fee unchanged. Public scores estimate quality. Verify a small sample of real work before buying hardware or changing your plan. Task labels work best on English prompts.

[Read a worked example](https://github.com/nmayp/onism/blob/main/docs/guides/BETA.md) · [Supported sources](https://github.com/nmayp/onism/blob/main/docs/guides/SOURCES.md) · [Decision rules](https://github.com/nmayp/onism/blob/main/docs/guides/ADVISOR.md) · [Evidence and limitations](https://github.com/nmayp/onism/blob/main/docs/reference/ADVISOR-LIMITATIONS.md)

## Share only the decision

Run `onism demo --share` to preview a short result, then `onism analyze ./my-logs --share` to print just a request-count range and recommendation categories. Nothing is posted. [Inspect the sharing rules and copy a README badge](https://github.com/nmayp/onism/blob/main/docs/guides/COMPANIONS.md#share-a-short-result).

## Reproduce the comparisons

From a checkout, run `python -m bench.publish --check` to rebuild two synthetic cost scenarios and seven comparison tables in memory. The [snapshot](https://github.com/nmayp/onism/blob/main/docs/reference/comparisons.json) includes the source hash and attribution. Each row uses a single unambiguous score per model on the same benchmark with matching recorded settings. Public scores cannot predict your exact results. [Source verification and updates](https://github.com/nmayp/onism/blob/main/bench/advisor_bench/README.md).

## Optional profile


Write a `profile.json`. Onism uses it to judge what you could run yourself and what your use costs you now.

```json
{"ram_gib": 64, "vram_gib": 24, "disk_gib": 500, "monthly": [100], "local_monthly": 8}
```

| Field | Meaning |
|---|---|
| `ram_gib`, `vram_gib`, `disk_gib` | your machine: memory, GPU memory, free disk |
| `monthly` | the price of each flat plan you pay, one number per plan |
| `metered` | `true` if you pay per token instead of a plan |
| `local_monthly` | power and upkeep a month for running a model yourself |

No profile? Add `--ask` to `onism analyze` and answer the billing questions instead.

## Local, cloud and combined histories

### Logs on your computer

```sh
onism analyze --list-sources                              # list file counts without reading conversations
onism analyze --all --profile profile.json                # every app it finds
onism analyze ./agent-log-folder --profile profile.json   # or one folder you name
```

![Local agent logs](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/local.png)

### Cloud agent sessions

For cloud sessions, export the history or use an agent that can list your past sessions and events. Onism cannot sign into your accounts. If the agent has those tools and access to this repository, ask it to do the following.

> Install Onism (`python3 -m pip install onism`), then run `onism cloud-steps` and follow it.

`onism cloud-steps` prints, for the agent, what to save and which commands to run: save your sessions' pages, import
them into a counts-only ledger (tokens, models, tool names, never text; the page files are deleted), and analyze. The
agent runs it again after each import and it names what is still missing, until it says to analyze. Onism then runs in
the cloud container, not on your computer, so the agent asks you for your machine and plan for the profile.
[The steps by hand](https://github.com/nmayp/onism/blob/main/docs/guides/SESSIONS.md#cloud-sessions) work too:

```sh
onism ledger import pages --ledger ./cloud-ledger --delete
onism analyze ./cloud-ledger --profile profile.json
```

![Cloud sessions](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/cloud.png)

### Cloud and local together

```sh
onism ledger add --ledger ./local-ledger ./agent-log-folder
onism analyze ./cloud-ledger ./local-ledger --profile profile.json
```

![Cloud and local together](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/both.png)

## Read the answer

The terminal shows the answer first, then the plan step by step with why, which helper to use and why the others lost,
whether training an open model is worth trying, not yet, or not worth it, and, on a flat plan, how far a change would
stretch your plan's limits. An optional `--out FOLDER` exports `report.md` and `report.json` to a new folder for later use. Keep exports private because they can reveal usage, model names and costs.
Logs that cover under 28 days are not compared with your plan; pass `--days N` if you know the span.

When part of the answer is still open ("measure first"), the answer names the public score that is missing and what
would change once it is published. Run `onism analyze ./my-logs --next` to see which optional checks could resolve it.
For a saved export, use `onism next OUT_FOLDER`. Neither command runs a model.

## Optional quality checks

Both commands are optional. They preview the requests and ask before running a model. They use a model on this computer unless you add
`--hosted-approved`, an API key variable and a spend cap.

```sh
# the helper the plan suggests, on a sample of your long command outputs (needs the session files, not a ledger)
onism check-helper ./agent-log-folder --helper MODEL --dry-run
onism check-helper ./agent-log-folder --helper MODEL --out helper
onism analyze ./agent-log-folder --profile profile.json --helper-check helper/helper.json

# a model on a sample of your own requests
onism check-quality ./agent-log-folder --candidate MODEL --out quality
onism analyze ./agent-log-folder --profile profile.json --validation quality/validation.json
```

## More

The [guides](https://github.com/nmayp/onism/blob/main/docs/README.md) cover every command and source format. The [MIT license](https://github.com/nmayp/onism/blob/main/LICENSE) covers the code. Consult the [data credits](https://github.com/nmayp/onism/blob/main/THIRD_PARTY_NOTICES.md), [classifier weight notes](https://github.com/nmayp/onism/blob/main/docs/guides/TASKS.md#license-of-the-weights) and [benchmark attribution](https://github.com/nmayp/onism/blob/main/docs/reference/comparisons.json) for the bundled data.
