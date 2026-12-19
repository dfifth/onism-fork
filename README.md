# Onism: should this AI work run locally?

[![Tests](https://github.com/nmayp/onism/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nmayp/onism/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/onism?color=345c70)](https://pypi.org/project/onism/)
[![Python 3.10 or later](https://img.shields.io/badge/python-3.10+-345c70)](https://github.com/nmayp/onism/blob/main/pyproject.toml)
[![MIT license](https://img.shields.io/badge/code-MIT-a83323)](https://github.com/nmayp/onism/blob/main/LICENSE)
[![Runs offline](https://img.shields.io/badge/local_analysis-offline-32634a)](https://github.com/nmayp/onism/blob/main/SECURITY.md)

**Which AI tasks should you run on your own computer, and which are worth paying for?**

Onism reads the history your AI apps already keep and tells you, for each kind of work:

- what it costs you now,
- whether to keep your current model, move the work to a model on your computer, or split it,
- what a change would save, or why it would not pay,
- what to check before you change anything.

The analysis runs offline and saves nothing unless you ask. It does not take public test scores at their word: before
you move any work, it gives you the commands that test the suggested model on a sample of your own requests, and that
result replaces the estimate.

Needs Python 3.10 or later.

```sh
pip install onism
onism demo        # invented example data, reads none of your files
```

[![Find local log folders and analyze a folder with Onism](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/local.gif)](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/local.mp4)

[More walkthroughs](#video-walkthroughs): cloud sessions, and cloud and local together.

> **Onism is in beta.** If it misreads your logs or gives an answer you think is wrong, please
> [tell us](https://github.com/nmayp/onism/issues/new?template=result.yml). Wrong answers help most.

## What an answer looks like

This is `onism demo`, shortened. It runs on invented data and reads none of your files. Your own answer has the same shape:

```text
WHAT ONISM SAYS

Run your own model for 88% of this work (your extraction requests). Keep your
current model for the rest.

How sure: clear. A quality check on your own extraction requests decided it,
and running it yourself costs about $3.00 a month against $6.53 for this work
now.

Why:
  1. The most common task by request count is extraction.
  2. Your supplied quality check passed for extraction. Review errors before
     switching.
  3. On RTX 4090, a typical request of yours would take about 0.4–0.5 seconds.
```

## Who it pays off for

- **You pay per token** (an API key, `--metered`). A change shows up as money saved, in dollars a month.
- **You're deciding whether to buy or rent a GPU.** The answer names the machine, what renting and buying would cost,
  and whether either costs less than the work does now. If neither does, the answer says so before you spend.
- **You're on a flat plan** ($20 or $100 a month, `--monthly`). Your bill stays the same unless you change plans, so
  the answer is mostly about capacity: how much of your plan's limits your busiest hours use, how much further a change
  would stretch the plan, and whether a cheaper plan would still hold your use.

## Check your own usage, in two steps

**1. Get the estimate.** It reads your logs offline and compares your work with public test scores:

```sh
onism analyze --list-sources     # which AI apps it found, without reading them
onism analyze --ask              # analyze them, asking how you pay
onism analyze ./my-logs --ask    # or only a folder you choose
```

**2. Measure it on your own requests before you change anything.** Public scores often do not carry over to one
person's work ([limitations](https://github.com/nmayp/onism/blob/main/docs/reference/ADVISOR-LIMITATIONS.md)), so whenever
the answer says to move work to a model you run yourself, it ends with the exact commands that test that model on a
sample of your own requests:

```sh
ollama pull MODEL
onism check-quality ./my-logs --candidate MODEL --catalog-id CATALOG_ID --out quality   # shows a preview first
onism analyze ./my-logs --validation quality/validation.json                            # the answer, now measured
```

The second answer reports what was measured on your own requests instead of a best guess ([guide](https://github.com/nmayp/onism/blob/main/docs/guides/VALIDATE.md)).

Useful options:

- `--monthly 20` for a $20 plan, or `--metered` if you pay per token. Without them, savings stay unknown.
- `--details` for the reasoning, `--next` for what would settle an uncertain answer.
- `--out FOLDER` to save `report.md` and `report.json`. Keep them private: they show your usage and costs.
- `--share` for a short result with no names, paths or figures, ending in a link that reports it to the project in one step.
- `--band FILE` to keep the answer in view: `onism band` shows it in a terminal, `--line` in a status line, tmux or a shell
  prompt, `--json` in an app ([guide](https://github.com/nmayp/onism/blob/main/docs/guides/BAND.md)). `onism band --demo` shows one now.

![The Onism band in a desktop app, in VS Code and in a terminal, light and dark, with the whole report in a pane](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/band.png)

## Why agent work usually comes out "hybrid"

Run on 167 real people's coding-agent traffic from two public traces, Onism said hybrid to 122, keep the paid model to
29, run an open model on a rented machine to 15 (mostly people on older paid models that an open model now matches) and
split to 1 ([results](https://github.com/nmayp/onism/blob/main/docs/reference/PUBLIC-USERS.md)).

Hybrid means: keep the paid model in charge, and hand long tool outputs to a smaller model that passes back a short
summary. Two reasons:

- **No open model that fits one workstation comes close enough on public agent tests** to take over a whole job, so the
  paid model keeps planning and calling tools.
- **Much of an agent job's cost is re-reading long tool outputs.** Test logs and file dumps of 2,000 tokens or more are
  read again on every later step. Replacing them with a summary is the part that pays.

A mix has to save at least 5% of the job's cost; below that, the answer is to keep what you have. Chat, extraction and
other repeated work is judged differently and can come out "run your own", as in the demo above.

A hybrid answer ends with the commands that set it up. Your agent then runs commands that print a lot through
`onism condense`: short outputs pass through unchanged, and for a long one the paid model gets the helper's short report,
any error lines it left out, word for word, and the file with the full output
([how it works](https://github.com/nmayp/onism/blob/main/docs/guides/ADVISOR.md#acting-on-a-hybrid-answer)):

```sh
onism setup-helper --helper MODEL           # prints the steps; reads and writes no file
onism condense --helper MODEL -- pytest -q  # what your agent then runs
```

The public runs all used the same computer (a 24 GB GPU), so 157 of 167 got the same helper model. With your own
machine in the profile, you get the helper that fits yours.

## How accurate is it?

Agent jobs are recognized from the shape of the logs (tool calls and their outputs), not from what the prompts say.
Other requests are labeled from their wording, and on real people's prompts those labels are often wrong: precision is
91% for writing, 55% for coding, 39% for math and 14% for analysis
([limitations](https://github.com/nmayp/onism/blob/main/docs/reference/ADVISOR-LIMITATIONS.md)). Two things limit the
damage:

- The label model may only propose coding and debugging, and its labels never make a request
  count as routine work, which gets a looser bar.
- Whenever the answer says to run your own model, it ends with `onism check-quality`, which tests that model on a sample
  of your own requests (step 2 above). Its result replaces the public comparison for that task, so the final answer rests
  on your own requests, not on a label.

## Video walkthroughs

Each walkthrough runs for 24 seconds and uses example logs in Onism 0.5.1. Select an animation to open the 1080p video.

### Local logs

The animation at the top of this page ([1080p video](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/local.mp4)).

### Cloud sessions

[![Import cloud sessions into a ledger and analyze the results](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/cloud.gif)](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/cloud.mp4)

### Cloud and local together

[![Analyze cloud and local sessions together in one report](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/both.gif)](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/both.mp4)

## More

- [Full guide](https://github.com/nmayp/onism/blob/main/docs/guides/ADVISOR.md): every command, the profile file and how each decision is made
- [Supported apps](https://github.com/nmayp/onism/blob/main/docs/guides/SOURCES.md) · [Cloud agent sessions](https://github.com/nmayp/onism/blob/main/docs/guides/SESSIONS.md) · [Sharing a short result, ccusage and llmfit](https://github.com/nmayp/onism/blob/main/docs/guides/COMPANIONS.md) · [Agent skill](https://github.com/nmayp/onism/blob/main/skills/onism/SKILL.md)
- [Limitations](https://github.com/nmayp/onism/blob/main/docs/reference/ADVISOR-LIMITATIONS.md) · [Results on public data](https://github.com/nmayp/onism/blob/main/docs/reference/PUBLIC-CHECK.md) · [Reproduce the comparisons](https://github.com/nmayp/onism/blob/main/bench/advisor_bench/README.md) (`python -m bench.publish --check`)
- [Contributing](https://github.com/nmayp/onism/blob/main/CONTRIBUTING.md) · [MIT license](https://github.com/nmayp/onism/blob/main/LICENSE) · [Data credits](https://github.com/nmayp/onism/blob/main/THIRD_PARTY_NOTICES.md)
