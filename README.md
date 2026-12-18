# Onism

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

The analysis runs offline and saves nothing unless you ask.

## Try it

Needs Python 3.10 or later.

```sh
pip install onism
onism demo        # invented example data, reads none of your files
```

## Check your own usage, in two steps

**1. Get the estimate.** It reads your logs offline and compares your work with public test scores:

```sh
onism analyze --list-sources     # which AI apps it found, without reading them
onism analyze --ask              # analyze them, asking how you pay
onism analyze ./my-logs --ask    # or only a folder you choose
```

![An Onism answer for local agent logs](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/local.png)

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

## More

- [Full guide](https://github.com/nmayp/onism/blob/main/docs/guides/ADVISOR.md): every command, the profile file and how each decision is made
- [Supported apps](https://github.com/nmayp/onism/blob/main/docs/guides/SOURCES.md) · [Cloud agent sessions](https://github.com/nmayp/onism/blob/main/docs/guides/SESSIONS.md) · [Sharing a short result, ccusage and llmfit](https://github.com/nmayp/onism/blob/main/docs/guides/COMPANIONS.md) · [Agent skill](https://github.com/nmayp/onism/blob/main/skills/onism/SKILL.md)
- [Limitations](https://github.com/nmayp/onism/blob/main/docs/reference/ADVISOR-LIMITATIONS.md) · [Results on public data](https://github.com/nmayp/onism/blob/main/docs/reference/PUBLIC-CHECK.md) · [Reproduce the comparisons](https://github.com/nmayp/onism/blob/main/bench/advisor_bench/README.md) (`python -m bench.publish --check`)
- [Contributing](https://github.com/nmayp/onism/blob/main/CONTRIBUTING.md) · [MIT license](https://github.com/nmayp/onism/blob/main/LICENSE) · [Data credits](https://github.com/nmayp/onism/blob/main/THIRD_PARTY_NOTICES.md)
