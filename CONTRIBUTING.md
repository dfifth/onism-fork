# Contributing to onism

## Share a result from your own logs

Run `onism analyze` locally and use the beta feedback form if you choose to share a result. Describe the type of work, billing model, recommendation and what happened. Include only optional rounded amounts. Wrong recommendations and decisions to keep your setup are valuable.

## Report a bug or a wrong verdict

Use invented records that demonstrate the problem. Include your Onism version, operating system, command with example paths and the expected and actual decisions. Keep private reports, logs, invoices, keys, settings and screenshots out of issues. See [the security policy](SECURITY.md) for private reporting.

## Change code

- Use your GitHub no-reply address for commits. Before merging on GitHub, turn on **Keep my email addresses private**
  in [email settings](https://github.com/settings/emails). CI checks both author and committer addresses on merges too.
- Start from the [code map](docs/reference/CODE-MAP.md): where each step of an answer is made, and which tests cover it.
- Python 3.10+. The library, the command line and the checks use the standard library only.
- Install from a clone with `pip install -e ".[dev]"` and run `pytest -q` before opening a pull request. CI runs it on
  Python 3.10, 3.12 and 3.14.
- No setting that changes a result has a default in code: a missing setting stops the run. Keep it that way.
- A change to a decision rule needs a test with invented data that fails for the reason it tests.
- Tests and examples use invented data only.
