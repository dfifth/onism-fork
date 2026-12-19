# The band: Onism's answer kept in view

`onism band` shows Onism's last answer in a few lines, or in one, so it can sit in a terminal, a status line, a shell
prompt or an app while you work. It reads a small file that `onism analyze` writes; it never reads your logs itself, so it
is fast enough to run on every redraw.

![The Onism band in a desktop app, in VS Code and in a terminal, light and dark, with the whole report in a pane](https://raw.githubusercontent.com/nmayp/onism/main/docs/assets/band.png)

```sh
onism band --demo                                   # the demo's answer; reads none of your files
onism analyze --ask --band ~/.onism/band.json       # your answer, saved for the band
onism band --from ~/.onism/band.json                # the answer and its plan
onism band --from ~/.onism/band.json --line         # one line
onism band --from ~/.onism/band.json --json         # for an app or an editor
onism band --from ~/.onism/band.json --report       # the whole report, in Markdown
```

Set `ONISM_BAND=~/.onism/band.json` once and `--from` can be left out everywhere below.

## What it shows

```text
O: ONISM   Hybrid · How Sure: Clear


Why: On Public Tests Of Agent Work, Scored Out Of 100, The Best Model You
Could Run Yourself, glm-5.3, Gets 25 Points Lower Than What You Use Now;
Your Jobs Run 71+ Steps In A Row, Where One Wrong Step Can Spoil The Job, So
It Would Have To Be Within 5 Points.


Your Plan, From Your Logs

1  Keep gpt-5.5 As The Boss: It Plans, Decides And Edits.
2  Hand Long Command Outputs To A Helper: 130 Of Your 633 Bash Calls Printed
   2,000+ Tokens.
3  Ask Your Helper Agents For Short Reports: Each Now Hands Back About
   72,000 Tokens, Which The Boss Carries For The Rest Of The Job.
4  Which Helper: Now gpt-5.6-luna, A Cheaper Paid Model; Next qwen3.8-27b On
   A 24 GB GPU.


● onism setup-helper --helper gpt-5.6-luna --hosted


Report From 2026-12-19 · 877 Requests · All Of It: onism band --report
```

It has the website's look, kept plain: every word bold and capitalized in the terminal's own black or white (commands,
and names with a digit such as `gpt-5.6-luna`, stay as they are typed), each part two blank rows from the next, and red
only for small marks: the colon of `O:`, the steps' numbers and the dot before the command to run next. In a color
terminal 84 columns or wider, two small red butterflies, drawn in braille dots, sit to the right of the rows under the
title. With `NO_COLOR`, or into a pipe, it is the same text without the bold, the red and the butterflies.

- The kind of answer (keep, run your own, split, hybrid, measure first) and how sure Onism is.
- Why, in one sentence: what the report says right after "How sure".
- The plan, step by step, as the report gives it under "Your plan, from your logs": the first sentence of each step. An
  answer without a plan lists its reasons, under "Reasons". A step that only names the command to run next is left out,
  since that command has its own line.
- The command to run next, when the answer has one (`onism check-quality` before you switch, or `onism setup-helper`).
- The date of the answer, and where the whole report is. A band 30 days old or more says so and how to refresh it.

`onism band --report` prints the whole report the band came from, in Markdown: `onism analyze --band FILE` writes it
beside the band (`band.json`, `band.md`). `onism band --demo --report` prints the demo's.

Every word is read from the report, nothing is recomputed. The band file holds no prompts, outputs or file paths, but it
names models and amounts: keep it, and the report beside it, as private as `report.json`.

`--line` is short enough for a status bar: `O: ONISM · Hybrid · Clear · Keep gpt-5.5 As The Boss`, the first step
up to its colon. With no band file yet it prints a hint and exits 0, so a status line does not fill with errors before
your first `onism analyze --band`.

## Where to put it

**Any terminal.** Run `onism band` when you want to look. It is bold, with its red marks, when it writes to a terminal and `NO_COLOR` is
not set.

**tmux.** In `~/.tmux.conf`:

```sh
set -g status-interval 60
set -g status-right '#(onism band --line)'
```

**A shell prompt.** bash, in `~/.bashrc`:

```sh
PROMPT_COMMAND='printf "\n%s\n" "$(onism band --line)"'
```

zsh, in `~/.zshrc`:

```sh
precmd() { print -P "%F{8}$(onism band --line)%f" }
```

**starship.** In `~/.config/starship.toml`:

```toml
[custom.onism]
command = "onism band --line"
when = true
format = "[$output]($style) "
```

**A coding agent's status line.** Most terminal agents can show the output of a command under the prompt. Point that
setting at `onism band --line`. It ignores anything the agent writes to its standard input.

**An app or an editor.** `onism band --json` prints the band as JSON (`kind: "onism-band"`, `version: 1`), with these
fields: `verdict`, `label`, `headline`, `sure`, `why`, `plan` (`title` and `steps`; `why` and `plan` are missing from a band file written before them),
`costs` (`now`, `yourself`, in dollars a month), `saving` (low and high share, hybrid answers only), `next`, `requests`,
`created` and `demo`. `onism band --report` gives an app the whole report to show beside it. A plugin can draw it in the app's own style; a
separate plugin does this for one agent app, above the prompt, in its terminal, desktop and editor versions alike.

## Keeping it fresh

The band changes only when you run `onism analyze ... --band FILE` again: add `--band` to the command you already use. The
band and its report are each replaced in one step, so a status line never reads half of one.
