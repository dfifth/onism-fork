# Measure quality on your own requests (opt-in)

`onism analyze` never runs a model. It cannot tell you whether a local model is good enough for your work, so every verdict without your own counts rests on public scores (HEURISTIC). `onism check-quality` is the one command that does run a model. It replays a small, seeded sample of your own requests on one candidate, scores the replies, and writes counts that `onism analyze --validation FILE` uses to decide that task.

For the helper the plan suggests, `onism check-helper` measures report size and kept facts on your own long command outputs, with the same preview, confirmation and spend cap.

Nothing here runs unless you type this command and confirm its preview. The default `analyze` path makes no network connection and does not import this code (a test blocks sockets and fails if it reaches it).

## Steps

```sh
# 1. Preview only: what would be sent, where, and the cost. Nothing is sent.
onism check-quality history/ --candidate qwen3:4b --dry-run

# 2. Run it after reading the preview. --yes confirms; without it you are asked and only "yes" continues.
onism check-quality history/ --candidate qwen3:4b --out validation-run --yes

# 3. Review validation-run/spot-check.csv, fill the verdict column with pass or fail, then import.
onism check-quality --import-labels validation-run/spot-check.csv --validation validation-run/validation.json

# 4. Use the evidence.
onism analyze history/ --profile profile.json --validation validation-run/validation.json
```

A profile can name the files instead: `"validation": ["validation-run/validation.json"]` (relative to the profile). Set `minimum_success` in the profile to choose the bar its lower bound must clear (90% by default).

## What it does

1. Reads your history with the same readers as `analyze`.
2. Groups requests into workflows by repetition and structure, not by weak task labels: identical normalized templates first (at least 5 requests), then similar-wording clusters, and a task label only for requests that neither found. The basis is printed for each workflow. Workflows are ranked by list-price spend and the top ones are validated (default 3).
3. Never samples requests with sensitive cues (email addresses, passwords and similar), tool calls or results, rejected answers, or more than `--max-input-tokens` (6000) input tokens. They stay out of the preview and the run.
4. Draws a seeded sample per workflow (default 30, total at most `--max-requests`, default 150), stratified by input length, one request per distinct conversation. The same `--seed` gives the same sample. When enough requests were marked accepted, only accepted outputs are used as references; supplied targets (`truth`) outrank logged outputs.
5. Prints a preview: the destination, every request number to send with its token count, limits, the reference used, the check chosen, and the cost for a hosted candidate. It then asks you to confirm. `--dry-run` stops there.
6. Replays the requests one at a time, in a seeded shuffled order, so that cancelling or hitting a limit still leaves a random subset. Limits: `--timeout` per call (60 s), `--retries` (1, with backoff, for 429, 5xx and timeouts), `--max-tokens` (512), `--max-minutes` (30), and a stop after 5 errors in a row. Ctrl-C ends the run and writes what finished.
7. Scores and writes `validation.json` and `spot-check.csv` into a new directory (created 0700, files 0600).

## Where requests may go

| Candidate | Rule |
|---|---|
| Local | A base URL whose host is `localhost` or a loopback address. Default `http://localhost:11434` with `--api ollama` (`POST /api/chat`). `--api openai` posts to `<base-url>/chat/completions`. No other host is contacted. Names other than `localhost` are never resolved. |
| Hosted | Refused unless you give `--hosted-approved`, `--max-usd AMOUNT`, `--api-key-env NAME` and an `https` URL. The catalog price must be known for the model (or `--catalog-id`); an unknown price is refused, not guessed. The preview shows expected and worst-case cost. A run is refused when the expected cost exceeds the cap, and stops before any request whose worst case would pass it. Spend is counted from the server's reported usage, or worst case when it reports none. |

The request goes over a direct connection with no proxy lookup and no redirects, and a reply larger than 2 MiB is an error. The only credential read is the one environment variable you name, sent as a bearer token to the one host you named and never printed or stored. Only the messages of each request are sent: no file paths, ids, timestamps or other requests.

## How replies are scored

Deterministic checks come first and nothing is scored by a model unless you ask.

| Workflow's reference outputs | Check |
|---|---|
| At least 90% parse as JSON objects or arrays | Equality as JSON values (key order ignored, `true` is not `1`). A reply that is not JSON fails and is counted as invalid JSON. |
| All short (200 characters or less, at most 3 lines) | Exact match after trimming, collapsing whitespace and ignoring case. |
| `--regex PATTERN [--regex-group N]` | The captured text must match between reply and reference. |
| `--check-command "program args"` | Your command, split with shell quoting rules but run without a shell, with the reply on standard input, in an empty scratch directory with only `PATH` in its environment. Exit 0 passes. It is listed in the preview. Nothing from your conversations is ever executed. |
| Long free text | No deterministic check applies. The workflow has no automatic count; use the spot-check sheet. |

A reply or reference that cannot be graded (for example the regex finds nothing in the reference) is an error: counted apart, never a pass or a fail. Network errors are the same.

`--judge MODEL --judge-criteria TEXT --judge-approved` additionally asks a model at the same loopback endpoint to grade each reply with the repository's judge. The prompt, reference and reply go to it, as the preview says. Judge verdicts are reported but are never evidence, because nobody has measured that judge on your work.

## Human spot-check

`spot-check.csv` holds up to `--sheet-size` (25) random replies per workflow with your prompt, the reference and the candidate's reply, and no automatic verdict, so your judgment is blind to it. It contains your text, so keep it private. Write `pass` or `fail` in the `verdict` column and leave a row blank to skip it; any other value is an error. `--import-labels` records the verdicts in `validation.json` by pair id.

## What goes into the evidence

`validation.json` holds no prompt or output text, only request numbers, workflow ids, booleans and counts, with exact Clopper-Pearson 95% intervals per workflow. Counts are rebuilt from the pair records every time, never read from a stored total.

For each task, the advisor takes a workflow's human verdicts when there are at least 10 of them, and otherwise its deterministic check, then adds the counts of the workflows sharing a task. It records successes and total for `(task, model, route)` at the MEASURED level, with the one-sided 95% lower bound that the own-or-frontier decision compares with `minimum_success`. For example 28 of 30 has a lower bound of 80.5%, which passes a minimum of 0.80 and fails a minimum of 0.81; 27 of 30 (76.1%) fails both. Counts you put in the profile `outcomes` take precedence, and a model the advisor cannot recommend (not in its catalog) is shown in the report's `validation` block but cannot decide a task.

New keys: `validation` in the profile and `--validation` in `analyze`; in `report.json` a `validation` list (candidate, per-workflow counts and intervals, used and skipped records with reasons); the measured task's reasons in `own_or_frontier` say "measured on your own requests".

## Limits

- Small samples. 30 requests give a wide interval; at 28 of 30 the plausible rate runs from about 78% to 99%. The advisor uses the lower bound, so a good model on a small sample can still fail a strict gate.
- Exact and JSON-equality checks are strict. A correct answer in different words fails, so counts for free text are conservative, and a human verdict can be higher.
- Against logged outputs the result is agreement with what you already received, not correctness. Only accepted outputs or supplied targets are closer to ground truth.
- Output length, tone and format changes are not scored except through the check you chose. Latency measured here is recorded per workflow but is not fed to the optimizer, which still needs your own `max_latency_ms` evidence. Where the server reports output tokens, `validation.json` also records each workflow's `output_tokens_per_second` (over `speed_calls` calls), shown under `onism analyze --details`. It is measured end to end, so it includes prompt reading, and it does not decide the answer.
- It measures the sampled workflows and the one model, quantization and runtime you ran. It says nothing about other tasks, other models, tool use, long contexts, or later model updates.
- Pooling workflows of the same task hides a weak template. Read the per-workflow counts in the report.
- It is not a guarantee. Keep your original route available and check a fresh sample after switching.

## A real run, for reference

This ran on 2026-12-17 on a 4-core cloud computer with no GPU, against Ollama 0.40.23 serving the model `onism analyze examples/advisor/history --next` suggested (Llama 3.2 3B Instruct, Q4_K_M, 2.0 GB download). Steps 1, 2 and 4 above ran as written, using the commands Onism printed.

- 30 requests sent in 101 seconds. Speed: 12.2 output tokens a second, median call 3.1 s, slowest 5% 5.7 s.
- Score: 0 of 30 under exact match (95% interval 0% to 11.6%). This is the right answer. The bundled example history is synthetic: its prompts say "Extract totals from invoice 72" without the invoice, and every logged answer is "42". The model asked for the invoice each time.
- `onism analyze ... --validation quality/validation.json` used the file. It kept the hosted model, shows the measured speed, and ends with "Measured on your own requests: llama-3.2-3b-instruct passed 0/30 of your extraction requests."

On your own history the score depends on your requests. The run shows that the parts between your logs and the answer work against a real model server.

## Simulated results are never measurements

A validation file records which kind of backend produced it (`backend.kind` in `validation.json`): `endpoint` for a real model server, `simulated` when the server announced itself as a test double (header `X-Onism-Simulated: 1`, set by the repository's own test server), or when you pass `--simulated` or set `ONISM_SIMULATED_BACKEND=1`. `onism analyze` labels evidence from a simulated file SIMULATED instead of MEASURED, puts a SIMULATED line first in the limitations, and shows the note in the "Quality check on your own requests" section. A file with no recorded backend is flagged as unverified provenance. Any counts quoted in documentation or in test output that came from the test server are fixtures, not results.

With `--api openai`, give the base URL with its version prefix (for example `http://localhost:8089/v1`): the tool appends `/chat/completions`. A base URL without the prefix makes every call fail and the run stops early with "repeated errors" after five.
