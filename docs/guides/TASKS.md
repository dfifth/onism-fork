# Reading task estimates

The advisor uses local text patterns. It looks for instruction words and code
extensions in the first 2,048 characters of the latest user text, falling back
to system instructions. Earlier matches have priority. A reconstructed tool
result takes precedence over words inside it. The first analyzed request in a
session supplies its overall task. Later steps have their own labels. Branches
and changes of topic can make the opening label unrepresentative.

The JSON report's `tasks.requests` lists the request number, primary task,
matching categories, session task, reason and routing flags. No prompt,
answer, path, session identifier or matching text is needed. Treat even this
summary as private. `tasks.profiles` shows totals by primary task including
input and output tokens, peak input, sensitivity cues, tool context, requests
for current information and target coverage.

To correct estimates, provide a map of request numbers to labels, for example
`{"overrides":{"1":"debugging","3":"editing"}}` in the JSON file given to `--profile`. Numbers start at 1
after filtering and deduplication. Recheck them when the files or ordering
change. A correction replaces that request's inferred labels. Review the
original input before marking any work as routine.

Supported labels are `agent`, `debugging`, `code review`, `refactoring`,
`architecture`, `code completion`, `research`, `math`, `analysis`,
`classification`, `extraction`, `translation`, `summarization`, `editing`,
`documentation`, `writing`, `explanation`, `automation`, `coding`, `tool use`,
`conversation`, `document processing`, `question` and `unknown`.

Report labels map to common task names as follows: `coding` is code
generation, `code completion` is completion, `writing` covers creative and
business writing, `analysis` is data analysis, `agent` is multi-step agent
work, `conversation` is greetings and small talk, `document processing` is
work on PDFs, scans, forms and contracts, and `question` is a general
question with no task cue.

## Reading routing cues

Single-turn drafting, editing, documentation, completion, summarization,
translation, classification and extraction can be trial candidates. Prior
assistant turns, tool context, correction language, requests for current
information, sensitivity cues and mixed harder tasks disqualify a request.
The JSON field `difficulty` marks explicit constraints such as sequential
steps, multiple files, corrections or tools as elevated. Other exclusions
get an uncertain label. Length alone never raises difficulty. Input limits
are a separate hardware and deployment constraint.

Weak descriptions, arithmetic, stack traces and code syntax can suggest
a task even without a direct keyword. These fallback cues cannot qualify
a request for migration. Inspect the `cue` field to distinguish them from
explicit wording. Onism supports English only: rules and the task model read
English text, and requests in other languages mostly get no label. Quoting
another task can trigger a false match. Jargon and
implicit constraints are easy to miss. Always review
privacy and consequences before sharing data or moving work.

In a request longer than 700 characters, only the first 450 and last 250
characters are searched for task words, so pasted material in between does
not set the task. Words after 2,048 characters were never searched.

### Task model

When no explicit cue matches, a small offline model may propose `coding` or
`debugging`. It is a multinomial logistic regression over the words, word pairs,
a few symbols and a feature for the size of any pasted material, read from the
first line of the request. It scores fourteen labels (`classification`,
`extraction`, `summarization`, `writing`, `coding`, `code completion`,
`debugging`, `refactoring`, `math`, `analysis`, `research`, `tool use`, `agent`
and `conversation`), but twelve of them are never proposed: four never reached the
validation precision target (`classification`, `summarization`, `writing` and
`refactoring`, with the permissive training data described below) and nine failed a
check on real prompts (see below). The model never labels text that contains no word it knows. Weights
ship in `onism/data/advisor-task-model.json` (about 150 KB, about 2,500 features)
and `bench/advisor/train.py` regenerates them byte for byte from fold 0 of public
English data (see the benchmark notes for the
sources and the label mapping). A per-label probability threshold, chosen on a
validation bucket inside fold 0 for 90% precision, decides when it abstains.
Setting `advisor_lang._MODEL = {}` in code, or the environment variable
`ONISM_TASK_MODEL=off`, disables the model.

The model is advisory. Its labels show the cue "task model" and the risk
"review label", so they never qualify a request for migration and never make it
routine. This holds for every label, including the four that were already
routine, and was decided on the evidence: the labels come from sources with a
recognizable style, so precision on the benchmark does not carry over to real
requests. A label could become eligible only with a lower confidence bound of at
least 0.9 on held-out data that resembles the user's own requests. None meets
that bar.

#### Real-prompt check

The benchmark below uses sources with one recognizable style per label, and its
negatives are not natural. To measure the labels on real traffic, 1,330 and 894
first turns from a public set of real conversations with a hosted chatbot
(WildChat-1M, ODC-By 1.0) were labeled by hand against a written rubric
(rubric), blind to what the advisor
proposed. Sample A was drawn first; sample B is a fresh second sample from a
different shard with a new seed and no prompt in common. Rows were drawn stratified
by what the advisor proposed (explicit rule, model only, nothing), and every number
below is weighted back to the pool the sample came from. Prompts that were
unclear or not in English were dropped (170 of 1,500 and 106 of 1,000). Only prompt
ids and labels are tracked. Numbers are in
`results/advisor-public-v4.json`.

Update, 2026-12-17. Counts from these two samples (rule keywords only, never prompt text) showed words with a second
meaning: "script" (also a film script), "react" (also the verb), "compute" with no word boundary (it also starts
"computer"), "excel" (also "excel at"), and number patterns that read sizes, ranges and dates (1920x1080, 2020-2023) as
arithmetic. Those cues now need the technical sense ("python script", "React component", "in Excel"). Precision of the
shipped wiring, raw counts pooled, before and after: coding 61/119 to 61/95 on sample A and 21/61 to 22/55 on B; math
12/46 to 11/31 on A and 9/41 to 9/20 on B; writing 102/113 to 126/137 on A. No label lost recall except one math
prompt. Because the fixes were found on these samples, the independent check is WildBench v2 (1,024 real WildChat tasks,
CC BY 4.0, categories assigned by a model): the share of each label whose task the benchmark files under the same
category went from 97/144 to 96/138 for coding, 33/106 to 31/60 for math and 54/76 to 57/83 for writing. The routing
table, `onism/data/label-precision.json`, was rebuilt from the current wiring; no label crossed the trust bar that was
not trusted before (writing and conversation still are, the others still are not). A stricter "analysis" cue that
needed a data word nearby was tried and dropped: it lost every correct analysis label in both samples.

A later check, on 707 WildChat first turns labelled by AI models rather than people, found more cue words used outside their sense ("visualize" in an image-prompt template, "fails" and "crash" in stories, "research" in passing). On its held-out half the wrong labels fell from 37.5 % to 10.1 % of the pool, mostly to "unknown", with no loss of recall. Review-only writing cues for image-prompt templates, listing copy and scripted stories then raised writing recall from 18 % to 66 % without making any request routine ([bench/labels](../../bench/labels/README.md)). The routing table above still comes from the hand-labelled samples.

What it shows, for the advisor as it shipped before this check (rules, then the
model), on sample A:

| Label | True rows | Rule-then-model precision (95% CI), recall | Model alone: precision (95% CI) |
|---|---:|---|---|
| writing | 438 | 89% (83-95), 29% | 90% (77-98) |
| coding | 134 | 50% (42-59), 62% | 63% (49-75) |
| conversation | 75 | 61% (48-73), 47% | 31% (21-44) |
| math | 47 | 27% (16-37), 62% | 19% (11-29) |
| debugging | 39 | 45% (17-75), 19% | 77% (0-100) |
| research | 31 | 3% (0-8), 3% | 9% (0-28) |
| summarization | 12 | 58% (31-81), 81% | 44% (0-79) |
| analysis | 10 | 15% (0-31), 40% | 0% (0-0) |
| classification | 4 | 12% (0-40), 43% | 0% (0-0) |
| refactoring | 4 | 100% (100-100), 32% | never proposed |
| extraction | 1 | 0%, 0% | 0% (0-0) |
| tool use, agent, code completion | 0 | 0% (every prediction is wrong) | 0% |

Macro F1 over the labels present is 0.34 for the rules alone, 0.34 for rules then
model (95% interval 0.29 to 0.42) and 0.12 for the model alone, against 0.61 and
0.71 on the benchmark. The model alone fired `tool use` on 154 of the 1,330
prompts (as drawn) and was right on none. Sample B agrees: the model alone was
wrong on all `tool use` (98 predictions), `classification` (11), `extraction` (8),
`analysis` (8) and `research` (7) predictions, and its `math` and `conversation`
precision was 28% (14-47 and 14-44). Real traffic is mostly writing requests
and questions that no label covers, so a narrow label seldom fires correctly.
Rule labels also lower precision on real prompts: `math` 26% and `research` 0%
from rules alone.

The labeling has limits. One person labeled both samples. A second pass over a
shuffled random subset of 300 prompts, made without reference to the first pass,
agreed on 98% of prompts (Cohen's kappa 0.976 over all labels). This is the same
labeler in one sitting, so it measures consistency, not independent agreement, and
it is not a noise ceiling: real disagreement between raters, mostly among
`writing`, `editing`, `question`, `explanation` and `other task`, will be larger.
There are no true `tool use`, `agent` or `code completion` prompts in either
sample, so nothing can be said about those labels' recall on real traffic beyond
the fact that the model proposes them where they do not apply.

**Policy.** The model alone is never proposed for a label whose 95% upper
confidence bound on precision stayed below 0.5 on sample A. That removes
`classification`, `extraction`, `code completion`, `math`, `analysis`, `research`,
`tool use`, `agent` and `conversation` from the model's output, and leaves
`summarization`, `writing`, `coding` and `debugging` (`refactoring` was already
off); with the permissive weights only `coding` and `debugging` pass the
validation bar as well. The list is written in the weights file as `suppressed` and in
`bench/advisor/natural-policy.json`; explicit rules are untouched. The policy was
set from sample A, so A cannot judge it. Sample B did: with the policy the shipped
wiring (rules, then model) drops 91 `tool use`, 9 `classification` and 8
`extraction` labels that were all wrong, raises `conversation` precision from
44% (26-59) to 88% (60-100), and moves macro F1 from 0.225 to 0.238 (intervals
0.18 to 0.28 and 0.19 to 0.30, so the change is within noise) while coverage
falls from 55% to 49%. On the benchmark the same policy lowers the wiring's macro
F1 from 0.607 to 0.372, because the benchmark rewards exactly the labels that fail
on real prompts. Treat the benchmark numbers below as measuring style recognition.

**Recommended, not applied.** The explicit rules for `classification`,
`extraction` and `summarization` are marked routine, which lets a request qualify
for a trial migration. On real prompts they fired on text of another kind far more
often than correctly (for example 0 correct of 16 `classification`, 12
`extraction` and 10 `summarization` labels on sample B, where only 2 prompts were
summaries). Their evidence is too thin to set a precision, but the sign is clear.
Until a larger natural sample exists, treat those labels as review-only. The
`math`, `analysis` and `research` rules need narrower wording. These changes were
not made here because they would be tuned on the same samples.

#### License of the weights

The weights that shipped first were trained partly on Dolly 15k (CC BY-SA 3.0,
used for `classification`, `extraction`, `summarization` and `writing`) and on ARC
questions (CC BY-SA 4.0, as negatives), plus two sets, code instructions 122k and
Glaive function calling, whose hub cards say Apache-2.0 but whose model-written
parts have no stated provenance. The weights hold only word statistics, not text,
and whether a share-alike license reaches a classifier trained on the text is not
settled. We do not rely on either reading.

The default weights now use only MIT, Apache-2.0, CC0 and CC BY sources: MBPP (CC BY
4.0), HumanEval, CanItEdit, GSM8K, MATH, LitSearch, DataBench, SWE-bench Multilingual,
MMLU, CommonsenseQA (MIT), BFCL live, TruthfulQA, OASST1 (Apache-2.0), CLINC150 (CC BY
3.0, attribution only) and the task definitions of Natural Instructions v2 (Apache-2.0
for everything but the instances; only the length of one instance per task is read).
`classification`, `extraction`, `summarization` and `writing` now rest on 222, 55, 17 and
10 task definitions, so the model proposes none of those four; those labels come from the
rules. Credit the dataset authors if you redistribute the weights. This is a statement
of how the weights were built, not legal advice.

Quality against the share-alike weights, rules then model (macro F1 over the fourteen
labels, the gate was a gap of at most 0.03 on all three sets):

| Set | Share-alike | Permissive | Gap |
|---|---:|---:|---:|
| Benchmark fold 1, before the policy | 0.607 | 0.574 | -0.034 |
| Benchmark fold 1, with the policy | 0.372 | 0.357 | -0.015 |
| Natural sample A, before / with the policy | 0.341 / 0.335 | 0.350 / 0.338 | +0.009 / +0.003 |
| Natural sample B, before / with the policy | 0.225 / 0.238 | 0.225 / 0.239 | 0.000 / +0.001 |

Without the policy the gap on the benchmark is just outside the gate, and the model
alone is far behind (0.714 against 0.529, because it loses the four Dolly labels and
about half of `coding` recall). With the policy, the product of the two weight sets
differs by at most 0.015 on every set, because the model no longer proposes most of
the labels they differ on. Only the permissive weights are distributed in this release. The other results
above are historical comparisons. Setting `ONISM_TASK_MODEL=off` or the former
`ONISM_TASK_MODEL=sharealike` option uses rules alone.

#### Benchmark results

Recorded held-out results give
precision, recall, F1, macro F1 with intervals, coverage and abstention
separately per label, for the rules alone, the model alone and the shipped
wiring, with and without pasted material, plus per-source behavior and
leave-one-source-out tests. They describe the share-alike weights before the
policy, from an earlier development version. Held-out evidence exists for the fourteen labels
above. It is thin for `debugging`, `refactoring` and `code completion` (38, 38
and 80 held-out rows from one source each) and absent for `architecture`,
`code review`, `document processing` and the labels that only rules assign
(`translation`, `editing`, `documentation`, `explanation`, `automation`),
which are checked by unit tests only. The rules often lower precision. Explicit
words such as "code", "function" or "fails" fire on text about something else and
take precedence, so the model alone scores higher than the shipped wiring on this
benchmark. Read `by_source_hybrid_instruction_only` and `cross_source` in that
file before trusting a label, and read the real-prompt check above before trusting
any of them.

### Inspecting and correcting labels

By default each row keeps the fields listed above. A caller that passes
`detail=True` to `advisor_tasks.analyze` gets these extra fields, with no existing
field renamed or changed:

- `label_details`: one entry per matched label with `label`, `cue` and
  `confidence`. Confidence is the model's probability for a "task model" label and
  `null` for rule, indirect, structural and manual cues, which are not scored.
- `model_suggestion`: the model's own confident suggestion (`label` and
  `confidence`), or `null`. It is shown even when a rule took precedence, so a
  reader can see where the two disagree.
- `follows_session_objective`: whether this request's label equals the label of
  the first request in its session (`session_task`). A session's opening label can
  misdescribe later work, so both are kept.
- `indicators`: `complexity`, `context_requirement`, `tool_dependence`,
  `modality_requirement`, `automation_potential` and `small_model_suitability`,
  each with a `level` and the `signals` that triggered it. They come from
  explicit wording and structure (stated steps, length, files or a repository,
  tool context, prior turns, image or file words, repetition) and are not a
  measurement of model quality. "plausible" for a smaller model means routine,
  single-turn, low complexity and text only. Nothing here has held-out evidence.

Corrections are the `overrides` map described at the top of this guide. They
replace a request's labels, show as the cue "manual correction" and persist as
long as the profile file is kept. A dedicated `--labels FILE` option would need
`advisor.py` to read the same `{"overrides": ...}` map and to pass `detail=True`
so that `tasks.requests` lists each label with its cue and confidence.

A repeat has an earlier example in input order with the same task and
normalized system text and prompt, ignoring case, whitespace variation and
numbers in the prompt. For routine work with a matching system instruction
of at least 24 characters, the instruction alone defines the template.
This can group unrelated data. The first occurrence is never a repeat.
Frequency suggests where a simple parser or fixed rules might help. It
provides no evidence that a replacement will meet your requirements.

## Discovering similar workflows

Look at `tasks.clusters` for repeated wording even when the data changes.
Use the first request number to find the corresponding entries in
`tasks.requests`. Cluster IDs are local to the current input order.
Each group lists the number of requests, sessions and total tokens.
A shared opening may hide different tasks. Check the original requests.

The advisor groups by primary task and compares each request to earlier
examples. It takes up to 24 word tokens from the first 1,024 characters,
case-folds and normalizes digits, and builds a set of adjacent word pairs.
It chooses the highest Sørensen–Dice overlap (twice the number of common
pairs divided by the combined pair counts) at or above 0.65. This cutoff
is a heuristic. The first member stays fixed to limit drift. With fewer
than three distinct pairs, short prompts often go ungrouped. Each task can have 128 exemplars. Beyond that,
unmatched requests count toward `cluster_limit_skips`. Singletons do
not appear in the cluster summary.

Similarity never changes routing. Only repeated routine classification
or extraction requests qualify for `automation_candidate`. Try a parser
or lookup on independently labeled examples, including unexpected input,
before assuming the task can be automated.

## Historical evidence

Feedback is counted separately from literal equality with supplied
`truth`. Formatting differences can produce mismatches even for valid
answers. Check that the labels are independent, especially before training.
Pairwise comparisons require identical reconstructed messages, target and task.
Conflicting targets for one input exclude that input from comparison.
Repeated trials of one model on one input are averaged before giving each
matched input equal weight. More than 16 models on one input skips that
comparison to bound work. Only catalog names appear directly. Other names
get report-local aliases.

The comparison reports each side's distinct labeled inputs alongside the
matched count. A small intersection limits relevance even when a gap looks
large. `gap_a_minus_b` is the difference of the mean exact-match fractions.
For two or more matches, `leave_one_out_gap` gives the lowest and highest
gap obtained by omitting one matched input at a time. A range crossing
zero means removing one example can reverse the order. The range measures
sensitivity only. It has no statistical coverage guarantee.

These descriptive comparisons cover the subset tried on both models.
Selection, missing context, changing model versions and decoding settings
can all bias the result. No comparison changes a verdict or validates a new
model.

Run `python -m pytest -q tests/test_advisor_tasks.py` to check the decision
rules, future-data isolation, corrections and matched comparisons. The
included 270 synthetic calls cover three labeled workflows. They are a
regression fixture whose templates informed the rules. Their labels cannot
establish accuracy on other people's histories.
