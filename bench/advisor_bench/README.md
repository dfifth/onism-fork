# Advisor public benchmark table

Question: can the advisor attach real public per-model scores to its recommendations without anyone typing them, and can it say when they are too weak to use? The table is built by a script from public files and every number can be re-checked.

## Sources

All files were downloaded on 2026-12-15. Each source's SHA-256 (for several files, the digest of the sorted per-file digests) is recorded in the table, and `check.py` verifies it.

| Source | License | Used for |
|---|---|---|
| [Epoch AI benchmarking hub](https://epoch.ai/benchmarks), archive [benchmark_data.zip](https://epoch.ai/data/benchmark_data.zip) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 22 benchmark columns: results Epoch ran itself and third-party results it compiled (code, math, knowledge, agentic work, instruction following, data analysis, PDF tasks) |
| [Vectara hallucination leaderboard](https://github.com/vectara/hallucination-leaderboard), README table dated 2026-11-30 | Apache-2.0 | Factual consistency of generated summaries |
| [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html), file [data_overall.csv](https://gorilla.cs.berkeley.edu/data_overall.csv) | Apache-2.0 (the [gorilla repository](https://github.com/ShishirPatil/gorilla/blob/main/LICENSE); the page states no separate data license) | Tool calling |
| [tau-bench leaderboard](https://taubench.com/), the 30 files `submissions/<name>/submission.json` listed in its manifest | MIT (the [tau2-bench repository](https://github.com/sierra-research/tau2-bench/blob/main/LICENSE); the site states no separate data license) | Tool-and-policy agent tasks (text domains and banking knowledge) |
| [Stanford HELM](https://crfm.stanford.edu/helm/) public release tables: capabilities v1.15.0, lite v1.13.0, long-context v1.0.0, finance v1.0.0, each with its schema | Apache-2.0 (the [HELM repository](https://github.com/stanford-crfm/helm/blob/main/LICENSE); the results bucket states no separate data license) | Instruction following, translation, classification, document questions, long inputs |
| [RULER](https://github.com/NVIDIA/RULER) README results table | Apache-2.0 | Long-context accuracy of open-weight models |

Upstream terms of the compiled third-party results (inside Epoch's files and the HELM tables) were not independently reviewed; the license column is the one the compiler states. The pinned SWE-bench per-instance files of transfer_v1 are not used or redistributed; SWE-bench Verified enters only through Epoch's own aggregate runs. The Epoch archive had changed since the first download on 2026-12-14 (a different digest), but all 511 scores of the earlier table are reproduced unchanged.

Looked at and left out, with the reason:

- LMArena leaderboard dataset ([Hugging Face](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset), CC BY 4.0). Its numbers are Elo-style preference ratings, not success rates, so no row enters this table: turning a rating gap into a rate would invent a number. The ratings are kept apart, in `onism/data/preference-votes-*.json` (built by `votes.py`), and used only for what two ratings state, the share of votes one model is expected to win against the other: a cross-check of an "own" verdict (see [Votes as a cross-check](#votes-as-a-cross-check)).
- Hugging Face Open LLM Leaderboard contents (IFEval and others): the dataset declares no license.
- Artificial Analysis: its terms were not reviewed for redistribution of aggregates, so no column that Epoch cites to it was used (SciCode).
- OmniDocBench (document parsing, Apache-2.0 repository): its README table names models without provider or version. Exactly one of 43 names equals a catalog name, so no pair exists.
- olmOCR-bench (ODC-BY dataset card): the dataset card carries the test cases but no per-model table; none was read from other pages.
- Other Epoch columns (for example Fiction.LiveBench, CL-bench, HLE, ARC-AGI, WeirdML, LMCA, DTBench, SimpleBench, BALROG) have no task label that they defensibly map to, or match fewer than two catalog models. SciCode and WebDev Arena were not used for the reasons above.
- WMT, FLORES, JSON-schema or structured-output suites: no openly licensed per-model aggregate table for catalog models was found in this search. Translation therefore rests on HELM's WMT 2014 only.
- HELM long-context (RULER SQuAD, RULER HotPotQA, MRCR, InfiniteBench En.MC) is read and counted, but it adds no row: 10 of its 11 model names equal no catalog id (they carry dates the undated catalog ids lack), and the eleventh fails the release-date window.

## Matching rules

Names are matched to the bundled catalog ([catalog-2026-12-14](../../onism/data/catalog-2026-12-14.json)) only by exact or unique rules. Nothing is fuzzy.

1. Epoch rows: lower-cased model version; a trailing reasoning-effort word (minimal, low, medium, high, xhigh, max, none, unknown) becomes the row's setting; the rest must equal the part after the provider of exactly one catalog id. Alias ids (~) and variant ids (:) are never targets. A dated name never matches an undated catalog id and the reverse.
2. A date guard rejects rolling aliases: Epoch's release date and the catalog's release date must both exist and differ by at most 90 days. This caught `deepseek-chat`, whose hub row is dated 340 days after the catalog's model.
3. Vectara rows: the full id must equal a catalog id or its recorded Hugging Face id, case-insensitively.
4. Berkeley function-calling and tau-bench rows have no release date. A mode suffix "(FC)" or "(Prompt)" becomes the protocol; the remaining name, lower-cased, must equal the part after the provider of exactly one catalog id, and the same name must appear in Epoch's model metadata with a release date within 90 days of the catalog's. A name without that witness is counted as date-rejected.
5. HELM rows: the run's `provider_name` key (first underscore read as a slash) must equal a catalog id or the recorded Hugging Face id of an open-weight catalog entry, and HELM's own release date for that model must be within 90 days of the catalog's.
6. RULER rows: the Hugging Face repository in the row's link must equal the recorded Hugging Face id of exactly one open-weight catalog entry.
7. In the advisor, a model id matches a table id only if it is identical or reaches it through the repository's documented alias rule (`advisor_hardware.canonical`), and only if that is unique.

Unmatched rows are counted, not stored. Names that contain a word the repository's text rule bans (vendor model names) can never be stored; they are counted per benchmark in the last column of the table below (in brackets) and in the table as `unmatched_names_with_banned_word`. The catalog snapshot omits those models as well. Settings, harnesses, shots, user simulators and benchmark versions stay as separate rows: a comparison needs one score per model and the same protocol.

| Benchmark | License | Source rows | Stored | Models | Rejected by release date | Unmatched names (with a banned word) |
|---|---|---:|---:|---:|---:|---:|
| SWE-bench Verified (Epoch runs) | CC BY 4.0 | 35 | 13 | 13 | 0 | 20 (8) |
| Aider polyglot | CC BY 4.0 | 72 | 8 | 8 | 1 | 62 (8) |
| LiveBench coding average | CC BY 4.0 | 54 | 7 | 7 | 1 | 44 (4) |
| MATH level 5 (Epoch runs) | CC BY 4.0 | 108 | 11 | 11 | 0 | 97 (16) |
| OTIS Mock AIME 2024-2025 | CC BY 4.0 | 334 | 120 | 83 | 3 | 211 (57) |
| LiveBench mathematics average | CC BY 4.0 | 54 | 7 | 7 | 1 | 44 (4) |
| GSM8K | CC BY 4.0 | 170 | 2 | 2 | 0 | 91 (2) |
| GPQA diamond (Epoch runs) | CC BY 4.0 | 356 | 119 | 82 | 3 | 234 (57) |
| MMLU | CC BY 4.0 | 217 | 11 | 9 | 0 | 127 (11) |
| SimpleQA Verified (Epoch runs) | CC BY 4.0 | 119 | 57 | 56 | 0 | 62 (19) |
| LiveBench reasoning average | CC BY 4.0 | 54 | 7 | 7 | 1 | 44 (4) |
| Terminal-Bench | CC BY 4.0 | 201 | 54 | 18 | 0 | 38 (13) |
| TheAgentCompany | CC BY 4.0 | 16 | 4 | 3 | 0 | 11 (3) |
| APEX-Agents | CC BY 4.0 | 72 | 48 | 46 | 0 | 24 (15) |
| DeepSWE | CC BY 4.0 | 69 | 46 | 19 | 0 | 23 (21) |
| FrontierSWE | CC BY 4.0 | 27 | 18 | 18 | 0 | 9 (7) |
| CursorBench | CC BY 4.0 | 53 | 33 | 8 | 0 | 20 (20) |
| GSO | CC BY 4.0 | 42 | 7 | 7 | 0 | 35 (20) |
| OSWorld 2.0 | CC BY 4.0 | 16 | 5 | 5 | 0 | 9 (9) |
| LiveBench instruction following average | CC BY 4.0 | 54 | 7 | 7 | 1 | 44 (4) |
| LiveBench data analysis average | CC BY 4.0 | 54 | 7 | 7 | 1 | 44 (4) |
| GDP.pdf | CC BY 4.0 | 24 | 16 | 16 | 0 | 8 (4) |
| Vectara summary factual consistency | Apache-2.0 | 120 | 43 | 43 | 0 | 77 (10) |
| BFCL V4 overall accuracy | Apache-2.0 | 109 | 14 | 11 | 2 | 93 (6) |
| tau-bench text (airline, retail, telecom) | MIT | 8 | 2 | 2 | 2 | 4 (2) |
| tau-bench banking knowledge | MIT | 29 | 3 | 3 | 6 | 20 (7) |
| IFEval strict accuracy (HELM Capabilities) | Apache-2.0 | 68 | 7 | 7 | 1 | 60 (9) |
| WMT 2014 BLEU-4 (HELM Lite) | Apache-2.0 | 91 | 5 | 5 | 0 | 86 (10) |
| BANKING77 exact match (HELM Finance) | Apache-2.0 | 22 | 2 | 2 | 0 | 20 (3) |
| FinanceBench correct answers (HELM Finance) | Apache-2.0 | 22 | 2 | 2 | 0 | 20 (3) |
| RULER SQuAD (HELM Long Context) | Apache-2.0 | 11 | 0 | 0 | 1 | 10 (0) |
| RULER HotPotQA (HELM Long Context) | Apache-2.0 | 11 | 0 | 0 | 1 | 10 (0) |
| OpenAI MRCR (HELM Long Context) | Apache-2.0 | 11 | 0 | 0 | 1 | 10 (0) |
| InfiniteBench En.MC (HELM Long Context) | Apache-2.0 | 11 | 0 | 0 | 1 | 10 (0) |
| RULER average accuracy | Apache-2.0 | 41 | 6 | 6 | 0 | 35 (0) |

The table has 691 rows for 117 catalog models (102 KB). Epoch rows of models with several reasoning settings stay ambiguous in a comparison: 91 of 520 model-benchmark pairs have more than one distinct score and are never reduced to one.

## Mapping benchmarks to advisor task labels

Each label maps to one family. A family needs `min benchmarks` comparable benchmarks for both models, scored under the same protocol, before a gap is computed. Several mappings are loose proxies, and each family's rationale is stored in the table and shown in the report. Tool use moved out of the agentic family into its own, because function-call accuracy and multi-step task completion are not the same capability.

| Family | Task labels | Benchmarks | Min | Before: usable / ambiguous pairs | After: usable / ambiguous pairs | Models with a usable pair | Unmatched names (summed) |
|---|---|---|---:|---:|---:|---:|---:|
| code | coding, debugging, refactoring | SWE-bench Verified (Epoch runs), Aider polyglot, LiveBench coding average | 1 | 113 / 0 | 113 / 0 | 23 of 23 | 126 |
| math | math | MATH level 5 (Epoch runs), OTIS Mock AIME 2024-2025, LiveBench mathematics average, GSM8K | 2 | 55 / 1807 | 55 / 1807 | 11 of 83 | 443 |
| agentic | agent | Terminal-Bench, TheAgentCompany, APEX-Agents, tau-bench text (airline, retail, telecom), tau-bench banking knowledge, DeepSWE, FrontierSWE, CursorBench, GSO, OSWorld 2.0 | 2 | 0 / 229 | 127 / 342 | 23 of 69 | 193 |
| tool_calling | tool use | BFCL V4 overall accuracy | 1 | not mapped | 13 / 27 | 8 of 11 | 93 |
| knowledge | question, explanation, research | GPQA diamond (Epoch runs), MMLU, SimpleQA Verified (Epoch runs), LiveBench reasoning average | 2 | 855 / 1790 | 855 / 1790 | 49 of 85 | 467 |
| instruction_following | writing, editing | IFEval strict accuracy (HELM Capabilities), LiveBench instruction following average | 1 | not mapped | 41 / 0 | 12 of 12 | 104 |
| translation | translation | WMT 2014 BLEU-4 (HELM Lite) | 1 | not mapped | 10 / 0 | 5 of 5 | 86 |
| classification | classification | BANKING77 exact match (HELM Finance) | 1 | not mapped | 1 / 0 | 2 of 2 | 20 |
| extraction | extraction | LiveBench data analysis average | 1 | not mapped | 21 / 0 | 7 of 7 | 44 |
| document | document processing | GDP.pdf, FinanceBench correct answers (HELM Finance) | 1 | not mapped | 121 / 0 | 18 of 18 | 28 |
| long_context | none | RULER average accuracy, RULER SQuAD (HELM Long Context), RULER HotPotQA (HELM Long Context), OpenAI MRCR (HELM Long Context), InfiniteBench En.MC (HELM Long Context) | 1 | not mapped | 15 / 0 | 6 of 6 | 75 |
| summarization | summarization | Vectara summary factual consistency | 1 | 903 / 0 | 903 / 0 | 43 of 43 | 77 |

"Before" is the previous table (511 rows, 114 models) read with the same code; agentic then held agent and tool use together. A pair is usable when both models have one unambiguous score on the same protocol for at least the minimum number of benchmarks; it is ambiguous when both have scores on a mapped benchmark but a reasoning setting or harness difference blocks the gap and no other benchmark rescues the pair. Pairs are counted over all models with at least one score (114 before, 117 now; 6,441 and 6,786 pairs). The number of catalog models that sit in at least one usable pair rose from 87 to 100.

Not mapped, so these tasks never get a public score: documentation, code review, architecture, code completion, automation, analysis and conversation. The long-context family has benchmarks and coverage but no task label, because the task model has no label for long inputs; it is reported only. Research-level math sets are excluded because most models score near zero on them, and judged creative-writing ratings and preference ratings are kept out of the table because they are not success rates (the Arena votes serve only as a cross-check, below). The code, tool-calling, instruction-following, translation, classification, extraction, document and summarization families accept one benchmark because the catalog shares no second one; the report says so on every such estimate.

Proxy caveats worth knowing: instruction following here is compliance with verifiable constraints, not writing quality; WMT 2014 BLEU-4 is an overlap score on old English-German news; BANKING77 is one 77-way intent task; the extraction family rests on LiveBench table tasks; the document family mixes a multimodal PDF benchmark with financial-filing questions. Coverage is thin by design: most of the 117 models have no score on most families, and the advisor never fills the gap.

## What an estimate means

For a candidate and an incumbent with a usable comparison, the mean public gap is applied to your measured acceptance rate for the incumbent with `transfer.anchored`, which needs at least 10 outcomes. This is the method of transfer_v1, whose original gate failed. The corrected, exploratory anchored errors recorded in `bench/advisor_bench/transfer-v1.json` are copied into the table and repeated in every estimate: 4.42 points mean (worst 14.26) on seven SWE-bench Verified repositories, 5.84 (worst 13.81) on SWE-bench Multilingual, 11.77 (worst 66.91) on nine academic families. They do not bound a new prediction. A benchmark success rate is not an acceptance rate.

## Limits

- Epoch and HELM compile some results from other groups, and prompts, shots and harnesses differ between rows. Only rows with an identical protocol field are compared. The protocol of a HELM row is its release, so two HELM rows of one benchmark are always comparable and say nothing about prompts that HELM held fixed.
- tau-bench scores depend on the user simulator, which is part of the protocol. 1.x legacy and voice submissions are not used.
- Rolling aliases and silently updated hosted models can change a score without a name change. The date guard catches large mismatches only. A catalog record that names an open-weight model by its Hugging Face id (for example `deepseek/deepseek-chat`, which the catalog dates like the original V3) can match HELM's V3 row because HELM's date agrees with the catalog's.
- A benchmark gap is applied as if it were constant across tasks and difficulty. The transfer study found misses up to 66.91 points on academic data.
- The advisor proposes a replacement only for routine task labels. Routine labels with a mapped benchmark are now classification, extraction, translation, writing, editing and summarization. Estimates for coding, math, agent and knowledge labels can appear only where a route to another model exists for them. The comparison itself works for every mapped label.
- The table is a snapshot. Names added to the catalog later get no score until the table is rebuilt. Berkeley function calling, tau-bench and HELM are snapshots of leaderboards that keep changing.

## Reproduce

Python 3.10+ and the standard library only. The first command needs the network and saves untracked files under `data/`. The others read local files. A table built from the same saved files is byte-identical, including the coverage block.

```bash
python bench/advisor_bench/refresh.py --raw data/advisor_bench --date 2026-12-15
python bench/advisor_bench/check.py --raw data/advisor_bench
python bench/advisor_bench/refresh.py --raw data/advisor_bench --offline --date 2026-12-15 --out data/rebuilt.json
```

`check.py` confirms the saved files' digests, re-reads each stored value from its source row, verifies the exact name rule and the date witness for every row, reproduces the table byte for byte and compares the failed-gate block with the result file. `tests/test_advisor_bench_sources.py` runs the same builder and checker on small fixtures of every source format, including rows that must not match. Use `onism analyze --benchmarks FILE` to analyze with a newer table.

## Votes as a cross-check

`votes.py` saves the latest Arena text leaderboard with style control (ratings adjusted for answer length and formatting)
for seven categories of prompts, matches names exactly (an effort word in a trailing parenthesis is the setting, one date
is kept, blanks and dots become hyphens, and the result must equal the part after the provider of exactly one catalog
id) and drops rows with fewer than 300 votes. When several rows name one catalog id, the row without a setting is kept,
or else the one with the most votes.

The advisor reads two ratings as the share of votes your current model is expected to win against an open candidate, on
the category that matches the task (writing: creative writing; editing: instruction following; code: coding; math:
math; questions, explanations and research: hard prompts; anything else: all prompts). It never applies them to agent
jobs, which Arena's text prompts do not represent. A candidate that passes on benchmarks is set aside only when your
current model wins more than half the votes plus the bar of that work even with both 95% intervals read in the
candidate's favour; if every candidate is set aside, the answer becomes "measure first" with the test on your own
requests. `bench/public_preference/run.py` checks the bars against the votes; its results are in
[PUBLIC-USERS](../../docs/reference/PUBLIC-USERS.md#do-the-bars-agree-with-peoples-votes).
