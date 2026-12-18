# Task labels checked against AI labels on real prompts

A check of Onism's task labels on 707 real first turns from WildChat-1M (ODC-By 1.0), **labelled by AI models, not
people**. It found cue mistakes and measured the fixes on a half that was never looked at while fixing. It does not
replace the hand-labelled samples in [TASKS](../../docs/guides/TASKS.md): the routing table
`onism/data/label-precision.json` still comes from those, and nothing here changes which labels may make work routine.

## How it was made

- **Pool**: 2,754 English first turns not flagged toxic or redacted, from 110 pages of 50 rows at seeded random offsets
  (`fetch.py`). Exact duplicates were dropped. Each prompt id is put in the tuning or held-out half by its hash.
- **Sample**: up to 30 rows per half for each label Onism gave before the fixes, 707 rows in all. Every number is
  weighted back to the pool by its stratum (pool size over rows drawn), so it describes the pool and not the sample.
- **Labels**: the [rubric](RUBRIC.md) gives one primary label, optional labels that are also fair, and an unclear flag.
  The labellers saw the rubric and the prompt only, never Onism's labels. Model A labelled 609 rows, a smaller model 98.
  A second instance of model A relabelled 176 rows. On the 159 rows both found clear, they gave the same label on 155
  (97.5 %, kappa 0.97). Both are the same model, so this agreement says little about how a person would label.
- **Right** means Onism's label is the primary label or one listed as also fair. 54 unclear rows are left out.
- `ai-labels-2026-12-17.json` holds ids, offsets, strata and labels, never prompt text. `fetch.py` rebuilds the text,
  and `score.py` scores the current code.

## What it found

A fifth of the pool is one template that asks for Midjourney image prompts "for the AI to visualize". The word
"visualize" alone made all of those "analysis", so in this pool a quarter of everything was labelled analysis, and 1 of
59 was right. Other cue words also fired outside their sense:

| Cue | Fired on | Now needs |
|---|---|---|
| visualize | prompt-generator templates | a data word after it: "visualize the sales data" |
| html, pandas | "no html or formatting"; giant pandas | no "no", "or", "without" or "include" before html; a pandas word |
| fails, crash | "her coordination fails", "waves crash" | a technical subject or moment: "build fails", "crashes on startup" |
| every day, schedule | stories | a job: "back up … every night", "schedule a job" |
| research, sources, citations | "for research", "you must use citations" | a request: "find sources", "do research", "research papers" |
| which of the following | single-answer quiz questions | a sorting verb: "which of these are" |
| create a pr, review … pr | "create a process", "review the profiles" | the whole word |
| the form, the file | "the formula", "the files in the folder" | the whole word |

## Results

Share of the pool, before and after the fixes:

| Half | Right | Wrong | Unknown (no label) |
|---|---|---|---|
| Tuning (fixes found here) | 28.3 % → 28.6 % | 34.2 % → 11.1 % | 37.5 % → 60.3 % |
| Held-out (never looked at) | 30.4 % → 30.9 % | 37.5 % → 10.1 % | 32.1 % → 59.0 % |

On the held-out half, recall did not fall for any label. Precision before and after (right / rows drawn): analysis 0/30
→ 0/1, research 1/12 → 1/4, automation 0/7 → 0/1, classification 0/6 → 0/1, coding 20/27 → 21/28, writing 30/30 →
33/33. Most of the wrong labels became "unknown": Onism now says it cannot tell rather than guessing. Still weak on the
held-out half: math 5/23, explanation 17/30 and translation 12/19. Their errors were mixed on the tuning half, and no
single cue explained them.

## More coverage, without changing routing

After those fixes, 84 % of the tuning half's unlabelled prompts were writing. They came in a few shapes: image-prompt
templates, requests for listing titles and descriptions ("generate an Etsy title"), "make an article", fan fiction, and
story set-ups written as a script (`Natsuki: "…" Yuri: "…"`). These are now *indirect* writing cues. Like the other
indirect cues, they name the task (and so the benchmark it is compared on), mark it "review label", and never make a
request routine: on the whole pool, as many requests are routine as before (263).

| Held-out half | Right | Wrong | Unknown | Writing recall | Writing precision |
|---|---|---|---|---|---|
| After the fixes above | 30.9 % | 10.1 % | 59.0 % | 18 % | 33/33 |
| With the indirect writing cues | 62.5 % | 10.1 % | 27.4 % | 66 % | 70/71 |

The template weighs heavily here, so expect a smaller gain on logs that do not use it.

## Limits

- The labels come from AI models. A wrong label they share counts as right here, and two runs of one model agreeing is
  no evidence that a person would.
- WildChat is one public chatbot from 2023 and 2024, and the template above weighs heavily in it. Your own logs will mix
  tasks differently.
- The sample was drawn by Onism's labels before the fixes, so a label that is now given to rows from other strata rests
  on few rows. The raw counts above say how few.

## Labelling it yourself

Read [RUBRIC.md](RUBRIC.md), then:

```sh
python -m bench.labels.fetch texts.json
python -m bench.labels.label texts.json mine.jsonl --half held --limit 150
python -m bench.labels.score texts.json held --mine mine.jsonl
```

`label` shows one prompt at a time, blind to Onism and to the AI labels, and saves every answer at once, so you can
stop and resume. `score --mine` prints how often you and the AI labeller agree, and Onism's precision on your labels.
Keep `texts.json` and `mine.jsonl` out of the repository: only ids and labels belong here.
