# Task label rubric

For labeling real first-turn requests against Onism's task labels. Read the whole request, decide what the person wants
done, and give one primary label. Label blind: never look at what Onism proposed.

## For each request record

- `label`: the one label that best names the task the person wants done.
- `also`: other labels that would also be a fair name for the task (may be empty). Use it for real ties, not for
  every topic the request touches.
- `unclear`: true when the request is not in English, is empty or garbled, or the task cannot be told from the text.
  Give `label` anyway if you can; unclear rows are dropped from precision.

Judge the task, not the topic: "write a poem about Python" is `writing`, "explain what a Python decorator is" is
`explanation`. Judge the request, not material pasted into it: an essay pasted with "fix the grammar" is `editing`.
A role-play or story set-up that asks the model to continue is `writing`. A template that asks the model to produce
prompts for an image generator is `writing`.

## Labels

| Label | The person wants |
|---|---|
| `coding` | new code written or changed: a function, script, program, query, config, regex, component |
| `debugging` | an error, crash or wrong behaviour of code found and fixed |
| `code review` | existing code critiqued or checked for problems |
| `refactoring` | existing code restructured without changing what it does |
| `architecture` | how a software system should be structured or designed |
| `code completion` | a given piece of code finished (a stub, a partial function) |
| `documentation` | docs, docstrings, a README or code comments written |
| `automation` | a repeated task automated (scheduled jobs, batch processing, workflows) |
| `agent` | a multi-step job done on their behalf with tools or across files, carried through to the end |
| `tool use` | a tool, the web, a file or an API used for them |
| `math` | a calculation, a math problem solved, a proof, a formula |
| `analysis` | data analysed: numbers, tables, spreadsheets, statistics, charts of data |
| `research` | sources found or compared, a survey of approaches, a literature review |
| `classification` | items sorted into given categories, sentiment or labels assigned |
| `extraction` | specific information pulled out of given text into a list or structure |
| `translation` | text translated between languages |
| `summarization` | given text, or a known work, summarised |
| `editing` | their own text rewritten, shortened, proofread or changed in tone |
| `writing` | new prose or creative text: stories, poems, emails, essays, posts, scripts, role-play, prompts for other models |
| `explanation` | a concept, mechanism or reason explained ("how does", "why", "what is the difference") |
| `question` | a factual or general question answered, or advice given, with no other task |
| `conversation` | greetings, small talk, questions about the assistant itself |
| `document processing` | work on PDFs, scans, forms, invoices or contracts as documents |

When nothing fits, use `question` for a request that asks something and `writing` for one that asks for text to be
produced. Do not use `unknown`; mark the row `unclear` instead.
