# Use Onism alongside your tools

## A portable agent skill

Copy the [onism skill folder](../../skills/onism/) into a supported project's
`.agents/skills/onism/` (Codex) or `.opencode/skills/onism/` (OpenCode).
Keep SKILL.md directly inside the onism directory. For other Agent Skills clients
choose their project skills directory. The instructions are portable, and the
optional agents/openai.yaml metadata is specific to Codex. From a source checkout
on macOS or Linux, install into a fresh project directory with the following
commands. The second command skips an existing installation.

```sh
mkdir -p .agents/skills
test -e .agents/skills/onism || cp -R skills/onism .agents/skills/onism
```

Install Onism in the same environment as the agent, reload its skills, then
request the onism skill with the offline demo. In Codex try
`$onism Show me the example before looking at any files.`
The skill makes no background requests. Agents can see terminal output, so use
your own terminal for private analyses. Never paste histories into a model.

## ccusage daily totals

Save an ungrouped daily JSON export. Use dates in ISO format. Here Cline is an
example. Use your installed version's CLI syntax for the app you use.

```sh
ccusage cline daily --json > daily.json
onism analyze ./my-logs --ccusage daily.json
```

Keep companion files outside the history folder. Onism reads daily[].date and
daily[].totalCost. Unknown amounts stay unknown. Results identify how many rows
have a reported cost. A zero from the source may mean an unpriced model. A
subscription can cover usage that has a positive token price. Compare like
periods manually. Onism never adds the daily totals to the analyzed bill or
infers tasks from aggregate counts.

## llmfit hardware estimates

```sh
llmfit recommend --limit 20 > fit.json
onism analyze ./my-logs --llmfit fit.json
```

The cross-check reads models[].name and fit_level, displaying matches to candidate
IDs ignoring case. No fuzzy matches across model families or quantizations.
A shortlist can omit a viable model. Local runtime tags often differ from
catalog IDs. Both integrations read saved JSON up to 16 MiB. They never invoke
other programs. Review the external tools' data policies before running them.

## Share a short result

```sh
onism demo --share
onism analyze ./my-logs --share
```

The short output exposes a request-count range, broad recommendations and how
sure they are (the level names only: clear, close call, measured, open). It
omits raw text, paths, dates, fees, hardware, provider and model names. Review
stdout before sharing. Never publish stderr or an entire terminal transcript.
The last line is a link to the project's result form with the lines above filled
in, and nothing else; you answer the rest of the form. Nothing posts automatically. To link the project from a README after publication,
use the static badge below.

```md
[![Analyzed locally with Onism](https://img.shields.io/badge/analyzed_locally-Onism-a83323)](https://github.com/nmayp/onism)
```

The badge conveys use only. It embeds no measurements.
