# A private trial with your own AI history

## Check the advice in five minutes

1. With Python 3.10 or later, open a terminal in the extracted ZIP and run `python3 -m onism demo`. The example uses simulated quality results. Use `python3 -m onism` wherever the steps below say `onism`, or use `py -m onism` on Windows. The shorter command works if you install the wheel.
2. Run `onism analyze --list-sources`. Choose a folder you are allowed to analyze, or export your chat history. Onism accepts several paths and ZIP files. Keep work and personal accounts separate when they have different billing.
3. Run `onism analyze ./my-logs --ask`, replacing the path with yours. Enter 0 for a free plan. If all requests are metered, use `onism analyze ./my-logs --metered`. Include `--local-monthly 3` only if $3 is your estimate of extra monthly power and upkeep.
4. Read the recommendation in the terminal. Add `--details` to see the figures and `--next` to see what remains uncertain. Neither saves a report. Check the dates, request counts, task names, price coverage and suggested hardware. If you have under 28 days of use, start with a longer export when possible. Use `--days` only for a known window.
5. Write down what you would change, why, and what would make you revert. Keeping your setup can be the right result. Onism changes nothing automatically.

## Why the number of requests can mislead

In the invented example, a person makes 150 extraction requests and 20 debugging requests in three days. At $2.50 per million input tokens and $15 per million output tokens, the monthly projection looks like this.

| Requests | Input and output tokens per request | Projected monthly API cost |
|---|---:|---:|
| 150 extractions | 1,500 in and 40 out | $6.525 |
| 20 debugging tasks | 9,000 in and 1,800 out | $9.900 |
| All 170 | | $16.425 |

If extraction passes a quality test and local upkeep is $3 per month, the combined setup costs $12.90. At $10 in upkeep, it costs $19.90. The same change on a retained $20 monthly plan would cost $23 or $30. Using fewer tokens on that plan might help with limits, though the fee stays the same.

## Try one reversible change

Choose low-risk work. Keep the current setup available. Before the trial, define success using something you can observe, such as a correct invoice total or a passing test suite. For an agent, check completion of the whole job and retries. A helper can omit context even when a summary looks accurate.

Compare the same set of examples first, in a shuffled order if possible. Record failures, time and retries. If quality worsens or costs exceed your limit, revert. For a longer trial, compare two similar 30-day periods. Include subscriptions, API charges, helper fees, rentals and electricity. Record upfront purchases separately. A short trial can demonstrate feasibility, but a monthly savings claim needs actual comparable bills.

## Share feedback safely

The quickest way is `onism analyze ./my-logs --share`: its last line opens the project's result form with only the short result filled in. Share only what you choose. A useful reply could be “Mixed history, 30 days, hybrid suggested, kept the plan because the helper missed a failing test.” Add optional rounded totals and a quality result if comfortable. Keep raw logs, account identifiers, reports, paths, prompts, invoices and keys private. A private reply gives no permission to publish a quote or case study.
