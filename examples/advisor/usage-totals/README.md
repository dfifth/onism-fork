# Invented usage totals

`usage-totals.csv` is an invented table in the usage totals format: one lifetime total per session, with `session`, `created_at`, `updated_at`, `configured_model`, `cost_usd`, `input_tokens`, `output_tokens`, `cache_read_tokens` and `cache_write_tokens`. No real account is behind it.

```sh
onism analyze examples/advisor/usage-totals --monthly 100 --non-interactive --out out-totals
```

The report states the window, the cost as recorded by the source, the average per 30 days, how concentrated the cost is in the largest session, and a neutral comparison with the flat plan you state. It cannot support any routing or model change, because a lifetime total per session has no per-request or per-day breakdown.
