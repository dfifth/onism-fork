"""Reproducible, offline first run. No app discovery, hardware scan, profile or saved reports."""
import json
import tempfile
from pathlib import Path

from . import advisor, advisor_hardware, advisor_report, advisor_sources


def _example():
    for i in range(170):
        if i < 150:
            prompt = f"Extract the invoice number and total from invoice {i + 1000} total {i + 10}.50 EUR"
            tokens = (1500, 40)
        else:
            prompt = f"Debug why the build fails across the services in repository {i}. The stack trace shows a race condition."
            tokens = (9000, 1800)
        yield dict(id=str(i), model="gpt-5.4", prompt=prompt, output="ok",
                   usage=dict(prompt_tokens=tokens[0], completion_tokens=tokens[1]),
                   timestamp=f"2026-03-0{1 + i % 3}T10:00:00Z")


def example_report(upkeep=3):
    with tempfile.TemporaryDirectory() as directory:
        history = Path(directory) / "sample.json"
        history.write_text(json.dumps(list(_example())), encoding="utf-8")
        calls, stats = advisor_sources.read([history])
    profile = dict(metered=True, days=3, local_monthly=upkeep, ram_gib=64, available_gib=48, vram_gib=24, disk_gib=500,
                   machine={"gpus": [{"model": "RTX 4090", "vram_gib": 24}]},
                   rates={"gpt-5.4": {"input": 2.50, "output": 15}},
                   minimum_success=.9, outcomes=[dict(task="extraction", model="qwen3:8b", route="local",
                                                      successes=196, total=200)])
    return advisor.build(calls, stats, profile, {"manual": True}, advisor_hardware.MODELS)


def run(args):
    report = example_report()
    if args.share:
        from . import advisor_exchange
        return advisor_exchange.share(report, demo=True)
    print("ONISM DEMO  /  Invented history, prices, hardware and quality results.")
    print("Three days of metered API use, projected to 30 days. No personal files read.\n")
    print("\n".join(advisor_report.plain_summary(report)))
    print("\nTry your own history")
    print("  onism analyze --list-sources     List detected apps and file counts")
    print("  onism analyze --ask              Analyze detected histories with billing questions")
    print("  onism analyze ./my-logs --ask    Read only a folder you choose")
    return 0
