"""An offline demonstration: synthetic logs, a mock model, example prices.

Nothing here is measured. The mock model passes a fixed share of calls that this file chooses, so the verdicts
follow from those shares by construction. The demo shows the stages running end to end, not savings and not how any
real model behaves.
"""

import json
import random




BANNER = (
    "synthetic logs, a mock model and example prices: this shows the mechanism, not savings and not any real model."
)

DAY = 86400.0
START = 1_767_225_600.0  # 2026-01-01T00:00:00Z

LABELS = ("billing", "bug", "feature", "other")
VENDORS = ("northwind", "contoso", "globex", "initech", "umbrella")


def synthetic_calls(seed=7):
    rng = random.Random(seed)
    calls = []

    def stamp():
        return START + rng.uniform(0, 14 * DAY)

    def add(workflow, system, prompt, output, tokens_in, tokens_out, accepted):
        calls.append(
            {
                "id": f"{workflow}-{len(calls)}",
                "model": "reference-model",
                "workflow": workflow,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "output": output,
                "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
                "timestamp": stamp(),
                "accepted": accepted,
            }
        )

    for i in range(300):
        label = rng.choice(LABELS)
        add("ticket-triage", "Classify the support ticket as billing, bug, feature or other.",
            f"Ticket {i}: customer writes about {label} number {rng.randint(1, 999)}.", label,
            rng.randint(90, 160), 2, True if rng.random() < 0.8 else None)
    for i in range(240):
        vendor, total = rng.choice(VENDORS), rng.randint(100, 9000) / 10
        add("invoice-extraction", "Extract vendor and total from the invoice as JSON.",
            f"Invoice {i} from {vendor}, amount due {total:.2f} EUR, net 30.",
            json.dumps({"vendor": vendor, "total": total}), rng.randint(300, 520), rng.randint(30, 50),
            True if rng.random() < 0.6 else None)
    for i in range(120):
        words = " ".join(rng.choice(("thanks", "sorry", "happy", "check", "invoice", "update", "soon", "help")) for _ in range(rng.randint(60, 180)))
        add("reply-drafting", "Draft a polite reply to the customer.", f"Draft reply {i}: customer asks about an update.",
            words, rng.randint(200, 400), rng.randint(120, 300), None)
    rng.shuffle(calls)
    return [json.dumps(c) for c in calls]


def demo_settings():
    return {
        "profile": {"min_window_days": 1, "window_days": 14, "json_min_share": 0.95, "label_max_distinct": 20, "label_max_chars": 40},
        "quality": {"tau": 0.8, "alpha": 0.025, "min_replay_n": 40},
        "decision": {"min_calls": 50, "min_saving_share": 0.3, "candidate_output_tokens": "logged"},
        "residency": {"workflows": []},
        "replay": {"sample_per_workflow": 60, "seed": 11, "grader": "exact", "reference": "logged_output", "temperature": 0, "max_tokens": 256},
        "reference": {"name": "reference-model", "in_per_mtok": 3.0, "out_per_mtok": 15.0},
        "candidates": [
            {"name": "small-open", "open_weight": True, "in_per_mtok": 0.2, "out_per_mtok": 0.6},
            {"name": "cheap-hosted", "open_weight": False, "in_per_mtok": 0.5, "out_per_mtok": 1.5},
        ],
        "finetune": {
            "min_accepted_examples": 100, "min_monthly_calls": 100000, "coverage_gap_max": 0.2, "horizon_months": 12,
            "train_gpu_hours": 6, "train_gpu_hourly_usd": 2.0, "engineering_hours": 24, "engineering_hourly_usd": 60.0,
            "serve_gpu_hourly_usd": 2.0, "serve_gpu_tokens_per_second": 1500, "serve_utilization": 0.5,
            "serving_mode": "always_on", "serve_gpus_min": 1, "hours_per_month": 730, "ops_hours_per_month": 8, "ops_hourly_usd": 60.0,
        },
    }


# pass shares chosen for the demo; the mock model applies them deterministically
DEMO_ACCURACY = {
    "small-open": {"ticket-triage": 0.98, "invoice-extraction": 0.85, "reply-drafting": 0.30},
    "cheap-hosted": {"ticket-triage": 0.99, "invoice-extraction": 0.95, "reply-drafting": 0.45},
}


