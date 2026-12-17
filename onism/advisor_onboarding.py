"""Zero-configuration guidance: what is missing, the fewest questions that fix it, and conditional findings.

An unknown bill blocks savings claims. It never blocks the usage, repetition, hardware and conditional findings.
"""
APP_ADAPTERS = {"chatgpt", "codex", "conversation-export", "history", "gemini", "opencode", "session-events", "session-events-web",
                "cursor", "copilot", "continue", "cline", "aider"}
API_ADAPTERS = {"native", "langfuse", "litellm", "responses", "ollama", "messages", "opentelemetry"}


def questions(stats, hw, p):
    """At most five optional questions, only for things the analysis could not determine."""
    adapters = set(stats.get("adapters", {}))
    asked = []
    if "monthly" not in p and "annual" not in p and "subscriptions" not in p and (adapters & APP_ADAPTERS or not adapters):
        asked.append(dict(id="subscriptions", text="Monthly subscription total in USD? Enter a number, 0 for free, or skip if billed per token.",
                          why="Your history includes application sessions. Their cost is a flat fee, not per token.",
                          flag="--monthly AMOUNT (repeat per subscription)"))
    if "api_bill" not in p and "metered" not in p and adapters & API_ADAPTERS:
        asked.append(dict(id="api", text="Are all these requests billed per token in addition to any fixed fees? [y/n/free]",
                          why="Logged API calls can be priced at list prices, but only you know whether a subscription covers them.",
                          flag="--metered"))
    if not (hw.get("ram_gib") or hw.get("manual")):
        asked.append(dict(id="hardware", text="How much memory does your computer have (RAM, and GPU memory if any)?",
                          why="Hardware detection found nothing, so local models cannot be screened.",
                          flag="ram_gib and vram_gib in a profile"))
    if "local_monthly" not in p:
        asked.append(dict(id="power", text="Estimated extra power and upkeep in USD per month? Enter a number or skip if unknown.",
                          why="Without it local costs are not counted, which favors local options unfairly.", flag="--local-monthly AMOUNT"))
    return asked[:5]


