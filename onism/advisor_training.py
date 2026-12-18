"""Would training an open model on your own examples help this work: one verdict per direction, with why.

Directions: a small model for a repeated routine template, a narrow tool-use specialist for agent jobs, a writer tuned on
your corrections, and a trained boss. Each counts the examples your logs hold against the bars in advisor_bars and names
the base model that would be trained. A verdict here is a plan to measure, never a measured result. Called by
advisor_decide._judge.
"""
from collections import Counter

from .advisor_agent import _tool
from .advisor_bars import (CORRECTIONS_MIN, JUDGED, MIN_HOLDOUT, MIN_OWN, MIN_TRAIN, STRICT, TOOL_MIN, TRAIN_MIN,
                           TRAIN_REACH, WORKSTATION)
from .advisor_offload import _short_id


def _training(name, idx, calls, rows, bench, hw, plain, hybrid, money, verdict, upkeep=None, task_value=None):
    """Would training an open model help this work, in which direction, and from which base. One entry per direction
    the logs can speak to, each with a verdict (worth trying, not yet, not needed, not worth it) and the reasons. HEURISTIC:
    public scores say where a base starts, never where training ends; only a test on your own held-out work decides."""
    out = []
    agent = JUDGED[name]["agent"]
    if agent and hybrid and hybrid.get("train_examples"):
        ex = hybrid["train_examples"]
        pick = hybrid.get("owned_choice") or {}
        tr = pick.get("trainable")
        value = (hybrid.get("saved_per_30_days") or [None, None])[1]
        item = dict(direction="helper", title=f"A helper that summarizes your long {ex['tool']} outputs", examples=ex["count"],
                    value_per_30_days=value, why=[])
        if ex["count"] < MIN_TRAIN:
            item.update(verdict="not yet", base=None)
            item["why"].append(f"Your logs hold {ex['count']:,} long {ex['tool']} outputs; Onism wants {MIN_TRAIN} before planning it "
                               f"({MIN_HOLDOUT} of them kept aside to test).")
        elif not tr:
            item.update(verdict="not needed", base=pick.get("model"))
            item["why"].append((f"{_short_id(pick['model'])} already qualifies as a helper on public tests and no smaller model comes "
                                "close, so train only if a test on your own sessions falls short.") if pick.get("model") else
                               "No smaller open model with public scores comes close to the helper bar.")
        elif tr["short_by"] > TRAIN_REACH:
            item.update(verdict="not worth it", base=tr["model"])
            item["why"].append(f"The smallest base with faithful summaries, {_short_id(tr['model'])}, is {tr['short_by'] * 100:.0f} points "
                               f"under the tool-use bar, more than the {TRAIN_REACH * 100:.0f} points training on your own examples can be "
                               "expected to make up.")
        else:
            item.update(verdict="worth trying", base=tr["model"], memory_gib=tr["memory_gib"], tier=tr["tier"])
            item["why"] += [
                f"{_short_id(tr['model'])} fits {tr['tier']} and writes faithful summaries ({tr['summary']:.2f}), but is "
                f"{tr['short_by'] * 100:.0f} points short on tool use, which training on your own tool steps teaches (the helper "
                f"that passes as is, {_short_id(pick['model'])}, needs {pick['tier']}).",
                f"Your logs hold {ex['count']:,} long {ex['tool']} outputs to learn from ({MIN_TRAIN} needed, {MIN_HOLDOUT} kept "
                "aside to test)."]
        if value is not None and item["verdict"] in ("worth trying", "not worth it"):
            item["why"].append(f"What it can earn: the same hand-off saving, about ${value:,.2f} per 30 days of what this work costs "
                               "you. On a flat plan that is plan usage, not money: it pays when you hit the plan's limits or already "
                               "have the machine.")
        out.append(item)
    if agent and not verdict.startswith("own"):
        tools = Counter(t for t in (_tool(calls[i].output) for i in idx) if t)
        total = sum(tools.values())
        top = tools.most_common(3)
        desk = plain.get("workstation")
        bar = plain.get("bar") or STRICT
        item = dict(direction="planner", title="An open model trained to be the boss of your agent jobs", examples=total,
                    base=desk["model"] if desk else None, why=[])
        if not desk:
            item["verdict"] = "not worth it"
            ws = plain.get("workstation_short")
            item["why"].append(f"The best open model that fits one workstation" + (
                f", {_short_id(ws['model'])}, holds {ws['window']:,} tokens, under the {plain.get('needed', 0):,} half of your steps "
                f"need, and is {-ws['gap'] * 100:.0f} points below yours." if ws else
                f" (up to {WORKSTATION} GB) cannot hold the {plain.get('needed', 0):,} tokens half of your steps need."))
        else:
            short = -desk["gap"] - bar
            item["verdict"] = "worth trying" if short <= TRAIN_REACH and total >= TOOL_MIN else "not worth it"
            item["why"].append(f"The best one that fits one workstation, {_short_id(desk['model'])} ({desk['tier']}, a "
                               f"{desk['window']:,}-token window that holds {desk['holds']:.0%} of your steps), is "
                               f"{-desk['gap'] * 100:.0f} points below yours on whole-job agent tests, {short * 100:.0f} more than the "
                               f"{bar * 100:.0f} points your long jobs allow.")
            if item["verdict"] != "worth trying" and total:
                item["why"].append(f"Your {total:,} tool steps ({sum(n for _, n in top) / total:.0%} to {', '.join(t for t, _ in top)}) "
                                   "would teach it your tools, but a gap that size is in planning long jobs, which a fine-tune on "
                                   "one person's steps is not expected to close.")
        contenders = [c for c in plain.get("contenders") or () if not desk or c["model"] != desk["model"]]
        if contenders and item["verdict"] != "worth trying":
            c = contenders[0]
            item["why"].append(f"Closer ones, like {_short_id(c['model'])} ({-c['gap'] * 100:.0f} points lower), need {c['tier']}.")
        out.append(item)
    if not agent:
        repeated = Counter(rows[i]["task"] for i in idx if rows[i]["repeated"] and rows[i]["routine"])
        task, count = repeated.most_common(1)[0] if repeated else (None, 0)
        if task:
            item = dict(direction=task, title=f"A small model for your repeated '{task}' requests", examples=count, why=[],
                        base=None)
            repeated_ids = [i for i in idx if rows[i]["task"] == task and rows[i]["repeated"] and rows[i]["routine"]]
            task_cost = task_value(repeated_ids) if task_value else money
            item["value_per_30_days"] = task_cost
            if count >= TRAIN_MIN and task_cost == 0:
                item["verdict"] = "not worth it"
                item["why"].append("Moving these repeated requests would save no charges on your current plan.")
            elif count >= TRAIN_MIN and task_cost is not None and upkeep is not None and task_cost <= upkeep:
                item["verdict"] = "not worth it"
                item["why"].append(f"{count:,} requests repeat the same routine template, but this work costs you about ${task_cost:,.2f} "
                                   f"per 30 days, no more than the ${upkeep:,.2f} a month a model of your own costs to run.")
            elif count >= TRAIN_MIN:
                base = bench.small_here(hw, 8192)
                item.update(verdict="worth trying", base=base)
                item["why"].append(f"{count:,} requests repeat the same routine template, so a small model can learn the pattern"
                                   + (f", starting from {_short_id(base)}, which fits the computer Onism ran on." if base else "."))
                if task_cost is not None:
                    item["why"].append(f"What it can earn: up to ${task_cost:,.2f} per 30 days, what this work costs you now"
                                       + (f", less ${upkeep:,.2f} a month to run it." if upkeep is not None else "."))
            else:
                item["verdict"] = "not yet"
                item["why"].append(f"{count:,} repeats of a routine template; Onism wants {TRAIN_MIN} before planning it.")
            out.append(item)
        if name == "conversation and writing":
            corrected = sum(bool(rows[i].get("correction")) for i in idx)
            item = dict(direction="writing style", title="A writer tuned on your corrections", examples=corrected, why=[],
                        base=None, value_per_30_days=money)
            if corrected < CORRECTIONS_MIN:
                item["verdict"] = "not yet"
                item["why"].append(f"{corrected:,} of your {len(idx):,} writing prompts correct an earlier answer; Onism wants "
                                   f"{CORRECTIONS_MIN} before tuning on them.")
            elif money is not None and money < MIN_OWN:
                item["verdict"] = "not worth it"
                item["why"].append(f"{corrected:,} corrected answers, but this work costs about ${money:,.2f} per 30 days of what you "
                                   f"pay, under the ${MIN_OWN:.0f} a month a model of your own needs to earn back.")
            else:
                item["verdict"] = "worth trying"
                item["why"].append(f"{corrected:,} answers you corrected show what you want instead.")
            out.append(item)
    return out
