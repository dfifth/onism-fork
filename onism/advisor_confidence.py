"""How sure an answer is: the distance between your own figures and the bar that decided it, as one label.

An answer flips when any check that holds it up flips, so its label is that of its weakest check:

- measured: a check on your own requests decided it (onism check-quality or onism check-helper).
- clear: public evidence decided it with room to spare.
- close call: a deciding figure sits near its bar, so a little more use, a new price or one public score could flip it.
- open: evidence is missing (no fair public score, no price); the answer is the safe default until a check settles it.

"Near" is CLOSE_POINTS on quality, CLOSE_SHARE on coverage and CLOSE_COST on price, round values like the bars themselves.
An owned model that, even at the fast end of its estimated speed, would take longer per request than the time between your
requests now makes the answer a close call too: it would pay, but you would wait.
Every figure is read from the decision; nothing is recomputed. The label is as much a best guess as the answer it describes.
"""

from decimal import Decimal, ROUND_HALF_UP

from .advisor_bars import MIN_HANDOFF, MIN_OWN, OWN_ALL, SPLIT_MIN  # the bars an answer is measured against

CLOSE_POINTS = 0.05   # quality: within 5 points of the bar
CLOSE_SHARE = 0.05    # coverage: within 5 points of the share that decides own or split
CLOSE_COST = 0.25     # cost: the alternative within a quarter of what the work costs you now
LEVELS = ("measured", "clear", "close call", "open")


def _usd(x):
    # Half-cents round up, as in the rest of the report, so the same amount reads the same everywhere.
    if abs(x) >= 10:
        return f"${Decimal(str(round(x, 9))).quantize(Decimal('1'), rounding=ROUND_HALF_UP):,}"
    return f"${Decimal(str(round(x, 9))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


def _short(model):
    return str(model).split("/")[-1]


def _quality(plain, owning):
    """Whether an open model is good enough for this work, and how far it is from the bar."""
    if plain.get("measured"):
        return "measured", f"a quality check on your own {plain.get('task') or 'work'} requests decided it"
    if plain.get("no_reference"):
        return "open", "no fair public score compares an open model with what you use now"
    gap, bar, model = plain.get("gap"), plain.get("bar"), plain.get("model")
    if gap is None or bar is None or not model:
        return None
    inside = gap + bar   # above zero: within the bar
    # Points are public test scores out of 100. Said in full, so a reader who has not seen the report follows it.
    task, loop, points = plain.get("task"), plain.get("loop_p90") or 0, round(abs(gap) * 100)
    tests = f"public tests of {task} work" if task else "public tests"
    than = ("the same score as" if not points else f"{points} points " + ("higher than" if gap > 0 else "lower than"))
    need = (f"your jobs run {loop}+ steps in a row, where one wrong step can spoil the job, so it would have to be within "
            f"{bar * 100:.0f} points" if loop >= 10 else f"this work needs it within {bar * 100:.0f} points")
    where = (f"on {tests}, scored out of 100, the best model you could run yourself, {_short(model)}, gets {than} what "
             f"you use now; {need}")
    if owning != (inside >= 0):
        return None   # this check does not hold the answer up: the quality bar is passed but something else decides
    return ("close call" if abs(inside) < CLOSE_POINTS else "clear"), where


def _cost(w, owning):
    """Whether running it yourself pays, and how close the two costs are."""
    bill, machine = w.get("billing") or {}, w.get("machine") or {}
    kept = (w.get("plain") or {}).get("kept_hosted")
    if not bill and kept:   # a model that passed was kept hosted before any bill was drawn up: the same figures, earlier
        bill = dict(basis="fixed plan" if kept["fixed"] else "metered", avoidable=kept["cost"], local_monthly=kept["owning"])
    if not bill:
        return None
    if bill.get("basis") == "fixed plan":
        return "clear", "your fixed fee stays the same wherever the work runs"
    now = bill.get("covered_api") if bill.get("basis") == "list estimate" else bill.get("avoidable")
    if now is None:
        return "open", "some prices are missing, so the two costs cannot be compared"
    best = machine.get("cheapest") or {}
    other = bill.get("local_monthly") if bill.get("local_monthly") is not None else best.get("monthly")
    if other is None:
        if owning or now <= 0:
            return None
        if now >= MIN_OWN:
            return "open", "no public price was found for a machine that holds the model"
        near = now >= MIN_OWN * (1 - CLOSE_COST)
        return ("close call" if near else "clear"), (f"this work costs you about {_usd(now)} per 30 days, and a machine "
                                                    f"needs about {_usd(MIN_OWN)} a month of work to pay")
    if now <= 0:
        return "clear", "moving this work saves nothing on what you pay"
    ratio = other / now
    text = f"running it yourself costs about {_usd(other)} a month against {_usd(now)} for this work now"
    return ("close call" if abs(ratio - 1) < CLOSE_COST else "clear"), text


def _coverage(share, verdict):
    """How far the share an owned model covers is above the share below which the answer falls back: an own becomes a
    split under OWN_ALL, a split keeps everything hosted under SPLIT_MIN. Rising toward owning more is no reversal."""
    floor, then = (OWN_ALL, "you keep part of it hosted") if verdict.startswith("own") else (SPLIT_MIN, "you keep all of it hosted")
    text = f"an owned model covers {share:.0%} of these requests; under {floor:.0%}, {then}"
    return ("close call" if share - floor < CLOSE_SHARE else "clear"), text


def _handoff(off, verdict):
    """Whether handing long tool outputs to a helper saves enough, judged on the helper that saves the most."""
    measured = off.get("measured") or {}
    if verdict.startswith("hybrid") and measured.get("facts_kept") is not None:
        return "measured", f"the helper, {_short(measured.get('helper'))}, was measured on your own tool outputs"
    if off.get("too_small") is not None:
        best = max(off["too_small"], 0)
        text = f"at best the hand-offs save {best:.0%} of this work's cost, under the {MIN_HANDOFF:.0%} a change needs"
        return ("clear" if best < MIN_HANDOFF / 2 else "close call"), text
    if not verdict.startswith("hybrid"):
        return None
    shares = [h["net_share"] for h in off.get("helpers") or [] if h.get("net_share")] or [off.get("saved_share") or [0, 0]]
    low, high = max(shares, key=lambda s: s[1])
    if low >= MIN_HANDOFF:
        return "clear", f"even the cautious estimate saves {low:.0%} of this work's cost"
    return "close call", (f"the hand-offs save {max(low, 0):.0%} to {high:.0%} of this work's cost, so how short the helper's "
                          "summaries are decides whether it pays (onism check-helper measures that)")


def _speed(est):
    """Whether the owned model keeps up with the pace in your logs (advisor_speed.against_pace, repeated to avoid an import).
    It only ever lowers how sure an answer is: speed does not change what an answer costs."""
    if not est or est.get("pace") is None:
        return None
    slow, fast = est["seconds"]
    if fast is not None and fast > est["pace"]:
        return "close call", (f"on {est['device']} a typical request would take about {fast:,.0f} seconds or more, longer than the "
                              f"{est['pace']:,.0f} seconds between your requests now")
    return None


def assess(w):
    """dict(level, because) for one workflow of the decision, or None when nothing in it can be weighed."""
    if w.get("parts"):
        found = [x for x in (assess(p) for p in w["parts"]) if x]
        return max(found, key=lambda x: LEVELS.index(x["level"])) if found else None
    verdict = w.get("verdict") or ""
    if verdict == "measure first":
        missing = next((d.get("short_missing") for d in w.get("deciding") or () if d.get("short_missing")), None)
        return dict(level="open", because="public tests cannot settle it yet" + (f": it needs {missing}" if missing else "")
                    + "; until a check does, keep what you use now")
    owning = verdict.startswith(("own", "split"))
    plain = w.get("plain") or {}
    checks = [_quality(plain, owning), _handoff(w.get("offload") or {}, verdict)]
    if owning or plain.get("passes"):
        checks.append(_cost(w, owning))
    if owning and w.get("covered_share") is not None:
        checks.append(_coverage(w["covered_share"], verdict))
    if owning:
        checks.append(_speed(w.get("speed")))
    # In a mix the boss keeps the job, so a missing score or price for owning all of it leaves the mix as it is.
    checks = [c for c in checks if c and not (verdict.startswith("hybrid") and c[0] == "open")]
    if not checks:
        return None
    level, because = max(checks, key=lambda c: LEVELS.index(c[0]))
    if level == "close call":   # every near miss, since any one of them could flip the answer
        because = "; and ".join(text for lvl, text in checks if lvl == level)
    measured = next((text for lvl, text in checks if lvl == "measured"), None)
    if measured and level == "clear":
        because = f"{measured}, and {because}"
    return dict(level=level, because=because)


def line(confidence):
    """The one line the plain summary shows, or None."""
    if not confidence:
        return None
    text = confidence["because"]
    return f"How sure: {confidence['level']}. {text[0].upper()}{text[1:]}."
