"""Private, rule-based task signals. Only the request side enters routing decisions."""

import functools
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

from . import advisor_lang
from .errors import ConfigError
from .sessions import TOOL_CALL, TOOL_RESULT


# Order breaks ties at the same position. Earlier instructions outrank quoted material.
_RULES = {
    "agent": r"autonomous|multi[- ]step|run (?:the )?tests|across (?:the )?(?:repo|files)",
    "debugging": r"debug(?:ging)?|traceback|exception|stack trace|(?:tests?|builds?|it|code|script|program|query|request|install(?:ation)?|command|function|deploy(?:ment)?|import|compil(?:e|ation)|app|server|pipeline|job|login|connection)\s+(?:fails?|failing|failed|crash(?:es|ed)?)|fails? to (?:compile|run|start|build|load|install|connect|import|parse|open|launch)|failing (?:tests?|builds?|jobs?|checks?)|crash(?:es|ed|ing)? (?:on|at|during|after) (?:startup|start|launch|boot|load|loading|open|opening|exit)|keeps? crashing|fix (?:the |this |a )?(?:bug|error)",
    "code review": r"code review|review (?:the |this |my )?(?:diff|code|pr|pull request)",
    "refactoring": r"refactor(?:ing)?|restructure",
    "architecture": r"architecture|system design|design (?:the |a )?(?:system|api|database)",
    "code completion": r"autocomplete|complete (?:the |this )?(?:code|function|method)",
    "research": r"(?:do|conduct|carry out|help me|can you|please)\s+(?:some\s+|a\s+|the\s+)?research|research (?:papers?|articles?|studies)|literature review|peer.reviewed|(?:find|cite|give me|list|provide|suggest)\s+(?:\w+\s+){0,2}(?:sources|citations|references)",
    "math": r"derive|prove|integrate|solve|equation|theorem|probability",
    "analysis": r"analy[sz]e|data analysis|correlation|regression|dataset|statistics",
    "classification": r"classify|classification|categorize|label|triage|sentiment",
    "extraction": r"extract(?:ion)?|parse|convert to json",
    "translation": r"translat(?:e|ion)",
    "summarization": r"summari[zs]e|summary|tl.dr",
    "editing": r"edit|rewrite|proofread|rephrase|correct (?:the )?grammar|shorten",
    "documentation": r"documentation|readme|docstrings?|document (?:the |this )?(?:code|api)",
    "writing": r"draft (?:an?|the|my)|compose (?:an?|the|my)|poem|short story|write (?:an? )?(?:email|reply|letter)",
    "explanation": r"explain|how does|walk me through",
    "automation": r"automate|batch process|schedule (?:a |the |this )?(?:job|task|script|backup|workflow|report|email)s?|cron",
    "coding": r"implement|generate code|code|python|javascript|typescript|rust|function|sql|\w+\.(?:py|js|rs|go|ts|java)",
    "tool use": r"use (?:a |the )?tool|search files|read file|tool call|tool result",
}
_MORE = {
    "debugging": r"stacktrace|segfault|typeerror|syntaxerror|valueerror",
    "classification": r"categorise",
}
for _name, _expr in _MORE.items():
    _RULES[_name] += "|" + _expr
_RULES = {label: re.compile(r"\b(?:" + expr + r")\b", re.I) for label, expr in _RULES.items()}
# Weaker descriptions observed on the development fold. These can suggest a
# category for review but cannot on their own authorize a cheaper route.
_INDIRECT = {
    "classification": r"identify which|which of (?:these|the following) (?:\w+ )?(?:are|belong)|each of the following|group (?:these|the following)",
    "extraction": r"from the passage|comma[ -]separated|separate them with|list the names of",
    "summarization": r"key (?:points|takeaways)|main (?:points|ideas)|in your own words|from the given text",
    "writing": r"write an?|imagine you are|letter to|diary entry|make up a|short fiction|bedtime story|"
               r"prompt generator|(?:create|write|generate|make)\s+(?:\w+\s+){0,3}prompts|"
               r"(?:generate|create|write|give me|add|make)\s+(?:an?\s+|\d+\s+|only\s+a\s+|some\s+)?(?:\w+\s+){0,2}"
               r"(?:titles?|descriptions?|captions?|taglines?|hashtags|slogans?)|"
               r"(?:make|create|generate|give me)\s+(?:an?\s+|\d+\s+|some\s+)?(?:\w+\s+){0,2}"
               r"(?:articles?|blog posts?|essays?|stories|story|poems?|scripts?|scenes?|chapters?)|"
               r"fan ?fic(?:tion)?|backstory|there would be dialogue|point of view|"
               r"continue (?:the |this )?(?:scene|chapter|dialogue|story)|(?:give me|write) (?:a )?(?:response|reply) to",
    "translation": r"how (?:would you|do you) say|in french",
    "editing": r"make (?:it|this) (?:shorter|more concise|sound)|polish (?:this|my)|fix (?:the )?typos?",
    "explanation": r"what does .{1,80} mean|help me understand|why (?:do|does|is)",
    "analysis": r"mean and median|pivot table|plot the|standard deviation",
    "automation": r"for every file|for each row|for all files",
}
_INDIRECT = {k: re.compile(r"\b(?:" + pattern + r")\b", re.I) for k, pattern in _INDIRECT.items()}
# A story set up as a script: two speaker lines such as `Natsuki: "..."`, with an optional stage direction in brackets.
_SPEAKER = r"\b[A-Z][a-z]+: *(?:\([^)\n]{0,80}\) *)?[\u201c\"]"
_INDIRECT["writing"] = re.compile(_INDIRECT["writing"].pattern + "|(?-i:" + _SPEAKER + r"[\s\S]{0,600}?" + _SPEAKER + ")", re.I)
_LABELS = set(_RULES) | set(advisor_lang.cues()) | set(advisor_lang._WEAK) | {"unknown", "question"}
def _precision_table():
    """Measured natural-prompt precision per label. A missing file means no label is trusted for routing."""
    try:
        with open(Path(__file__).with_name("data") / "label-precision.json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return dict(threshold_lower95=1.1, labels={}, source="unavailable")


PRECISION = _precision_table()
MIN_TEMPLATE = 5  # identical templates before repetition, not the label, may qualify a request for a trial


def label_trust(label, cue):
    """How far a label can steer routing: manual and well measured labels may, others may not."""
    if cue == "manual correction":
        return dict(status="manual", precision=None, lower95=None, n=None)
    entry = PRECISION["labels"].get(label)
    if entry is None:
        return dict(status="unmeasured", precision=None, lower95=None, n=0)
    status = "trusted" if entry["lower95"] >= PRECISION["threshold_lower95"] else "untrusted"
    return dict(status=status, precision=entry["precision"], lower95=entry["lower95"], n=entry["predicted"])


_ROUTINE = {"classification", "extraction", "translation", "summarization", "editing",
            "documentation", "code completion", "writing"}
_RISK = re.compile(r"\b(?:confidential|private|medical|patient|passport|password|secret|ssn|"
                   r"bank account|credit card|personal data|legal advice|diagnos\w*|salary|"
                   r"api[_ -]?key|sensitive)\b|\S@\S", re.I)


@functools.lru_cache(maxsize=1 << 16)
def _risky(text):
    """Whether `text` names sensitive material. Cached by text: each call of an agent session carries every earlier message
    of that session, so without the cache a session's check grows with the square of its length."""
    return bool(_RISK.search(text))


_CORRECTION = re.compile(r"\b(?:wrong|try again|incorrect|still (?:broken|fails)|you missed)\b", re.I)
_EXTERNAL = re.compile(r"\b(?:latest|today|current news|web search|browse|search online)\b", re.I)


_COMPLEX = re.compile(
    r"\b(?:across (?:multiple|several)|cross[- ]repo(?:sitory)?|multi[- ](?:file|step|hop)|"
    r"root cause|trade[- ]?offs?|edge cases?|prove|justify|step by step|"
    r"and then|reconcile|production)\b", re.I)
_STRUCTURE = (
    ("debugging", re.compile(r"(?m)^(?:\w*(?:Error|Exception):|panic:|at \S+ \(.+:\d+\))")),
    ("math", re.compile(r"(?:\d|[xyz])\s*[+*^=−]\s*\d|[∫∑√]|\\(?:frac|sqrt)\{")),   # not "-" or "/": ranges and dates
    # A bare function signature with a docstring and no instruction is a stub to finish.
    ("code completion", re.compile(r"\A\s*(?:(?:from|import) [^\n]+\n+)*def \w+\([^\n]*\)[^\n]*:[ \t]*\n\s*(?:\"\"\"|''')")),
    ("coding", re.compile(r"(?m)^[ \t]*(?:```\w+|def \w+\(|(?:const|let) \w+\s*=|#include <)")),
)


def _labels(text):
    hits = {}
    for label, rule in _RULES.items():
        match = rule.search(text)
        if match:
            hits[label] = match.start()
    for label, start in advisor_lang.folded_matches(text).items():
        hits[label] = min(start, hits.get(label, start))
    return [label for label, _ in sorted(hits.items(), key=lambda pair: pair[1])]


def _window(prompt):
    """The part of a request that states the task. In a long request, material pasted between
    the opening and the closing is skipped, because it often quotes unrelated task words."""
    if len(prompt) <= 700:
        return prompt
    return prompt[:450] + "\n" + prompt[-250:]


def _signals(call, override):
    if call.signals is not None:   # a ledger row: worked out while the text was read, which the ledger does not keep
        from .advisor_ledger import precomputed
        return precomputed(call, override)
    system = "\n".join(text for role, text in call.messages if role == "system") or call.system
    prompt = call.prompt
    tool = any(role in ("function", "tool") or TOOL_CALL in text or TOOL_RESULT in text
               or text.startswith("The assistant had these tools:") for role, text in call.messages)
    sensitive = any(_risky(text) for _, text in call.messages) or bool(_RISK.search(system + "\n" + prompt))
    correction = bool(_CORRECTION.search(prompt))
    external = bool(_EXTERNAL.search(prompt))
    followup = any(role == "assistant" for role, _ in call.messages)
    labels = _labels(_window(prompt))
    source = "prompt"
    if not labels:
        labels = _labels(system[:2048])
        source = "system instruction"
    if prompt.startswith(TOOL_RESULT):
        labels = ["tool use"]
    if override is not None:
        labels = [override]
        source = "manual correction"
    guess = advisor_lang.predict(prompt)
    if not labels and guess:
        labels, source = [guess[0]], "task model"
    if not labels:
        labels = [k for k, cue in _INDIRECT.items() if cue.search(prompt[:2048])] + advisor_lang.weak_labels(prompt)
        source = "indirect cue"
    if not labels:
        labels = [task for task, rule in _STRUCTURE if rule.search(prompt[:2048])]
        source = "structural cue"
    if not labels:
        labels = ["question" if prompt.rstrip().endswith("?") else "unknown"]
        source = "no specific task cue"

    # "Complete this function" also matches the generic coding cue.
    harder = set(labels) - _ROUTINE
    if labels[0] == "code completion":
        harder.discard("coding")
    complex_steps = bool(_COMPLEX.search(prompt) or _COMPLEX.search(system))
    risks = [name for flag, name in (
        (source in ("indirect cue", "task model"), "review label"), (tool, "tool context"), (followup, "prior turns"), (sensitive, "possible sensitive data"),
        (correction, "possible correction"), (external, "external information"),
        (complex_steps, "multiple steps or constraints"), (bool(harder), "difficulty unclear"),
    ) if flag]
    reason = f"{labels[0]} ({source}) · " + (", ".join(risks) if risks else "single-turn trial candidate")
    difficulty = "elevated" if tool or complex_steps or correction else "uncertain" if risks else "routine candidate"
    row = dict(task=labels[0], labels=labels, cue=source, difficulty=difficulty, reason=reason, routine=not risks, sensitive=sensitive,
               tool_context=tool, correction=correction, external=external)
    row["_extra"] = dict(guess=guess, followup=followup, complex_steps=complex_steps, harder=bool(harder))
    return row


def _template(call, task):
    if call.signals is not None:
        return task, call.signals["template"]
    # A long shared instruction often defines a template with variable user data.
    system = " ".join(call.system.lower().split())
    prompt = " ".join(call.prompt.lower().split())
    if len(system) >= 24 and task in _labels(system[:2048]) and task in _ROUTINE:
        return task, system
    return task, system, re.sub(r"\d+", "#", prompt)


def _clusters(calls, rows, session_ids):
    """Bounded online grouping. Match a fixed exemplar to avoid chains of weak similarities."""
    seeds = defaultdict(list)
    totals, sessions = {}, defaultdict(set)
    over_limit = 0
    for call, row, sid in zip(calls, rows, session_ids):
        prompt = re.sub(r"\d+", "0", call.prompt[:1024].casefold())
        words = re.findall(r"\w+", prompt)[:24]
        features = set(zip(words, words[1:]))
        if len(features) < 3:
            continue
        task = row["task"]
        # Sørensen–Dice similarity. Keep the earliest exemplar for ties.
        best, chosen = 0., None
        for index, anchor in seeds[task]:
            score = 2 * len(features & anchor) / (len(features) + len(anchor))
            if score >= 0.65 and score > best:
                chosen, best = index, score
        if chosen is None:
            if len(seeds[task]) >= 128:
                over_limit += 1
                continue
            chosen = row["request"]
            seeds[task].append((chosen, features))
            totals[chosen] = dict(task=task, first_request=chosen, requests=0, tokens=0)
        row["cluster"] = chosen
        totals[chosen]["requests"] += 1
        totals[chosen]["tokens"] += call.input_tokens + call.output_tokens
        sessions[chosen].add(sid)
    groups = [dict(group, sessions=len(sessions[i])) for i, group in totals.items() if group["requests"] > 1]
    return sorted(groups, key=lambda group: -group["requests"]), over_limit


def _history(calls, rows):
    """Compare equal-weight matched inputs and show sensitivity to dropping any one input."""
    from .advisor_hardware import MODELS

    names = {}
    groups = defaultdict(lambda: defaultdict(list))
    targets = defaultdict(set)
    for call, row in zip(calls, rows):
        if call.truth is None or not call.model or call.model.lower() in {"unknown", "unspecified"}:
            continue
        model = call.model if call.model in MODELS else names.setdefault(call.model, f"Model {len(names)+1}")
        key = row["task"], call.messages
        targets[key].add(call.truth)
        groups[key][model].append(call.output == call.truth)

    pairs = defaultdict(Counter)
    coverage = Counter()
    skipped = conflicts = 0
    for key, models in groups.items():
        task, _ = key
        if len(targets[key]) != 1:
            conflicts += 1
            continue
        if len(models) > 16:  # bound pair expansion from untrusted model IDs
            skipped += 1
            continue
        for model in models:
            coverage[task, model] += 1
        for a, b in combinations(sorted(models), 2):
            pair = pairs[task, a, b]
            left, right = sum(models[a]) / len(models[a]), sum(models[b]) / len(models[b])
            delta = left - right
            pair["matched_inputs"] += 1
            pair["a_exact_equivalents"] += left
            pair["b_exact_equivalents"] += right
            pair["a_higher"] += delta > 0
            pair["b_higher"] += delta < 0
            pair["ties"] += delta == 0
            pair["max"] = max(pair.get("max", delta), delta)
            pair["min"] = min(pair.get("min", delta), delta)

    result = []
    for (task, a, b), counts in pairs.items():
        n = counts["matched_inputs"]
        difference = counts["a_exact_equivalents"] - counts["b_exact_equivalents"]
        high, low = counts.pop("max"), counts.pop("min")
        # A perturbation range, without distributional or independence assumptions.
        bounds = [(difference - x) / (n - 1) for x in (high, low)] if n > 1 else None
        result.append(dict(task=task, a=a, b=b, **counts, a_labeled_inputs=coverage[task, a],
                           b_labeled_inputs=coverage[task, b], gap_a_minus_b=difference / n,
                           leave_one_out_gap=bounds))
    return sorted(result, key=lambda item: -item["matched_inputs"]), skipped, conflicts


_FILES = re.compile(r"\b(?:attached|attachment|this (?:file|repo|repository|codebase|folder|project|spreadsheet|pdf|document)|"
                    r"the (?:file|repo|repository|codebase|folder)s?|uploaded|these files)\b", re.I)
_MEDIA = re.compile(r"\b(?:images?|photos?|pictures?|screenshots?|diagrams?|charts? (?:image|screenshot)|videos?|audio|recordings?|"
                    r"scanned|scan of|ocr|handwritten|pdfs?|slides?|figure below)\b", re.I)
_STEPS = re.compile(r"(?m)^\s*(?:\d+[.)]|step \d+|[-*]\s+\[ \])\s+\S")
_CODE_BLOCK = re.compile(r"```|^[ \t]{4,}\S", re.M)


def _indicators(call, row):
    """Explainable structural signals, never a measurement of model quality. Each indicator lists what triggered it."""
    prompt, extra = call.prompt, row["_extra"]
    labels = row["labels"]
    steps = len(_STEPS.findall(prompt))
    pasted = len(prompt) > 700 or bool(_CODE_BLOCK.search(prompt)) or prompt.count("\n") >= 10
    complexity = [name for flag, name in (
        (extra["complex_steps"], "multiple steps or constraints"), (steps >= 3, "three or more listed steps"),
        (len(prompt) > 2000, "long request"), (bool(_FILES.search(prompt)), "refers to several files or a repository"),
        (bool(set(labels) - _ROUTINE - {"question", "unknown", "conversation"}), "non-routine task label"), (row["tool_context"], "tool context"),
        (extra["followup"], "prior assistant turns"), (row["correction"], "correction language")) if flag]
    context = [name for flag, name in (
        (pasted, "pasted material"), (bool(_FILES.search(prompt)), "named files or repository"),
        (extra["followup"], "prior conversation"), (row["external"], "current information")) if flag]
    tool_signals = [name for flag, name in (
        (row["tool_context"], "tool calls or results in context"), (row["task"] in ("tool use", "agent"), "task label needs tools"),
        (row["task"] == "automation" or "automation" in labels, "automation cue"), (row["external"], "current information"),
        (bool(_FILES.search(prompt)), "file or repository access")) if flag]
    media = sorted({m.group(0).lower() for m in _MEDIA.finditer(prompt[:2048])})
    routine_task = row["task"] in _ROUTINE
    level = "low" if len(complexity) <= 1 else "medium" if len(complexity) <= 3 else "high"
    modality = "needs image or file" if media else "text"
    tool = "explicit" if row["tool_context"] or row["task"] == "tool use" else "possible" if tool_signals else "none"
    if row["routine"] and row["repeated"] and row["task"] in ("classification", "extraction"):
        automation = ("high", ["repeated routine structured task"])
    elif row["routine"] and (row["repeated"] or routine_task):
        automation = ("medium", ["routine task label" if routine_task else "repeated template"])
    else:
        automation = ("low", ["not a routine single-turn task"])
    if level == "high" or tool == "explicit" or modality != "text" or row["sensitive"]:
        small = ("unlikely", [name for flag, name in ((level == "high", "high complexity"), (tool == "explicit", "tool dependence"),
                                                      (modality != "text", "needs image or file"), (row["sensitive"], "sensitive cues")) if flag])
    elif row["routine"] and level == "low":
        small = ("plausible", ["routine, low complexity, text only"])
    else:
        small = ("uncertain", ["not routine or not low complexity"])
    return dict(
        complexity=dict(level=level, signals=complexity),
        context_requirement=dict(level="self-contained" if not context else context[0], signals=context),
        tool_dependence=dict(level=tool, signals=tool_signals),
        modality_requirement=dict(level=modality, signals=media),
        automation_potential=dict(level=automation[0], signals=automation[1]),
        small_model_suitability=dict(level=small[0], signals=small[1],
                                     note="structural estimate only; quality on your data is untested"))


def _detail(call, row):
    """Optional per-request explanation: each label with its cue and confidence, the model's own suggestion, and indicators.
    A ledger row has no text, so it has no indicators."""
    extra = row["_extra"]
    confidence = extra["guess"][1] if row["cue"] == "task model" and extra["guess"] else None
    row["label_details"] = [dict(label=label, cue=row["cue"], confidence=None if confidence is None else round(confidence, 4))
                            for label in row["labels"]]
    row["model_suggestion"] = (dict(label=extra["guess"][0], confidence=round(extra["guess"][1], 4))
                               if extra["guess"] else None)
    row["indicators"] = None if call.signals is not None else _indicators(call, row)


def analyze(calls, session_ids, overrides=None, detail=False):
    """Return one decision per call in input order and a content-free summary. With detail=True every row also has
    label_details, model_suggestion, follows_session_objective and indicators. The default rows are unchanged."""
    if len(calls) != len(session_ids):
        raise ConfigError("Each request needs a session assignment")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict) or any(
        not isinstance(label, str) or label not in _LABELS or not isinstance(key, str)
        or not re.fullmatch(r"[1-9][0-9]{0,15}", key) or int(key) > len(calls)
        for key, label in overrides.items()
    ):
        raise ConfigError("Use request numbers starting at 1 and one of " + ", ".join(sorted(_LABELS)))

    rows, seen, first = [], set(), {}
    sizes = Counter(session_ids)
    for i, (call, sid) in enumerate(zip(calls, session_ids), 1):
        row = _signals(call, overrides.get(str(i)))
        template = _template(call, row["task"])
        row.update(request=i, repeated=template in seen, session_task=first.setdefault(sid, row["task"]))
        row["automation_candidate"] = row["routine"] and row["repeated"] and row["task"] in {
            "classification", "extraction"}
        seen.add(template)
        if detail:
            _detail(call, row)
            row["follows_session_objective"] = row["task"] == row["session_task"]
        del row["_extra"]
        row["_template"] = template
        rows.append(row)

    # A label steers routing only if it is measured as reliable on real prompts. Otherwise the request is routed
    # by repetition (an identical template seen at least MIN_TEMPLATE times) or kept on the original model.
    templates = Counter(row.pop("_template") for row in rows)
    for call, row in zip(calls, rows):
        trust = label_trust(row["task"], row["cue"])
        basis = None
        if row["routine"]:
            if trust["status"] in ("trusted", "manual"):
                basis = "manual correction" if trust["status"] == "manual" else "trusted label"
            elif templates[_template(call, row["task"])] >= MIN_TEMPLATE:
                basis = "repeated template"
                row["reason"] += " · by repetition"
            else:
                row.update(routine=False, difficulty="uncertain")
                row["reason"] = (f"{row['task']} ({row['cue']}) · label unreliable on real prompts "
                                 f"({trust['status']}), kept on the original model")
        if basis:
            row["routing_basis"] = basis
        row["automation_candidate"] = bool(row["routine"] and row["repeated"] and row["task"] in {
            "classification", "extraction"})

    pairs, skipped, conflicts = _history(calls, rows)
    clusters, ungrouped = _clusters(calls, rows, session_ids)
    difficulty = Counter(row["difficulty"] for row in rows)
    truth = sum(c.truth is not None for c in calls)
    matches = sum(c.truth is not None and c.output == c.truth for c in calls)
    feedback = sum(c.accepted is not None for c in calls)
    accepted = sum(c.accepted is True for c in calls)
    repeats = sum(r["repeated"] for r in rows)
    tools = sum(TOOL_CALL in c.output for c in calls)
    unknown = sum(r["task"] == "unknown" for r in rows)
    multi = sum(size > 1 for size in sizes.values())
    corrections = sum(r["correction"] for r in rows)
    profiles = defaultdict(Counter)
    repeated_targets = set()
    for c, row in zip(calls, rows):
        profile = profiles[row["task"]]
        profile["requests"] += 1
        profile["input_tokens"] += c.input_tokens
        profile["output_tokens"] += c.output_tokens
        profile["peak_input_tokens"] = max(c.input_tokens, profile["peak_input_tokens"])
        profile["tool_context"] += row["tool_context"]
        profile["sensitive"] += row["sensitive"]
        profile["external"] += row["external"]
        profile["automation_candidates"] += row["automation_candidate"]
        profile["elevated"] += row["difficulty"] == "elevated"
        profile["repeated_routine"] += row["repeated"] and row["routine"]
        profile["supplied_targets"] += c.truth is not None
        profile["exact_matches"] += c.truth is not None and c.output == c.truth
        if row["repeated"] and row["routine"] and c.truth is not None:
            repeated_targets.add((row["task"], c.messages))
    structured = sum(row["automation_candidate"] for row in rows)
    findings = [
        f"{multi} sessions contain multiple requests. {tools} replies contain tool-call markers.",
        f"{repeats} requests repeat an earlier template. {unknown} lack recognizable task cues.",
        f"{len(repeated_targets)} distinct repeated routine inputs have supplied targets. "
        "Verify labels, rights and a separate test split before considering training.",
        f"{corrections} requests suggest corrections. These may refer to other work.",
        f"{matches} exact text matches among {truth} supplied targets. Check target independence and format.",
        f"{accepted} accepted among {feedback} feedback records. Acceptance alone cannot establish correctness.",
    ]
    if clusters:
        top = clusters[0]
        findings.append(f"{len(clusters)} groups share similar wording. The largest has {top['requests']} "
                        f"{top['task']} requests across {top['sessions']} sessions. Check the first "
                        f"example at request {top['first_request']} before treating them as one workflow.")
    if difficulty["elevated"]:
        findings.append(f"{difficulty['elevated']} requests have tool, correction or complexity cues. "
                        "Keep these on the established route pending review.")
    if conflicts:
        findings.append(f"Excluded {conflicts} inputs with conflicting targets from model comparisons.")
    if structured:
        findings.append(f"Try a fixed parser or lookup table on {structured} repeated structured requests "
                        "and check edge cases against independent labels.")
    if pairs:
        findings.append("Identical inputs and targets allow descriptive comparisons. Selection and decoding may differ.")
        for p in pairs[:5]:
            n = p["matched_inputs"]
            bounds = p["leave_one_out_gap"]
            sensitivity = ("One match is too little to check stability." if bounds is None else
                           f"Dropping one input gives a first-minus-second gap from "
                           f"{bounds[0]*100:+.1f} to {bounds[1]*100:+.1f} percentage points.")
            findings.append(f"{p['task']} on {n} matched inputs out of {p['a_labeled_inputs']} and "
                            f"{p['b_labeled_inputs']} labeled inputs respectively, mean exact agreement "
                            f"{p['a']} {p['a_exact_equivalents']/n:.1%} vs {p['b']} {p['b_exact_equivalents']/n:.1%}. {sensitivity}")
    else:
        findings.append("No matched model comparison available. Private replacement quality remains unknown.")
    return rows, dict(requests=rows, profiles=dict(profiles), session_tasks=dict(Counter(first.values())), multi_request_sessions=multi,
                      findings=findings, truth_count=truth, exact_matches=matches, feedback_count=feedback,
                      accepted=accepted, comparisons=pairs, oversized_comparisons_skipped=skipped,
                      clusters=clusters, cluster_limit_skips=ungrouped, difficulty=dict(difficulty),
                      conflicting_targets=conflicts, automation_candidates=structured,
                      repeated=repeats, corrections=corrections, tool_replies=tools)
