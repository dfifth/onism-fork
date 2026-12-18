"""English text features and a small offline task model.

The model is a sparse multinomial logistic regression over word, word-pair and
leading-word features. Its weights ship as ``data/advisor-task-model.json`` and
come from ``bench/advisor/train.py``. It only proposes a label when the rules
found no explicit cue, it abstains below per-label thresholds, and callers must
treat its labels as unreviewed suggestions.
"""
import json
import math
import os
import re
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("data") / "advisor-task-model.json"
# The default weights were trained only on permissively licensed data (MIT, Apache-2.0, CC0, CC BY).
# Set ONISM_TASK_MODEL=off to use rules alone. This build bundles only the default model.
_WORD = re.compile(r"\w+")
HEAD = 400  # characters read; keeps cost bounded on long prompts
_SYMBOLS = frozenset("(){}[]=<>#$\\^*+/:;`_%@|&")


def fold_text(text):
    """Lower-case the text. The length is unchanged except for rare letters such as a dotted capital I."""
    return text.lower()


def features(text):
    """Return a set of feature strings. Words come from the first non-empty line only, so
    pasted material after the instruction contributes just its size."""
    text = text.lstrip()
    first, _, _ = text[:HEAD].partition("\n")
    body = max(len(text) - len(first), 0)
    folded = fold_text(first)
    words = _WORD.findall(folded)
    words = words[:48]
    feats = {"u:" + w for w in words}
    feats.update("b:" + a + " " + b for a, b in zip(words, words[1:]))
    if words:
        feats.add("f1:" + words[0])
        feats.add("f2:" + " ".join(words[:2]))
    feats.add("len:" + str(min(len(words).bit_length(), 6)))
    feats.add("body:" + str(min(body.bit_length() // 2, 6)))
    if first.rstrip().endswith("?"):
        feats.add("end:?")
    # Symbols and digits carry structure that words miss: code, formulas, identifiers.
    feats.update("sym:" + ch for ch in set(first[:200]) & _SYMBOLS)
    feats.add("dig:" + str(min(sum(map(str.isdigit, first[:200])).bit_length(), 4)))
    return feats


# Explicit cues, matched on lower-cased text.
# These supplement the base rules in advisor_tasks. They are English only, written from
# general vocabulary and checked on the development fold only.
_SPELLED = {
    "coding": r"(?:write|generate|create|build|make|implement|code|develop)\s+(?:me\s+)?(?:an?\s+|the\s+|some\s+)?(?:\w+\s+){0,2}(?:function|program|class|method|query|regex|module|endpoint|cli|component|website|web app|bot|api|app|algorithm|unit tests?)\b|unit tests?|\b(?:python|bash|shell|powershell|node|javascript|js|lua|bat|batch|vba|autohotkey|ahk|gdscript|google apps) script\b|(?<!no )(?<!or )(?<!without )(?<!include )\b(?:html|css|php|kotlin|swift|golang|c\+\+|node\.?js|django|flask|bash|dockerfile)\b|\b(?:using|with|in|import|via) pandas\b|\bpandas (?:dataframe|df|series|library|module|code|groupby|read_csv|merge|pivot)|\breact(?:\.?js| native| app| component| hook| router)s?\b",
    "debugging": r"not working|(?:does|do|did|is|are|was)(?:n'?t| not)\s+(?:work|compile|run|start|build|load|launch)|won'?t (?:compile|run|start|build|load)|throws?\s+(?:an?\s+)?(?:error|exception)|(?:getting|got|see|seeing|receive|receiving)\s+(?:an?\s+|this\s+|the\s+)?(?:error|exception)|error (?:message|code|log)|(?:fix(?:ing)?|found|find|have|has|got|there(?:'s| is)|hit|squash)\s+(?:an?\s+|the\s+|this\s+|another\s+)?bugs?\b|segmentation fault|null ?pointer|undefined is not|cannot read propert|(?:key|attribute|index|name|import|type|syntax|value)error|modulenotfound|exit code [1-9]|nan (?:error|values?) in",
    "refactoring": r"clean up (?:this |the |my )?code|simplify (?:this |the |my )?(?:code|function|method|class)|optimi[sz]e (?:this |the |my )?(?:code|function|loop|query|method)|make (?:this|it|the|my)(?: code)? more (?:readable|maintainable|efficient|pythonic|idiomatic)|rename (?:the )?(?:variables?|functions?|methods?)|reduce duplication|remove duplicat\w+ code|extract (?:a |the )?(?:method|function|class|helper)\b|split (?:this|the) (?:function|class|file)",
    "architecture": r"microservices?|system architecture|high[- ]level design|design (?:a |an |the )?(?:\w+ ){0,2}(?:architecture|schema|data model|distributed|scalable|pipeline|backend|infrastructure)|how (?:should|would|do) (?:i|we) (?:structure|architect|organi[sz]e) (?:the |my |our |this )?(?:system|app|code|project|service|backend|database)|\bmonolith|event[- ]driven|database schema|entity[- ]relationship|\bsaga pattern",
    "code review": r"(?:review|critique|audit|look over|check over|go over)\s+(?:my|this|the|our|these)\s+(?:\w+\s+){0,2}(?:code|pr|pull request|diff|patch|commit|implementation|changes|function)\b|code smells?|\blgtm\b|security review of (?:the|this) code|any (?:issues|problems|bugs) (?:with|in) (?:my|this) code",
    "code completion": r"auto-?complete|finish (?:the |this |my |writing )?(?:code|function|method|class|implementation|script)|complete (?:the )?(?:rest|remaining|following) (?:of )?(?:the )?(?:code|function|method|class)|continue (?:the |this |my )?code|fill in the (?:rest|blanks?|missing)(?: (?:of|in))?(?: the)? (?:code|function|method)",
    "research": r"state of the art|state-of-the-art|survey of|compare (?:the )?(?:options|approaches|alternatives|tools|frameworks|vendors)|pros and cons|what does the (?:literature|research|evidence) say|find (?:\w+ ){0,2}(?:papers|articles|studies|sources|references)|systematic review|market research|competitive analysis|(?:with|cite|include) (?:sources|references|citations)|deep dive (?:into|on)",
    "translation": r"translate|translation|(?:from|to) (?:english|spanish|french|german|portuguese|italian|dutch|russian|chinese|japanese|korean|arabic|hindi|turkish|polish|latin)\s+(?:to|into|from)\s|into (?:english|spanish|french|german|portuguese|italian|dutch|russian|chinese|japanese|korean|arabic|hindi|turkish|polish)\b|how (?:do|would) (?:you|i) say .{1,60} in (?:english|spanish|french|german|portuguese|italian)",
    "summarization": r"summari[sz]\w+|sum (?:it |this |that |these )?up|recap\b|condense|abstract of|(?:give|write|provide|make|need|want)\s+(?:me\s+)?(?:an?\s+)?(?:short\s+|brief\s+|quick\s+|concise\s+|one[- ]paragraph\s+)?(?:summary|synopsis|overview|recap|digest)|boil (?:it |this )?down|tl;?dr|\bgist of|key (?:points|takeaways|ideas)|main (?:points|ideas|takeaways)|shorten (?:this |the )?(?:article|text|document|report|passage)|synopsis",
    "extraction": r"extract\w*|pull out|\bscrape|(?:convert|turn|transform|put|format)\s+(?:this |the |these |it )?(?:\w+ ){0,3}(?:to|into|as|in)\s+(?:a )?(?:json|csv|a table|table|yaml|xml|structured|markdown table)|(?:list|find|identify|get|give me|return)\s+(?:all\s+)?(?:the\s+)?(?:names?|dates?|emails?|e-mail addresses|entities|addresses|phone numbers|amounts|prices|keywords|people|places|locations|organi[sz]ations|numbers|urls?|hashtags)\s+(?:in|from|mentioned|found|appearing)|named entit(?:y|ies)|key[- ]value pairs|(?:output|respond|reply|answer|return)\s+(?:the (?:result|answer|output|data)\s+)?(?:only\s+)?(?:as|in|with)\s+(?:valid\s+)?json|\bjson (?:schema|format|output|object)\b|fill (?:in )?(?:the )?(?:fields|form)",
    "classification": r"classif\w+|categori[sz]\w+|(?:label|tag|annotate)\s+(?:each|every|the|these|this|all)\b|sentiment|(?:is|are)\s+(?:this|these|the following|the text)\s+(?:\w+\s+){0,3}(?:positive|negative|spam|toxic|offensive|relevant|urgent|a complaint)|positive,? (?:or|negative)|negative,? or positive|spam or (?:not|ham)|which (?:category|class|label|bucket)|assign (?:an? |one |each )?(?:label|category|tag|class|priority)|sort (?:these|the following|each) into|triage|what (?:type|kind|genre) of (?:\w+ )?(?:is|are) (?:this|these)|identify (?:the )?(?:language|intent|topic|tone) of",
    "editing": r"\bedit\b|rewrite|proofread|rephrase|paraphrase|reword|improve (?:the |this |my |these )?(?:\w+ )?(?:writing|text|wording|essay|paragraph|sentence|email|draft|copy)|make (?:this|it|the|my)(?: (?:text|email|message|paragraph|draft|sentence|reply))?\s+(?:sound\s+)?(?:more\s+)?(?:professional|formal|casual|concise|clear|polite|friendly|shorter|longer|natural|persuasive)|fix (?:the |my |this |any )?(?:grammar|spelling|punctuation|typos?|wording|tone)|grammar (?:check|mistakes|errors)|tighten|polish|change the tone|shorten (?:this|it|the)\b|lengthen|(?:correct|check)\s+(?:the |my |this )?(?:grammar|spelling)",
    "writing": r"write (?:me )?(?:an?\s+|the\s+|some\s+|my\s+)?(?:\w+\s+){0,2}(?:poem|story|essay|letter|email|e-mail|blog post|article|song|lyrics|speech|cover letter|haiku|limerick|joke|caption|tweet|post|slogan|product description|newsletter|toast|eulogy|monologue|dialogue|scene|novel|chapter|fan ?fiction|bio|message|reply|review|ad copy|jingle|rap|sonnet)\b|\bcompose (?:an?|the|my)\b|tell me (?:an?|another) (?:joke|story|riddle)|\bdraft (?:an?|the|my)\b|brainstorm (?:\w+ ){0,2}(?:names?|ideas|titles|slogans|taglines)|(?:write|create|suggest|need|give me)\s+(?:an?\s+|some\s+)?(?:catchy\s+)?taglines?|short story|creative writing|role-?play\b|pretend (?:you are|to be)|once upon a time|continue (?:the|this) story",
    "explanation": r"explain\w*|\beli5\b|difference between|how does .{1,60} work|why (?:does|do|is|are|did)\b|teach me|help me understand|walk me through|can you clarify|describe how|what does .{1,80} mean",
    "math": r"\bsolve\b|calculate\b|\bcompute\b|derivative|integral|equation|how many .{1,60} (?:if|when|are there in|does it take)|what is \d|\d+\s*(?:[×*+^−]|plus|minus|times|divided by)\s*\d+|percentage of|probability|expected value|matrix|eigen\w*|factori[sz]e|simplify the expression|\bprove\b|theorem|\bmean of\b|square root|prime numbers?|modulo|logarithm|sin\(|cos\(|tan\(",
    "analysis": r"analy[sz]\w+|trends? (?:in|of|from)|insights? (?:from|into|in)|correlat\w+|regression|forecast|\bkpis?\b|cohorts?|churn|a/b test|statistical(?:ly)?|outliers?|pivot|dashboard|visuali[sz]e (?:the |this |my |our |these |your )?(?:\w+ )?(?:data|dataset|results|numbers|distribution|trends?|metrics|statistics|figures|sales|table|csv)\b|\bplot (?:the|a|this)\b|\bchart\b|\bcsv\b|(?:in|into|an|the|my|microsoft|ms) excel\b|excel (?:sheets?|spreadsheets?|files?|formulas?|workbooks?|tables?)\b|spreadsheet|data ?frame|summary statistics|standard deviation|mean and median|group by|moving average|time series|distribution of",
    "documentation": r"(?:write|generate|create|update|add|draft)\s+(?:the |a |some |an )?(?:\w+ ){0,2}(?:docs|documentation|docstrings?|readme|comments|api docs|changelog|release notes|type hints|jsdoc|javadoc|man page|user guide|runbook|wiki page)\b|document (?:this|the|my) (?:code|function|api|module|class|endpoint|project|repo)|docstrings?|\breadme\b|jsdoc|javadoc",
    "automation": r"automat(?:e|ing|ion)|\bcron\b|webhooks?|zapier|batch (?:process|job|rename|convert)|(?:run|send|post|back ?up|check|sync|email|execute|trigger|download|update|clean|scrape|fetch)\w* (?:\w+ ){0,3}(?:every|each) (?:day|week|hour|minute|morning|night|month)|schedule (?:a |the |this )?(?:job|task|script|backup|workflow|report|email)s?\b|ci/cd|github actions|for (?:every|each|all) (?:file|row|folder|record|line|item|image)s?\b|script to (?:rename|move|copy|backup|sync|download|upload|clean)",
    "agent": r"autonomous(?:ly)?|multi[- ]step|agentic|run (?:the )?(?:tests|test suite|linter)|across (?:the |this |our )?(?:repo|repository|files|codebase|project)|(?:plan|break (?:it |this )?down).{1,60}(?:then|and) (?:execute|implement|run|carry out)|until (?:the )?(?:tests?|build|ci) (?:pass|passes|is green|succeeds)|iterate until|make (?:the )?(?:changes|edits|fixes) (?:and|then) (?:commit|push|open|run)|(?:open|create)\s+(?:a\s+)?(?:pr|pull request)\b|keep (?:going|trying) until|end[- ]to[- ]end (?:task|workflow)|do it yourself|take (?:the )?(?:necessary )?(?:steps|actions)",
    "tool use": r"use (?:the |a |an |your )?(?:tool|function|browser|calculator|search tool|terminal|shell)|call (?:the |a )?(?:tool|api|function)|search the web|browse (?:to|the)|fetch (?:the )?(?:url|page|link)|read (?:the )?file|function call|tool call|tool result",
}
_CUES = None


def cues():
    """Compile cue tables once, in the same order as the base rules."""
    global _CUES
    if _CUES is None:
        _CUES = {label: re.compile(r"(?<![\w])(?:" + expr + r")", re.I) for label, expr in _SPELLED.items()}
    return _CUES


# The cues hold no capital letter, so on lower-cased text ignoring case changes only what matches two letters lower-casing
# leaves alone: a dotless i matches i, and a long s matches s. Mapping those two first gives the same matches without
# ignoring case, which is much faster.
_UNCASED = str.maketrans({"\u0131": "i", "\u017f": "s"})
_LOWER_CUES = None


def _lower_cues():
    global _LOWER_CUES
    if _LOWER_CUES is None:
        _LOWER_CUES = {label: re.compile(r"(?<![\w])(?:" + expr + r")") for label, expr in _SPELLED.items()}
    return _LOWER_CUES


def folded_matches(text):
    """Return {label: earliest position} of the supplementary cues in accent-folded text."""
    folded = fold_text(text).translate(_UNCASED)
    hits = {}
    for label, rule in _lower_cues().items():
        match = rule.search(folded)
        if match:
            hits[label] = match.start()
    return hits


# Weaker, review-only cues. A hit suggests a label for a person to check and never
# qualifies a request for a cheaper route. "conversation" needs a very short request.
_WEAK = {
    "conversation": r"^\W*(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you|how are you|what'?s up|okay|great|perfect)\b[^\n]{0,60}$|^\W*(?:what(?:'s| is) your (?:name|favou?rite \w+)|who (?:made|created|built) you|how old are you|are you (?:a )?(?:bot|robot|human|real|an? ai)|do you have (?:any )?(?:pets|hobbies|siblings)|where are you from|tell me about yourself|(?:good)?bye|see you (?:later|soon))\b[^\n]{0,40}$",
    "document processing": r"\b(?:ocr|pdfs?|docx|scanned (?:\w+ )?(?:documents?|images?|pages?|forms?)|invoices?|receipts?|contracts?)\b|(?:this|the|attached|following) (?:documents?|file|forms?|attachments?)\b",
}
_WEAK = {label: re.compile(expr, re.I | re.M) for label, expr in _WEAK.items()}


def weak_labels(text):
    folded = fold_text(text[:600])
    short = len(text.strip()) < 90
    return [label for label, rule in _WEAK.items() if (short or label != "conversation") and rule.search(folded)]


_MODEL = None


def parse_model(raw):
    """Validate raw model JSON and return the runtime form. Raises ValueError, KeyError or TypeError on bad data."""
    labels = raw["labels"]
    weights = {k: tuple(v) for k, v in raw["weights"].items()}
    if len(raw["bias"]) != len(labels) or any(len(v) != len(labels) for v in weights.values()):
        raise ValueError
    return dict(labels=labels, scale=float(raw["scale"]), bias=raw["bias"], weights=weights,
                thresholds=raw["thresholds"], default=raw["default"], meta=raw.get("meta", {}),
                suppressed=frozenset(raw.get("suppressed", ())))


def model():
    """Load the bundled weights once. Missing or malformed data disables the model."""
    global _MODEL
    if _MODEL is None:
        choice = os.environ.get("ONISM_TASK_MODEL", "default").strip().lower()
        try:
            if choice in {"off", "sharealike"}:
                raise ValueError(choice)
            _MODEL = parse_model(json.loads(MODEL_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            _MODEL = {}
    return _MODEL


def scores(text, params=None):
    """Return {label: probability} or {} when no model is available."""
    params = model() if params is None else params
    if not params:
        return {}
    total = list(params["bias"])
    weights = params["weights"]
    for feat in features(text):
        row = weights.get(feat)
        if row:
            for i, value in enumerate(row):
                total[i] += value
    top = max(total)
    exp = [math.exp((v - top) * params["scale"]) for v in total]
    norm = sum(exp)
    return {label: e / norm for label, e in zip(params["labels"], exp)}


def predict(text, params=None):
    """Return (label, probability) for a confident non-default label, otherwise None. Text with no word or word pair
    known to the model is never labeled, so length and shape alone cannot propose a task."""
    params = model() if params is None else params
    probs = scores(text, params)
    if not probs:
        return None
    if not any(f[:2] in ("u:", "b:") and f in params["weights"] for f in features(text)):
        return None
    label = max(probs, key=probs.get)
    if label == params["default"] or label in params.get("suppressed", ()) or probs[label] < params["thresholds"].get(label, 1.1):
        return None
    return label, probs[label]
