"""People's votes on real prompts, as a cross-check of an "own" verdict that rests on benchmark scores.

The bundled file (onism/data/preference-votes-*.json, built by bench/advisor_bench/votes.py from the public Arena
leaderboard) holds one Bradley-Terry rating per catalog model and category of prompt. Two ratings state the share of
votes each model is expected to win against the other; nothing else is read into them, and they never enter a gap.

The check is one-sided and generous to the candidate: it takes the top of the candidate's 95% interval and the bottom
of your current model's. Only if your current model still wins more than half the votes plus the bar of that work (60%
at a 10-point bar) do the votes contradict the benchmarks; the answer then waits for a check on your own requests. A
model missing from the votes, or work with no matching category (agent jobs), is never blocked by them.
"""
import functools
import json

from . import advisor_bench, datafiles

CATEGORY = {   # task label -> Arena category of prompts; any other label of non-agent work -> all prompts
    "writing": "creative_writing", "editing": "instruction_following",
    "coding": "coding", "debugging": "coding", "refactoring": "coding",
    "math": "math", "question": "hard_prompts", "explanation": "hard_prompts", "research": "hard_prompts",
}
WORDS = {"overall": "all prompts", "creative_writing": "creative writing", "instruction_following": "instruction following",
         "coding": "coding", "math": "math", "hard_prompts": "hard prompts", "multi_turn": "multi-turn chats"}


def load(path=None):
    """{category: {catalog id: rating record}} and the source line, or ({}, None) when no vote file is bundled."""
    return _read(path or datafiles.latest("preference-votes"))


@functools.lru_cache(maxsize=4)
def _read(path):
    """Read once per file: a decision is remade many times (advisor_sensitivity), each time with the same votes."""
    if path is None:
        return {}, None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, None
    if doc.get("kind") != "public_preference_ratings":
        return {}, None
    refs = {advisor_bench.catalog_ref(i): i for i in advisor_bench._catalog_ids()}
    ratings = {cat: {refs.get(m, m): r for m, r in rows.items()} for cat, rows in (doc.get("ratings") or {}).items()}
    src = doc.get("source") or {}
    return ratings, dict(name=src.get("name"), url=src.get("url"), license=src.get("license"), published=src.get("published"))


def share(a, b):
    """Expected share of votes rating a wins against rating b."""
    return 1 / (1 + 10 ** ((b - a) / 400))


def category(task, agent):
    return None if agent else CATEGORY.get(task, "overall")


def against(ratings, candidate, incumbent, task, agent):
    """dict(category, share, best) of your current model against the candidate, or None when the votes cannot say.
    share: the expected share of votes your current model wins; best: the same with the intervals read in the
    candidate's favour."""
    cat = category(task, agent)
    rows = ratings.get(cat) if cat else None
    if not rows or candidate not in rows or incumbent not in rows:
        return None
    c, i = rows[candidate], rows[incumbent]
    return dict(category=cat, words=WORDS.get(cat, cat), share=share(i["rating"], c["rating"]),
                best=share(i["lower"], c["upper"]), votes=min(c["votes"], i["votes"]))


def contradicts(found, bar):
    """Whether the votes clearly disagree with a benchmark pass at this bar."""
    return bool(found) and found["best"] > 0.5 + bar
