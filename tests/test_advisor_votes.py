"""People's votes on real prompts cross-check an "own" verdict that rests on benchmarks. Invented models and ratings only,
except the last tests, which read the bundled files."""
import importlib.util
import json
from pathlib import Path

import pytest

from onism import advisor_bars, advisor_decide as D, advisor_next, advisor_votes
from tests.test_advisor_decide import GPU, SNAPSHOT, build_session, call, rows_for, table

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("votes_build", ROOT / "bench/advisor_bench/votes.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
SCORES = {"open/big-100b": .77, "open/small-8b": .72}   # 3 and 8 points below what you use now: both pass a 10-point bar


def rating(r, half=5, votes=5000):
    return dict(rating=r, lower=r - half, upper=r + half, votes=votes, name="x")


def ratings(big, small, cat="creative_writing"):
    return {cat: {"m": rating(1400), "open/big-100b": rating(big), "open/small-8b": rating(small)}}


def writing(monkeypatch, votes, task="writing"):
    monkeypatch.setattr(advisor_votes, "load", lambda path=None: (votes, dict(name="votes")))
    calls = [call(i, None, inp=2_000, at=10_000 * i) for i in range(30)]
    return D.decide(calls, [f"s{i}" for i in range(30)], rows_for(calls, task=task), SNAPSHOT, table(SCORES), {}, 30,
                    {"quick question": dict(cost=300.)}, hw=GPU)["workflows"][0]


def test_a_vote_share_is_what_two_ratings_state():
    assert advisor_votes.share(1400, 1400) == 0.5
    assert advisor_votes.share(1500, 1400) == pytest.approx(0.640, abs=1e-3)
    found = advisor_votes.against(ratings(1395, 1250), "open/small-8b", "m", "writing", agent=False)
    assert found["category"] == "creative_writing" and found["share"] == pytest.approx(0.703, abs=1e-3)
    assert found["best"] < found["share"]   # the intervals are read in the candidate's favour
    assert advisor_votes.contradicts(found, advisor_bars.GAP) and not advisor_votes.contradicts(found, 0.25)


def test_votes_say_nothing_about_agent_jobs_or_models_they_do_not_rate():
    v = ratings(1000, 1000)
    assert advisor_votes.against(v, "open/small-8b", "m", "writing", agent=True) is None
    assert advisor_votes.against(v, "open/unknown", "m", "writing", agent=False) is None
    assert advisor_votes.category("summarization", agent=False) == "overall"


def test_when_votes_agree_the_benchmark_pass_stands(monkeypatch):
    w = writing(monkeypatch, ratings(1395, 1390))
    assert w["tasks"] == {"writing": "open/small-8b"} and not w.get("deciding")


def test_when_votes_clearly_disagree_a_test_on_your_own_requests_decides(monkeypatch):
    w = writing(monkeypatch, ratings(1250, 1200))
    assert w["verdict"] == "measure first" and not w["tasks"]
    item = w["deciding"][0]
    assert item["conflict"] and item["model"] == "open/big-100b"   # of the two the votes reject, the closer on benchmarks
    assert item["test"]["command"].startswith("onism check-quality LOGS --candidate")
    assert any("Public evidence disagrees" in r for r in w["reasons"])


def test_only_the_model_the_votes_contradict_is_set_aside(monkeypatch):
    w = writing(monkeypatch, ratings(1395, 1250))   # the smaller model loses the votes, the bigger one holds its own
    assert w["tasks"] == {"writing": "open/big-100b"}


def test_votes_never_block_agent_work(monkeypatch):
    monkeypatch.setattr(advisor_votes, "load", lambda path=None: ({"overall": {"m": rating(1600), "open/small-8b": rating(900),
                                                                               "open/big-100b": rating(900)}}, None))
    w = D.decide(*_agent())["workflows"][0]
    assert w["owned_candidate"] == "open/small-8b"


def _agent():
    calls = build_session()
    return calls, ["s"] * len(calls), rows_for(calls), SNAPSHOT, table({"open/small-8b": .72}), {}, 30, {"agent: build and run": dict(cost=300.)}


def test_onism_next_says_the_evidence_disagrees(monkeypatch):
    w = writing(monkeypatch, ratings(1250, 1200))
    report = dict(answer="x", own_or_frontier=dict(workflows=[dict(w, workflow="conversation and writing")]))
    text = "\n".join(advisor_next.lines(report))
    assert "Public evidence disagrees" in text and "Missing on public tests" not in text


def test_everyday_chat_is_not_judged_by_summary_faithfulness():
    assert advisor_bars.JUDGED["conversation and writing"]["families"] == ("instruction_following",)


@pytest.mark.parametrize("name, expected", [
    ("GPT-6.3 Astra (Max)", ("gpt-6-3-astra", "max")),
    ("Qwen3.8-27B", ("qwen3-8-27b", "")),
    ("GPT-4o (2024-08-06)", ("gpt-4o-2024-08-06", "")),
    ("DeepSeek-V4-Pro (High, 20260813)", ("deepseek-v4-pro-20260813", "high")),
    ("Lab Pro 4.5 (High, 32K, 20251101)", (None, None)),   # a parenthesis it cannot read is never guessed
])
def test_arena_names_are_matched_exactly(name, expected):
    assert V.key(name) == expected


def test_the_builder_keeps_one_row_per_model_and_category(tmp_path):
    rows = [dict(model_name=n, rating=r, rating_lower=r - 5, rating_upper=r + 5, vote_count=v, category="overall",
                 leaderboard_publish_date="2026-12-15")
            for n, r, v in (("Open Small 8B", 1300, 4000), ("Open Small 8B (High)", 1320, 9000), ("Closed Pro", 1450, 9000),
                            ("Closed Pro (Max)", 1460, 100), ("Unknown Model", 1200, 9000), ("Open Big 100B", 1350, 50))]
    saved = tmp_path / "arena.json"
    saved.write_text(json.dumps(dict(config="text_style_control", revision="abc", rows=rows)))
    catalog = dict(hosted=[dict(id="lab/closed-pro"), dict(id="open/open-small-8b"), dict(id="open/open-big-100b")], open_weights=[])
    doc = V.build(saved, catalog, "2026-12-18")
    got = doc["ratings"]["overall"]
    assert set(got) == {"lab/closed-pro", "open/open-small-8b"}   # unknown name unmatched, 50 votes too few
    assert got["open/open-small-8b"]["rating"] == 1300 and "setting" not in got["open/open-small-8b"]   # the plain row wins
    c = doc["matching"]["per_category"]["overall"]
    assert (c["unmatched_names"], c["few_votes"], c["variants_not_kept"]) == (1, 2, 1)   # 100 and 50 votes are too few


def test_the_bundled_votes_load_and_name_catalog_models():
    votes, source = advisor_votes.load()
    assert source["license"] == "CC BY 4.0" and len(votes["overall"]) >= 50
    assert all(not m.startswith("catalog#") for m in votes["overall"])   # hashed ids resolve against the bundled catalog
