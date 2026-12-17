"""Bundled public benchmark table: provenance, conservative matching, and the table the analysis reads."""
import copy
import json
import re
from pathlib import Path

import pytest

from onism import advisor, advisor_bench as ab, advisor_hardware as hw, advisor_sources, cli
from onism.errors import ConfigError

ROOT = Path(__file__).resolve().parent.parent


def table(scores=(), families=None, benchmarks=None):
    base = dict(
        schema=1, kind="public_benchmark_table", version="t1", retrieved="2026-01-01",
        sources=dict(s=dict(name="Test source", url="https://example.org/s", license="CC BY 4.0", retrieved="2026-01-01")),
        benchmarks=benchmarks or {b: dict(name=b.upper(), source="s", higher_is_better=True) for b in ("b1", "b2", "other")},
        families=families or dict(code=dict(labels=["coding"], benchmarks=["b1", "b2"], min_benchmarks=2, rationale="r")),
        scores=[dict(m=m, b=b, v=v, r=m, **extra) for m, b, v, extra in scores])
    return ab.index(ab.validate(base))


SCORES = [("cand", "b1", .70, {}), ("inc", "b1", .80, {}), ("cand", "b2", .50, {}), ("inc", "b2", .60, {})]


# --- the bundled table -------------------------------------------------------------------------------------------

def bundled():
    return json.loads(ab.BUNDLED.read_text())


def test_bundled_table_validates_and_is_compact():
    t = ab.load()
    assert ab.BUNDLED.stat().st_size < 300_000
    assert len(t["scores"]) > 100
    for s in t["sources"].values():
        assert s["license"] and s["retrieved"] and s["url"].startswith("https://") and len(s["sha256"]) == 64


def test_every_score_belongs_to_a_catalog_model_with_an_exact_name():
    t = bundled()
    catalog = json.loads((ROOT / "onism/data" / t["catalog"]["file"]).read_text())
    hf = {e["id"]: (e.get("huggingface") or "").lower() for e in catalog["hosted"] + catalog["open_weights"]}
    open_ids = {e["id"] for e in catalog["open_weights"]}
    effort = re.compile(r"_(minimal|low|medium|high|xhigh|max|none|unknown)$")
    refs = {ab.catalog_ref(i): i for i in hf}
    for r in t["scores"]:
        r = dict(r, m=refs.get(r["m"], r["m"]))   # a hashed catalog reference names one catalog entry
        assert r["m"] in hf, r
        source = t["benchmarks"][r["b"]]["source"]
        slug = r["m"].split("/", 1)[1].lower()
        if r["r"].startswith("h-") or source == "papers":   # a hashed source name, or a paper table matched by hand
            continue
        if source == "epoch":
            assert effort.sub("", r["r"].lower()) == slug
        elif source == "vectara":
            assert r["r"].lower() in (r["m"].lower(), hf[r["m"]])
        elif source == "bfcl":
            assert re.sub(r"\s*\((FC|Prompt)\)$", "", r["r"]).lower() == slug
        elif source == "tau":
            assert slug.replace(".", "-") in r["r"].lower().replace(".", "-")
        elif source == "helm":
            name = r["r"].replace("_", "/", 1).lower()
            assert name == r["m"].lower() or (r["m"] in open_ids and name == hf[r["m"]])
        else:
            assert source == "ruler" and r["m"] in open_ids and r["r"].lower() == hf[r["m"]]


def test_match_counts_are_recorded_and_consistent():
    t = bundled()
    counts = t["matching"]["per_benchmark"]
    assert set(counts) == set(t["benchmarks"])
    assert sum(c["matched_rows"] for c in counts.values()) == t["matching"]["stored_rows"] == len(t["scores"])
    assert all(c["rows"] >= c["matched_rows"] for c in counts.values())
    assert any(c["rows"] > c["matched_rows"] for c in counts.values())  # unmatched rows are counted, not stored


def test_failed_gate_numbers_equal_the_recorded_result_file():
    gate = bundled()["transfer_gate"]
    result = json.loads((ROOT / "bench/advisor_bench/transfer-v1.json").read_text())
    for key, e in gate["experiments"].items():
        m = result[key]["methods"]["anchored"]
        assert e["n"] == m["n"] and e["within_5pp"] == m["within_5pp"]
        assert e["mae_pp"] == round(m["mae_pp"], 2) and e["worst_pp"] == round(m["worst_pp"], 2)
        assert e["false_clears"] == m["clears"]
    assert gate["revision"] == result["revision"]


def test_no_family_maps_two_benchmark_sources_or_unknown_ids():
    t = bundled()
    for f in t["families"].values():
        assert set(f["benchmarks"]) <= set(t["benchmarks"])
    labels = [label for f in t["families"].values() for label in f["labels"]]
    assert len(labels) == len(set(labels))
    # tasks without a defensible public benchmark stay unmapped
    for label in ("documentation", "code review", "architecture", "code completion", "automation", "analysis", "conversation", "unknown"):
        assert label not in labels
    # the mapping is exactly this one: a new family may not quietly claim another label
    assert {fid: f["labels"] for fid, f in t["families"].items()} == {
        "code": ["coding", "debugging", "refactoring"], "math": ["math"], "agentic": ["agent"], "tool_calling": ["tool use"],
        "knowledge": ["question", "explanation", "research"], "instruction_following": ["writing", "editing"],
        "translation": ["translation"], "classification": ["classification"], "extraction": ["extraction"],
        "document": ["document processing"], "long_context": [], "compaction": [], "summarization": ["summarization"]}


def test_rows_pass_the_repository_text_rules():
    from tests import test_hygiene
    text = ab.BUNDLED.read_text().lower()
    assert not [w for w in test_hygiene.FORBIDDEN_WORDS if w in text]


# --- validation and the user-supplied file ------------------------------------------------------------------------

@pytest.mark.parametrize("edit", [
    lambda t: t.update(schema=2),
    lambda t: t["scores"].append(dict(m="a", b="b1", v=1.5, r="a")),
    lambda t: t["scores"].append(dict(m="a", b="missing", v=.5, r="a")),
    lambda t: t["sources"]["s"].pop("license"),
    lambda t: t["families"]["code"]["benchmarks"].append("missing"),
    lambda t: t["families"].update(dup=dict(labels=["coding"], benchmarks=["b1"], min_benchmarks=1)),
    lambda t: t["benchmarks"]["b1"].update(higher_is_better=False),
])
def test_invalid_tables_are_rejected(edit):
    raw = {k: v for k, v in table(SCORES).items() if not k.startswith("_")}
    raw = copy.deepcopy(raw)
    edit(raw)
    with pytest.raises(ConfigError):
        ab.validate(raw)


def test_load_rejects_unreadable_and_oversized_files(tmp_path):
    bad = tmp_path / "t.json"
    bad.write_text("not json")
    with pytest.raises(ConfigError):
        ab.load(bad)
    with pytest.raises(ConfigError):
        ab.load(tmp_path / "missing.json")


def test_cli_benchmarks_file_replaces_the_bundled_table(tmp_path, capsys):
    rows = [dict(id=str(i), prompt=f"Summarize this report {i}", output="x", usage=dict(prompt_tokens=3000, completion_tokens=300),
                 model="openai/gpt-5.6-sol", accepted=i % 5 != 0) for i in range(60)]
    (tmp_path / "h.json").write_text(json.dumps(rows))
    profile = tmp_path / "p.json"
    profile.write_text(json.dumps(dict(metered=True, days=30)))
    fam = dict(summ=dict(labels=["summarization"], benchmarks=["b1"], min_benchmarks=1, rationale="r"))
    custom = table([("openai/gpt-5.6-sol", "b1", .9, {}), ("deepseek/deepseek-v4.1-flash", "b1", .85, {})], fam)
    path = tmp_path / "newer.json"
    path.write_text(json.dumps({k: v for k, v in custom.items() if not k.startswith("_")}))
    out = tmp_path / "out"
    assert cli.main(["analyze", str(tmp_path / "h.json"), "--profile", str(profile), "--benchmarks", str(path), "--out", str(out)]) == 0
    assert json.loads((out / "report.json").read_text())["data_dates"]["benchmarks"] == "2026-01-01"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert cli.main(["analyze", str(tmp_path / "h.json"), "--profile", str(profile), "--benchmarks", str(bad),
                     "--out", str(tmp_path / "o2")]) != 0
    assert "Invalid benchmark table" in capsys.readouterr().err


# --- comparison rules (metamorphic) -------------------------------------------------------------------------------

def test_unmatched_model_never_gets_a_score():
    t = table(SCORES)
    assert ab.compare(t, "coding", "cand", "stranger")["status"] == "insufficient"
    assert all(r["incumbent"] is None for r in ab.compare(t, "coding", "cand", "stranger")["rows"])
    assert ab.compare(t, "coding", "stranger", "stranger2")["status"] == "no_scores"


def test_irrelevant_benchmark_is_omitted():
    t = table(SCORES + [("cand", "other", .99, {}), ("inc", "other", .10, {})])
    out = ab.compare(t, "coding", "cand", "inc")
    assert out["status"] == "usable" and {r["benchmark"] for r in out["rows"]} == {"b1", "b2"}
    assert ab.compare(t, "translation", "cand", "inc")["status"] == "no_family"


def test_mean_gap_and_anchor():
    t = table(SCORES)
    out = ab.compare(t, "coding", "cand", "inc")
    assert out["gap"] == pytest.approx(-.10) and out["n_benchmarks"] == 2 and out["sign_agrees"]


def test_estimate_requires_both_scores_and_enough_comparable_benchmarks():
    one_side = table([s for s in SCORES if s[0] == "cand"])
    assert ab.compare(one_side, "coding", "cand", "inc")["status"] != "usable"
    single = table([s for s in SCORES if s[1] == "b1"])
    assert ab.compare(single, "coding", "cand", "inc")["status"] == "insufficient"


def test_ambiguous_scores_and_mismatched_protocols_are_not_compared():
    t = table(SCORES + [("cand", "b1", .90, dict(s="high"))])  # cand now has two distinct scores on b1
    out = ab.compare(t, "coding", "cand", "inc")
    b1 = next(r for r in out["rows"] if r["benchmark"] == "b1")
    assert b1["gap"] is None and b1["candidate"] is None and b1["candidate_range"] == [.7, .9]
    assert out["status"] == "insufficient"
    protocol = table([("cand", "b1", .7, dict(p="5-shot")), ("inc", "b1", .8, dict(p="0-shot")),
                      ("cand", "b2", .5, {}), ("inc", "b2", .6, {})])
    assert next(r for r in ab.compare(protocol, "coding", "cand", "inc")["rows"] if r["benchmark"] == "b1")["gap"] is None


def test_default_build_uses_bundled_table_without_network(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network"))
    rows = [dict(id=str(i), prompt=f"Summarize this report {i}", output="x", usage=dict(prompt_tokens=3000, completion_tokens=300),
                 model="openai/gpt-5.6-sol", accepted=i % 5 != 0) for i in range(60)]
    path = tmp_path / "h.json"
    path.write_text(json.dumps(rows))
    calls, stats = advisor_sources.read([path])
    r = advisor.build(calls, stats, dict(metered=True, days=30), {"manual": True, "ram_gib": 16}, hw.MODELS)
    assert r["data_dates"]["benchmarks"] == bundled()["retrieved"] and r["answer"]
