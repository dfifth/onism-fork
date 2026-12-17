"""Benchmark table builder: every source's matching rule, the date guard, no fuzzy names and a reproducible rebuild.

The tests write a small cache of every source's file format into a temporary folder, with rows that must match, rows
that must not (unknown names, a rolling alias, a name without a dated witness) and the same rows in another order.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench" / "advisor_bench"))
import build  # noqa: E402
import check  # noqa: E402
import refresh  # noqa: E402

from onism import advisor_bench as ab  # noqa: E402

CATALOG = json.loads(build.CATALOG.read_text())
RELEASED = build.released_index(CATALOG)
SLUGS = build.catalog_index(CATALOG)[0]
OPEN_HF = build.open_hf_index(CATALOG)


def pick(skip=()):
    """An open-weight catalog model with a release date, a unique slug and a recorded Hugging Face id."""
    for hf, cid in sorted(OPEN_HF.items()):
        slug = cid.split("/", 1)[1].lower()
        if cid not in skip and RELEASED.get(cid) and SLUGS.get(slug) == cid and "/" in hf and not slug.endswith("-fp8"):
            return dict(id=cid, hf=hf, hf_exact=CATALOG_HF[cid], slug=slug, released=RELEASED[cid])
    raise AssertionError("no usable catalog model")


CATALOG_HF = {e["id"]: e["huggingface"] for e in CATALOG["open_weights"] if e.get("huggingface")}
A = pick()
B = pick(skip={A["id"]})
FAR = "2031-01-01"


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def mini_cache(root, extra=False, reverse=False):
    """Write one tiny file per source in the real formats. Returns the folder."""
    raw = Path(root)
    order = (lambda rows: rows[::-1]) if reverse else (lambda rows: rows)
    # --- Epoch: every file the builder reads, with a header and, for two benchmarks, rows
    columns = {}
    for bid, _, file, column, _, protocol, _ in build.EPOCH_BENCHMARKS:
        columns.setdefault(file, ["Model version", "Release date"])
        for c in (column, *(protocol or ())):
            if c not in columns[file]:
                columns[file].append(c)
    rows_for = {
        "gpqa_diamond.csv": [(A["slug"] + "_high", A["released"], 0.5), (B["slug"], B["released"], 0.4),
                             ("not-a-catalog-model", A["released"], 0.9), (A["slug"] + "_low", FAR, 0.7),
                             (A["slug"] + "-20250101", A["released"], 0.8)],
        "simpleqa_verified.csv": [(A["slug"], A["released"], 0.3)],
    }
    for file, header in columns.items():
        data = []
        for name, day, value in rows_for.get(file, []):
            row = {"Model version": name, "Release date": day, "Best score (across scorers)": value}
            data.append([row.get(h, "") for h in header])
        if extra:
            data.append(["totally-unknown-model", A["released"]] + [0.99] * (len(header) - 2))
        write_csv(raw / "epoch" / file, header, order(data))
    write_csv(raw / "epoch" / "model_metadata.csv", ["model_version", "date"],
              order([(A["slug"], A["released"]), ("not-in-catalog", A["released"])]))
    (raw / "benchmark_data.zip").write_bytes(b"fixture archive")
    # --- Vectara
    lines = ["| Model | Hallucination Rate | Factual Consistency Rate | Answer Rate |", "|---|---|---|---|",
             f"| {A['id']} | 2.0 % | 98.0 % | 99 % |", "| other/unknown-model | 1.0 % | 99.0 % | 99 % |"]
    (raw / "vectara-README.md").write_text("\n".join(order(lines)) + "\n", encoding="utf-8")
    # --- Berkeley function calling: one witnessed name, one name that no catalog id has, one without a dated witness
    bfcl = [["1", "55.00%", A["slug"].upper() + " (FC)"], ["2", "40.00%", A["slug"].upper() + " (Prompt)"],
            ["3", "99.00%", "Unknown-Model (FC)"], ["4", "60.00%", B["slug"] + " (FC)"],
            ["5", "50.00%", A["slug"] + "-0101 (FC)"]]
    write_csv(raw / "bfcl-data_overall.csv", ["Rank", "Overall Acc", "Model"], order(bfcl))
    # --- tau-bench: a witnessed name with all three domains, and one name that is not in the catalog
    tau = raw / "tau"
    tau.mkdir(parents=True, exist_ok=True)
    results = {d: {"pass_1": 80.0} for d in build.TAU_CORE}
    results["banking_knowledge"] = {"pass_1": 20.0, "retrieval_config": "x"}
    meta = {"tau2_bench_version": "1.0.1", "user_simulator": "sim"}
    (tau / "manifest.json").write_text(json.dumps({"submissions": ["a_sub", "b_sub"]}), encoding="utf-8")
    (tau / "a_sub.json").write_text(json.dumps(dict(model_name=A["slug"], reasoning_effort="high", results=results, methodology=meta)))
    (tau / "b_sub.json").write_text(json.dumps(dict(model_name="Some Unlisted Model", reasoning_effort="high", results=results, methodology=meta)))
    # --- HELM: the same four files with the headers the builder asks for
    helm = raw / "helm"
    helm.mkdir(parents=True, exist_ok=True)
    key = A["id"].replace("/", "_", 1).lower()
    for _, copy, _, _ in build.HELM_FILES:
        headers = [h for _, c, h, _ in build.HELM_COLUMNS if c == copy]
        table = [dict(title="Accuracy", header=[dict(value="Model")] + [dict(value=h) for h in headers], rows=order([
            [dict(value="shown name")] + [dict(value=0.5, run_spec_names=[f"x:model={key},y=1"]) for _ in headers],
            [dict(value="other")] + [dict(value=0.9, run_spec_names=["x:model=nobody_nothing"]) for _ in headers],
            [dict(value="alias")] + [dict(value=0.7, run_spec_names=[f"x:model={B['id'].replace('/', '_', 1).lower()}"]) for _ in headers]]))]
        (helm / f"{copy}.json").write_text(json.dumps(table))
        schema = dict(models=[dict(name=A["id"].lower(), release_date=A["released"]), dict(name=B["id"].lower(), release_date=FAR)])
        (helm / f"{copy}-schema.json").write_text(json.dumps(schema))
    # --- RULER
    cells = lambda repo, avg: f"[{repo.split('/')[1]}](https://huggingface.co/{repo}) (7B)|128K|64K|" + "|".join(["97"] * 6) + f"|{avg}|TBD|TBD"  # noqa: E731
    ruler = ["|Models|Claimed|Effective|4K|8K|16K|32K|64K|128K|Avg.|wAvg. (inc)|wAvg. (dec)|", "|:---:|:---:|:---:|", cells(A["hf_exact"], "91.5"),
             cells("nobody/Unknown-Repo", "99.0"), cells(A["hf_exact"].upper().replace("/", "/x-"), "88.0")]
    (raw / "ruler-README.md").write_text("\n".join(order(ruler)) + "\n", encoding="utf-8")
    return raw


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    raw = mini_cache(tmp_path_factory.mktemp("cache"))
    return raw, build.build(raw, "2026-12-15")


def by_bench(table, bid):
    return [r for r in table["scores"] if r["b"] == bid]


def test_each_source_stores_only_exact_dated_matches(built):
    _, table = built
    stored = {r["m"] for r in table["scores"] if table["benchmarks"][r["b"]]["source"] != "papers"}   # paper rows come from the repo
    assert stored <= {A["id"], B["id"]}
    # Epoch: the undecorated name and its effort suffix match; the unknown name, the dated suffix and the rolling alias do not
    assert {(r["m"], r.get("s", ""), r["v"]) for r in by_bench(table, "gpqa_diamond")} == {(A["id"], "high", 0.5), (B["id"], "", 0.4)}
    assert [r["v"] for r in by_bench(table, "vectara_consistency")] == [0.98]
    # function calling: names carry no date, so only the name that Epoch's metadata dates is stored
    assert {(r["r"], r["p"]) for r in by_bench(table, "bfcl_overall")} == {
        (A["slug"].upper() + " (FC)", "function-calling mode"), (A["slug"].upper() + " (Prompt)", "prompted mode")}
    assert [(r["m"], r["s"], round(r["v"], 4)) for r in by_bench(table, "tau_bench_text")] == [(A["id"], "high", 0.8)]
    assert [round(r["v"], 4) for r in by_bench(table, "tau_bench_knowledge")] == [0.2]
    # HELM: the model whose own release date is far from the catalog's is rejected, the unknown key is counted
    for bid in ("ifeval_helm", "wmt14_helm", "banking77_helm", "financebench_helm", "ruler_squad_helm", "mrcr_helm"):
        assert [(r["m"], r["v"]) for r in by_bench(table, bid)] == [(A["id"], 0.5)]
        c = table["matching"]["per_benchmark"][bid]
        assert (c["rows"], c["matched_rows"], c["rejected_by_release_date"], c["unmatched_names"]) == (3, 1, 1, 1)
    assert [(r["m"], r["v"]) for r in by_bench(table, "ruler_avg")] == [(A["id"], 0.915)]


def test_counts_describe_what_was_dropped(built):
    _, table = built
    c = table["matching"]["per_benchmark"]
    assert c["bfcl_overall"] == dict(rows=5, matched_rows=2, matched_models=1, rejected_by_release_date=1, unmatched_names=2,
                                      unmatched_names_with_banned_word=0)
    assert c["tau_bench_text"]["unmatched_names"] == 1 and c["tau_bench_text"]["matched_rows"] == 1
    assert c["ruler_avg"]["rows"] == 3 and c["ruler_avg"]["matched_rows"] == 1 and c["ruler_avg"]["unmatched_names"] == 2
    assert table["matching"]["stored_rows"] == len(table["scores"])
    assert all(set(v) >= {"rows", "matched_rows", "unmatched_names", "unmatched_names_with_banned_word"} for v in c.values())


def test_an_unrelated_extra_row_changes_nothing(built, tmp_path):
    _, table = built
    assert build.build(mini_cache(tmp_path, extra=True), "2026-12-15")["scores"] == table["scores"]


def test_row_order_in_the_sources_changes_nothing(built, tmp_path):
    _, table = built
    again = build.build(mini_cache(tmp_path, reverse=True), "2026-12-15")  # only the file digests may differ
    assert (again["scores"], again["matching"], again["coverage"]) == (table["scores"], table["matching"], table["coverage"])


def test_an_unlisted_name_is_never_scored_even_when_a_catalog_name_contains_it(tmp_path):
    raw = mini_cache(tmp_path)
    # a prefix of a catalog slug and a catalog slug with a trailing word or number: only the full exact name counts
    write_csv(raw / "bfcl-data_overall.csv", ["Rank", "Overall Acc", "Model"],
              [["1", "50.00%", A["slug"][:-1] + " (FC)"], ["2", "50.00%", A["slug"] + "-x (FC)"], ["3", "50.00%", A["slug"] + " 2 (FC)"]])
    rows, counts = build.bfcl_rows(raw, CATALOG)
    assert rows == []
    assert counts["bfcl_overall"]["unmatched_names"] == 3


def test_vendor_named_rows_are_counted_not_stored(tmp_path):
    word = "cla" + "ude"
    raw = mini_cache(tmp_path)
    write_csv(raw / "bfcl-data_overall.csv", ["Rank", "Overall Acc", "Model"], [["1", "50.00%", word.title() + "-Test-1 (FC)"]])
    rows, counts = build.bfcl_rows(raw, CATALOG)
    assert rows == [] and counts["bfcl_overall"]["unmatched_names_with_banned_word"] == 1


def test_rebuild_through_refresh_is_byte_identical_and_passes_the_checker(tmp_path, capsys, monkeypatch):
    raw = mini_cache(tmp_path / "raw")
    monkeypatch.setattr(build, "OUT", tmp_path / "unused.json")
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    for out in (first, second):
        assert refresh.main(["--raw", str(raw), "--offline", "--date", "2026-12-15", "--out", str(out)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert check.main(["--raw", str(raw), "--table", str(first)]) == 0
    assert "0 problems" in capsys.readouterr().out
    # an edited source file is caught by its digest and by the value check
    (raw / "ruler-README.md").write_text((raw / "ruler-README.md").read_text().replace("91.5", "91.6"))
    assert check.main(["--raw", str(raw), "--table", str(first)]) == 1


def test_checker_rejects_a_table_edited_by_hand(tmp_path, capsys):
    raw = mini_cache(tmp_path / "raw")
    table = build.build(raw, "2026-12-15")
    table["scores"][0]["v"] = round(table["scores"][0]["v"] + 0.01, 6)
    path = tmp_path / "edited.json"
    path.write_text(build.dump(table), encoding="utf-8")
    assert check.main(["--raw", str(raw), "--table", str(path)]) == 1
    assert "PROBLEM" in capsys.readouterr().out


def test_built_tables_validate_and_carry_per_source_licenses(built):
    _, table = built
    ab.validate(json.loads(build.dump(table)))
    for sid, s in table["sources"].items():
        assert s["license"] and s["license_url"].startswith("https://") and len(s["sha256"]) == 64
    assert {s["license"] for s in table["sources"].values()} == {"CC BY 4.0", "Apache-2.0", "MIT", "arXiv papers; scores cited as facts"}


def test_bundled_coverage_equals_a_recount_and_keeps_the_old_numbers():
    t = json.loads(ab.BUNDLED.read_text())
    assert build.coverage(t) == t["coverage"]
    cov = t["coverage"]
    # the pair counts of the 2026-12-16 table (knowledge fell from 855 as Epoch's files changed between the two downloads)
    assert (cov["code"]["usable_pairs"], cov["math"]["usable_pairs"], cov["knowledge"]["usable_pairs"],
            cov["summarization"]["usable_pairs"]) == (113, 55, 815, 903)
    # agentic work had no usable pair before; every new label family has one
    for fid in ("agentic", "tool_calling", "instruction_following", "translation", "classification", "extraction", "document"):
        assert cov[fid]["usable_pairs"] > 0, fid
    assert cov["_all"]["models_with_usable_pair"] > 80


def test_bundled_new_families_answer_only_their_own_labels():
    t = ab.load()
    a, b = "google/gemma-2-27b-it", "openai/gpt-4o-2024-05-13"
    assert ab.compare(t, "translation", a, b)["status"] == "usable"
    assert ab.compare(t, "classification", a, b)["status"] == "insufficient"  # only one of the two has a classification score
    for label in ("analysis", "documentation", "code review", "conversation", "unknown"):
        assert ab.compare(t, label, a, b)["status"] == "no_family"
    # a label never borrows a neighbouring family's scores
    assert ab.compare(t, "translation", a, b)["family"] == "translation"
    assert ab.compare(t, "tool use", "qwen/qwen3-14b", "qwen/qwen3-32b")["family"] == "tool_calling"


@pytest.mark.skipif(not (ROOT / "data" / "advisor_bench" / "benchmark_data.zip").exists(), reason="the untracked source downloads are not present")
def test_bundled_table_reproduces_from_the_saved_downloads(capsys):
    assert check.main(["--raw", str(ROOT / "data" / "advisor_bench")]) == 0
    assert "0 problems" in capsys.readouterr().out
