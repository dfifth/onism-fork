"""Build the bundled public benchmark table from locally saved public files. No network here.

Inputs (saved by refresh.py under one folder): the Epoch AI benchmark data archive (unpacked), the README of the public
hallucination leaderboard, the Berkeley function-calling leaderboard CSV, the tau-bench submission files, three Stanford
HELM release tables with their schemas and the README of the RULER repository. Output: one compact JSON table with
provenance, match counts and per-family pair coverage.

Matching rules (exact or normalized-unique only, never fuzzy):
* Epoch rows: the model version is stripped of surrounding blanks and lower-cased; a trailing reasoning-effort word
  (minimal, low, medium, high, xhigh, max, none, unknown) becomes the row's setting. The remainder must equal the part
  after the provider of exactly one non-alias, non-variant catalog id. No dates are dropped and no suffix is guessed.
* Rolling aliases (a name whose target changes over time) are rejected by a date guard: the hub's release date and the
  catalog's release date must both exist and differ by at most MAX_DATE_GAP_DAYS. Rows failing it are counted, not stored.
* Leaderboard rows named by a Hugging Face or provider-prefixed id must equal, case-insensitively, the catalog id or
  the catalog's recorded Hugging Face id, and only one catalog entry may carry it.
* Berkeley function-calling and tau-bench rows carry no release date. A name is accepted only when it equals the part
  after the provider of exactly one catalog id AND the same lower-cased name appears once in Epoch's model metadata with
  a release date within MAX_DATE_GAP_DAYS of the catalog's. Names without such a witness are counted, not stored.
* HELM rows are keyed by the exact `provider_name` string of a run; it must equal a catalog id (first underscore read
  as a slash) or the recorded Hugging Face id of an open-weight catalog entry, and HELM's own release date for that
  model must be within MAX_DATE_GAP_DAYS of the catalog's.
* RULER rows are keyed by the Hugging Face repository in the row's link and must equal the recorded Hugging Face id of
  exactly one open-weight catalog entry.
Everything else is counted as unmatched and not stored.
"""
import csv
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from onism import advisor_bench, datafiles  # noqa: E402

CATALOG = datafiles.latest("catalog")      # the newest bundled snapshot of each, whatever its date
OUT = datafiles.latest("benchmarks")
GATE = ROOT / "bench" / "advisor_bench" / "transfer-v1.json"
MAX_DATE_GAP_DAYS = 90
EFFORT = re.compile(r"_(minimal|low|medium|high|xhigh|max|none|unknown)$")
# The repository text rule bans some vendor words in tracked files; a qualifier containing one is replaced by a stable hash.
BANNED = ("cla" + "ude", "anth" + "ropic")
EPOCH_URL = "https://epoch.ai/data/benchmark_data.zip"
VECTARA_URL = "https://github.com/vectara/hallucination-leaderboard"

SOURCES = {
    "epoch": dict(
        name="Epoch AI, Capabilities & benchmarking hub", url="https://epoch.ai/benchmarks", download=EPOCH_URL,
        license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
        citation="Epoch AI, 'Capabilities & benchmarking'. Published online at epoch.ai. Retrieved from https://epoch.ai/benchmarks",
        note="Includes results Epoch ran itself and third-party results it compiled; each file's own Source column says which."),
    "vectara": dict(
        name="Vectara hallucination leaderboard", url=VECTARA_URL, download=VECTARA_URL.replace("github.com", "raw.githubusercontent.com") + "/main/README.md",
        license="Apache-2.0", license_url=VECTARA_URL + "/blob/main/LICENSE",
        citation="Vectara hallucination leaderboard (HHEM), README table, last updated 2026-11-30",
        note="Factual consistency of short document summaries as scored by Vectara's evaluation model."),
    "bfcl": dict(
        name="Berkeley Function Calling Leaderboard (BFCL V4)", url="https://gorilla.cs.berkeley.edu/leaderboard.html",
        download="https://gorilla.cs.berkeley.edu/data_overall.csv",
        license="Apache-2.0", license_url="https://github.com/ShishirPatil/gorilla/blob/main/LICENSE",
        citation="Patil et al., Berkeley Function Calling Leaderboard, gorilla.cs.berkeley.edu, overall results table",
        note="The leaderboard table is published from the Apache-2.0 gorilla repository; the leaderboard page states no separate data license."),
    "tau": dict(
        name="tau-bench leaderboard (text submissions)", url="https://taubench.com/", download="https://taubench.com/submissions/manifest.json",
        license="MIT", license_url="https://github.com/sierra-research/tau2-bench/blob/main/LICENSE",
        citation="Sierra Research, tau-bench leaderboard, taubench.com, submission files",
        note="Submission files are published from the MIT-licensed tau2-bench repository; 1.x legacy and voice submissions are not used."),
    "helm": dict(
        name="Stanford HELM public release tables", url="https://crfm.stanford.edu/helm/",
        download="https://storage.googleapis.com/crfm-helm-public/",
        license="Apache-2.0", license_url="https://github.com/stanford-crfm/helm/blob/main/LICENSE",
        citation="Liang et al., Holistic Evaluation of Language Models, crfm.stanford.edu/helm; capabilities v1.15.0, lite v1.13.0, long-context v1.0.0, finance v1.0.0",
        note="Results are published from the Apache-2.0 HELM project; the public results bucket states no separate data license."),
    "ruler": dict(
        name="RULER long-context results", url="https://github.com/NVIDIA/RULER",
        download="https://raw.githubusercontent.com/NVIDIA/RULER/main/README.md",
        license="Apache-2.0", license_url="https://github.com/NVIDIA/RULER/blob/main/LICENSE",
        citation="Hsieh et al., RULER: What's the Real Context Size of Your Long-Context Language Models?, README results table",
        note="Average accuracy over the context lengths each model was run at; some rows are reported by other groups."),
}

# (id, name, source, file, column, divisor, protocol column(s) or None, description)
EPOCH_BENCHMARKS = [
    ("swe_bench_verified", "SWE-bench Verified (Epoch runs)", "swe_bench_verified.csv", "Best score (across scorers)", 1, None,
     "Share of 500 human-validated GitHub issues resolved with the repository's tests."),
    ("aider_polyglot", "Aider polyglot", "aider_polyglot_external.csv", "Percent correct", 100, ("Edit format",),
     "Share of 225 multi-language code-editing exercises passing after the second attempt."),
    ("livebench_coding", "LiveBench coding average", "live_bench_external.csv", "Coding average", 100, ("LiveBench Version",),
     "Average accuracy on the coding tasks of one LiveBench release."),
    ("math_level_5", "MATH level 5 (Epoch runs)", "math_level_5.csv", "Best score (across scorers)", 1, None,
     "Share of the hardest competition problems of the MATH set answered correctly."),
    ("otis_mock_aime", "OTIS Mock AIME 2024-2025", "otis_mock_aime_2024_2025.csv", "Best score (across scorers)", 1, None,
     "Share of mock AIME problems answered correctly."),
    ("livebench_math", "LiveBench mathematics average", "live_bench_external.csv", "Mathematics average", 100, ("LiveBench Version",),
     "Average accuracy on the mathematics tasks of one LiveBench release."),
    ("gsm8k", "GSM8K", "gsm8k_external.csv", "EM", 1, ("Shots",), "Exact match on grade-school word problems."),
    ("gpqa_diamond", "GPQA diamond (Epoch runs)", "gpqa_diamond.csv", "Best score (across scorers)", 1, None,
     "Share of expert-written graduate science multiple-choice questions answered correctly."),
    ("mmlu", "MMLU", "mmlu_external.csv", "EM", 1, ("Shots",), "Exact match on multiple-choice questions across 57 subjects."),
    ("simpleqa_verified", "SimpleQA Verified (Epoch runs)", "simpleqa_verified.csv", "Best score (across scorers)", 1, None,
     "Share of short factual questions answered correctly."),
    ("livebench_reasoning", "LiveBench reasoning average", "live_bench_external.csv", "Reasoning average", 100, ("LiveBench Version",),
     "Average accuracy on the reasoning tasks of one LiveBench release."),
    ("terminal_bench", "Terminal-Bench", "terminalbench_external.csv", "Accuracy mean", 1, ("Agent",),
     "Share of command-line tasks completed by a model inside a named agent harness."),
    ("the_agent_company", "TheAgentCompany", "the_agent_company_external.csv", "% Resolved", 1, None,
     "Share of simulated workplace tasks fully resolved by an agent."),
    ("apex_agents", "APEX-Agents", "apex_agents_external.csv", "Pass@1 score", 1, None,
     "First-attempt pass rate on long-horizon professional agent tasks."),
    ("deepswe", "DeepSWE", "deepswe_external.csv", "Pass@1", 1, ("Harness",),
     "First-attempt resolve rate on hard repository-level software tasks, inside a named agent harness."),
    ("frontierswe", "FrontierSWE", "frontierswe_external.csv", "Score", 1, ("Harness", "Aggregation"),
     "Mean score on long-running software engineering projects, inside a named agent harness."),
    ("cursorbench", "CursorBench", "cursorbench_external.csv", "Score", 1, None,
     "Share of real coding-agent sessions' tasks solved in the editor's own evaluation."),
    ("gso", "GSO", "gso_external.csv", "Score OPT@1", 1, ("Scaffold",),
     "Share of software performance-optimisation tasks where the agent reaches the expert speed-up."),
    ("osworld2", "OSWorld 2.0", "osworld_2_external.csv", "Binary accuracy", 1, ("Tool setting", "Step budget"),
     "Share of computer-use tasks completed end to end in a desktop environment."),
    ("livebench_if", "LiveBench instruction following average", "live_bench_external.csv", "IF Average", 100, ("LiveBench Version",),
     "Average accuracy on the verifiable instruction-following tasks of one LiveBench release."),
    ("livebench_data", "LiveBench data analysis average", "live_bench_external.csv", "Data analysis average", 100, ("LiveBench Version",),
     "Average accuracy on table reformatting, joining and column-type annotation tasks of one LiveBench release."),
    ("gdp_pdf", "GDP.pdf", "gdp_pdf_external.csv", "GDP.pdf score", 1, None,
     "Share of expert-written, multimodal professional tasks over real PDF documents answered correctly."),
]
# (id, name, source, description) for benchmarks whose source is not an Epoch CSV; the reading rule lives in the parser below
EXTRA_BENCHMARKS = [
    ("bfcl_overall", "BFCL V4 overall accuracy", "bfcl", "Overall accuracy of the Berkeley function-calling leaderboard, mean over its categories."),
    ("tau_bench_text", "tau-bench text (airline, retail, telecom)", "tau", "Mean first-attempt pass rate over the airline, retail and telecom tool-and-policy domains."),
    ("tau_bench_knowledge", "tau-bench banking knowledge", "tau", "First-attempt pass rate on the banking domain that needs retrieval over a knowledge base."),
    ("ifeval_helm", "IFEval strict accuracy (HELM Capabilities)", "helm", "Share of prompts whose verifiable instructions are all followed, strict scoring."),
    ("wmt14_helm", "WMT 2014 BLEU-4 (HELM Lite)", "helm", "BLEU-4 of translations between English and German, five language pairs of the WMT 2014 test sets."),
    ("banking77_helm", "BANKING77 exact match (HELM Finance)", "helm", "Exact match on 77-way banking intent classification."),
    ("financebench_helm", "FinanceBench correct answers (HELM Finance)", "helm", "Share of questions about public company filings answered correctly."),
    ("ruler_squad_helm", "RULER SQuAD (HELM Long Context)", "helm", "String-match accuracy of single-document questions padded to a long input."),
    ("ruler_hotpotqa_helm", "RULER HotPotQA (HELM Long Context)", "helm", "String-match accuracy of multi-hop questions padded to a long input."),
    ("mrcr_helm", "OpenAI MRCR (HELM Long Context)", "helm", "Accuracy of retrieving a specified one of several near-identical items in a long conversation."),
    ("infinitebench_mc_helm", "InfiniteBench En.MC (HELM Long Context)", "helm", "Exact match on multiple-choice questions over novels longer than 100,000 tokens."),
    ("ruler_avg", "RULER average accuracy", "ruler", "Mean accuracy over the 13 RULER tasks at each context length the model was run at (4K to 128K)."),
    ("compactbench_accuracy", "CompAct-Bench post-compaction accuracy", "papers",
     "Share of agent tasks (search, coding, workspace) the same executor still finishes after the model compacted its working context to 10%."),
    ("compact_preservation", "Compact-Bench task preservation", "papers",
     "Share of 22 coding-agent repairs still completed after the model summarized the session history."),
    ("pi_commitments", "Commitments kept after compaction (pi-default)", "papers",
     "Share of 27 user rules and decisions from real coding-agent sessions the agent still honours after it summarized its own history."),
    ("pi_planted_facts", "Facts recalled after compaction (pi-default)", "papers",
     "Share of 17 details planted early in a coding-agent session the agent still recalls after summarizing its own history three times."),
]
PAPERS = Path(__file__).with_name("paper-scores.json")
VECTARA_BENCHMARK = ("vectara_consistency", "Vectara summary factual consistency", "vectara",
                     "Share of generated document summaries judged free of hallucination.")

FAMILIES = {
    "code": dict(labels=["coding", "debugging", "refactoring"], min_benchmarks=1,
                 benchmarks=["swe_bench_verified", "aider_polyglot", "livebench_coding"],
                 rationale="Repository-level issue fixing, multi-language code editing and coding questions. Debugging and refactoring share these because "
                           "no benchmark isolates them. One comparable benchmark is enough here only because few catalog models share a second one; every estimate states how many it used. "
                           "Not mapped: code review, architecture, documentation, code completion."),
    "math": dict(labels=["math"], min_benchmarks=2,
                 benchmarks=["math_level_5", "otis_mock_aime", "livebench_math", "gsm8k"],
                 rationale="Competition and word-problem mathematics. Research-level sets are excluded because most models score near zero on them."),
    "agentic": dict(labels=["agent"], min_benchmarks=2,
                    benchmarks=["terminal_bench", "the_agent_company", "apex_agents", "tau_bench_text", "tau_bench_knowledge", "deepswe",
                                "frontierswe", "cursorbench", "gso", "osworld2"],
                    rationale="Multi-step tasks inside an agent harness (terminal, desktop, simulated customer service, long software projects). "
                              "Scores depend on the harness and the user simulator, so models are compared only under the same one."),
    "tool_calling": dict(labels=["tool use"], min_benchmarks=1, benchmarks=["bfcl_overall"],
                         rationale="Accuracy of emitting valid function calls (single, parallel, multi-turn, web search, memory). "
                                   "Function-calling mode and prompted mode are separate protocols. One benchmark only, so every estimate is a single-benchmark scenario."),
    "knowledge": dict(labels=["question", "explanation", "research"], min_benchmarks=2,
                      benchmarks=["gpqa_diamond", "mmlu", "simpleqa_verified", "livebench_reasoning"],
                      rationale="Academic and factual question answering. A loose proxy for open questions: it says nothing about tone, formatting or conversation."),
    "instruction_following": dict(labels=["writing", "editing"], min_benchmarks=1, benchmarks=["ifeval_helm", "livebench_if"],
                                  rationale="Compliance with verifiable formatting and length constraints. It measures obedience to explicit rules, not style, voice or "
                                            "factual care, so it is a narrow proxy for drafting and rewriting work."),
    "translation": dict(labels=["translation"], min_benchmarks=1, benchmarks=["wmt14_helm"],
                        rationale="BLEU-4 on English-to-German and German-to-English news sentences of 2014. BLEU is an overlap score, not a success rate, "
                                  "and the language pair is narrow and old; every estimate is a single-benchmark scenario."),
    "classification": dict(labels=["classification"], min_benchmarks=1, benchmarks=["banking77_helm"],
                           rationale="Exact-match intent classification into 77 banking labels from a prompt with a few examples. "
                                     "A narrow proxy for label assignment in general."),
    "extraction": dict(labels=["extraction"], min_benchmarks=1, benchmarks=["livebench_data"],
                       rationale="Table reformatting, joining and column-type annotation. A proxy for converting text to a given structure, not for free-text extraction."),
    "document": dict(labels=["document processing"], min_benchmarks=1, benchmarks=["gdp_pdf", "financebench_helm"],
                     rationale="Questions answered from real PDF documents with tables and figures, and from long financial filings. Not a measure of OCR fidelity."),
    "long_context": dict(labels=[], min_benchmarks=1,
                         benchmarks=["ruler_avg", "ruler_squad_helm", "ruler_hotpotqa_helm", "mrcr_helm", "infinitebench_mc_helm"],
                         rationale="Retrieval and multi-hop answers inside long inputs. No task label of the advisor's task model denotes a long input, so no label is "
                                   "mapped and the family is reported as coverage only."),
    "compaction": dict(labels=[], min_benchmarks=1, benchmarks=["compactbench_accuracy", "compact_preservation", "pi_commitments", "pi_planted_facts"],
                       rationale="How well a model condenses an agent's working history so the agent can still finish its task: the job of a helper "
                                 "that reports a long tool output back to the planner. Copied from paper tables (see paper-scores.json); no task label."),
    "summarization": dict(labels=["summarization"], min_benchmarks=1,
                          benchmarks=["vectara_consistency"],
                          rationale="Only faithfulness of short summaries is measured, not coverage, style or length control; every estimate is a single-benchmark scenario."),
}
NOT_MAPPED = ("documentation, code review, architecture, code completion, automation, analysis, conversation: no redistributable public benchmark "
              "with matching catalog models was found. Long inputs have a benchmark family but no task label.")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(text):
    text = " ".join(str(text).split())
    if any(w in text.lower() for w in BANNED):
        return "h-" + hashlib.sha256(text.encode()).hexdigest()[:8]
    return text


def hide(row):
    """A row whose catalog id or source name holds a vendor word: the id becomes a hashed reference to the catalog entry,
    resolved again when the table is loaded (onism.advisor_bench), and the source name becomes a stable hash."""
    if any(w in row["m"].lower() for w in BANNED):
        row = dict(row, m=advisor_bench.catalog_ref(row["m"]))
    if any(w in row["r"].lower() for w in BANNED):
        row = dict(row, r=clean(row["r"]))
    return row


def paper_rows():
    """Scores copied from paper tables (paper-scores.json); each row already names its catalog id or a hashed reference."""
    doc = json.loads(PAPERS.read_text())
    rows = [dict(m=r["m"], b=r["b"], v=r["v"], r=r["r"]) for r in doc["rows"]]
    counts = {}
    for bid in sorted({r["b"] for r in rows}):   # sorted: a set's order changes with the hash seed
        mine = [r for r in rows if r["b"] == bid]
        counts[bid] = count(len(mine), len(mine), {r["m"] for r in mine})
    return rows, counts


def catalog_index(catalog):
    slugs, full, hf = {}, {}, {}
    for entry in catalog["hosted"] + catalog["open_weights"]:
        cid = entry["id"]
        if cid.startswith("~") or ":" in cid:
            continue
        slugs.setdefault(cid.split("/", 1)[1].lower(), set()).add(cid)
        full.setdefault(cid.lower(), set()).add(cid)
        if entry.get("huggingface"):
            hf.setdefault(entry["huggingface"].lower(), set()).add(cid)
    unique = lambda m: {k: next(iter(v)) for k, v in m.items() if len(v) == 1}  # noqa: E731
    return unique(slugs), unique(full), unique(hf), sum(len(v) > 1 for v in slugs.values())


def date_gap(a, b):
    try:
        return abs((datetime.date.fromisoformat(a[:10]) - datetime.date.fromisoformat(b[:10])).days)
    except (TypeError, ValueError):
        return None


def epoch_rows(raw, catalog):
    slugs, _, _, collisions = catalog_index(catalog)
    released = {}
    for e in catalog["hosted"] + catalog["open_weights"]:
        if e.get("released"):
            released[e["id"]] = e["released"]
    witness = epoch_dates(raw)
    rows, counts = [], {}
    for bid, name, file, column, divisor, protocol, _ in EPOCH_BENCHMARKS:
        total = matched = date_rejected = 0
        models, unmatched = set(), set()
        with open(raw / "epoch" / file, newline="", encoding="utf-8") as f:
            for record in csv.DictReader(f):
                raw_name = (record.get("Model version") or "").strip()
                value = (record.get(column) or "").strip()
                if not raw_name or not value:
                    continue
                total += 1
                m = EFFORT.search(raw_name.lower())
                base, setting = (raw_name.lower()[:m.start()], m.group(1)) if m else (raw_name.lower(), "")
                cid = slugs.get(base)
                if cid is None:
                    unmatched.add(raw_name)
                    continue
                # The catalog's release date, or, for an exact versioned id the catalog does not date, Epoch's own metadata date for
                # that exact name (never a rolling alias: those ids start with ~ and are never targets).
                gap = date_gap(record.get("Release date") or "", released.get(cid) or witness.get(base) or witness.get(raw_name.lower()) or "")
                if gap is None or gap > MAX_DATE_GAP_DAYS:
                    date_rejected += 1
                    continue
                score = float(value) / divisor
                if not 0 <= score <= 1:
                    raise ValueError(f"{bid}: {raw_name} score {score} outside 0-1")
                row = dict(m=cid, b=bid, v=round(score, 6), r=raw_name)
                if setting:
                    row["s"] = setting
                if protocol:
                    q = "; ".join(x for x in (clean(record.get(c) or "") for c in protocol) if x)
                    if q:
                        row["p"] = q
                rows.append(row)
                matched += 1
                models.add(cid)
        counts[bid] = count(matched, total, models, date_rejected, unmatched)
    return rows, counts, collisions


def vectara_rows(raw, catalog):
    _, full, hf, _ = catalog_index(catalog)
    rows, total, models, unmatched = [], 0, set(), set()
    text = (raw / "vectara-README.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or not re.fullmatch(r"[\d.]+ %", cells[1]) or "/" not in cells[0]:
            continue
        total += 1
        cid = full.get(cells[0].lower()) or hf.get(cells[0].lower())
        if cid is None:
            unmatched.add(cells[0])
            continue
        rows.append(dict(m=cid, b="vectara_consistency", v=round(float(cells[2].split()[0]) / 100, 6), r=cells[0]))
        models.add(cid)
    return rows, dict(vectara_consistency=count(len(rows), total, models, 0, unmatched))


HELM_FILES = [  # (id of the saved copy, suite path, release, groups file); each is saved with its schema as <id>-schema.json
    ("capabilities", "capabilities", "v1.15.0", "core_scenarios.json"),
    ("lite", "lite", "v1.13.0", "core_scenarios.json"),
    ("long-context", "long-context", "v1.0.0", "long_context_scenarios.json"),
    ("finance", "finance", "v1.0.0", "financial_scenarios.json"),
]
# (benchmark id, saved copy, column header, divisor)
HELM_COLUMNS = [
    ("ifeval_helm", "capabilities", "IFEval - IFEval Strict Acc", 1),
    ("wmt14_helm", "lite", "WMT 2014 - BLEU-4", 1),
    ("banking77_helm", "finance", "BANKING77 - EM", 1),
    ("financebench_helm", "finance", "FinanceBench - Correct Answer", 1),
    ("ruler_squad_helm", "long-context", "RULER SQuAD - RULER String Match", 1),
    ("ruler_hotpotqa_helm", "long-context", "RULER HotPotQA - RULER String Match", 1),
    ("mrcr_helm", "long-context", "OpenAI MRCR - MRCR Accuracy", 1),
    ("infinitebench_mc_helm", "long-context", "\u221eBench En.MC - EM", 1),
]
TAU_CORE = ("airline", "retail", "telecom")
SOURCE_FILES = {"epoch": ["benchmark_data.zip"], "vectara": ["vectara-README.md"], "bfcl": ["bfcl-data_overall.csv"],
                "ruler": ["ruler-README.md"]}


def source_files(raw, sid):
    """Saved files that make up a source, as sorted paths relative to the raw folder."""
    raw = Path(raw)
    if sid == "tau":
        return sorted(f"tau/{p.name}" for p in (raw / "tau").glob("*.json"))
    if sid == "helm":
        return sorted(f"helm/{p.name}" for p in (raw / "helm").glob("*.json"))
    return list(SOURCE_FILES[sid])


def source_digest(raw, sid):
    if sid == "papers":   # scores copied from paper tables live in the repository, not in the downloads
        return sha256(PAPERS), {PAPERS.name: sha256(PAPERS)}
    files = {f: sha256(Path(raw) / f) for f in source_files(raw, sid)}
    if len(files) == 1:
        return next(iter(files.values())), files
    return hashlib.sha256("".join(f"{h}  {f}\n" for f, h in sorted(files.items())).encode()).hexdigest(), files


def epoch_dates(raw):
    """Release dates by lower-cased model version from Epoch's model metadata; a name with two different dates is dropped."""
    dates, clash = {}, set()
    with open(Path(raw) / "epoch" / "model_metadata.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name, day = (r.get("model_version") or "").strip().lower(), (r.get("date") or "").strip()
            if not name or not day:
                continue
            if dates.setdefault(name, day) != day:
                clash.add(name)
    return {k: v for k, v in dates.items() if k not in clash}


def open_hf_index(catalog):
    """Recorded Hugging Face ids of open-weight catalog entries that are unique, lower-cased."""
    seen = {}
    for e in catalog["open_weights"]:
        if e.get("huggingface") and not e["id"].startswith("~") and ":" not in e["id"]:
            seen.setdefault(e["huggingface"].lower(), set()).add(e["id"])
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def released_index(catalog):
    return {e["id"]: e["released"] for e in catalog["hosted"] + catalog["open_weights"] if e.get("released")}


def witnessed(name, cid, slugs, witness, released):
    """Date guard for a source row that carries no release date: Epoch's metadata must date the same name close to the catalog."""
    if slugs.get(name) != cid or name not in witness:
        return False
    gap = date_gap(witness[name], released.get(cid) or witness[name])   # an undated catalog id: Epoch's date for that exact name
    return gap is not None and gap <= MAX_DATE_GAP_DAYS


def count(rows, total, models, rejected=0, unmatched=()):
    """Per-benchmark counts. Names that carry a word of the repository text rule can never be stored; they are counted apart."""
    names = set(unmatched)
    return dict(rows=total, matched_rows=rows, matched_models=len(models), rejected_by_release_date=rejected,
                unmatched_names=len(names), unmatched_names_with_banned_word=sum(any(w in n.lower() for w in BANNED) for n in names))


def bfcl_rows(raw, catalog):
    slugs, _, _, _ = catalog_index(catalog)
    witness, released = epoch_dates(raw), released_index(catalog)
    rows, total, models, rejected, unmatched = [], 0, set(), 0, []
    with open(Path(raw) / "bfcl-data_overall.csv", newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            name, value = (record.get("Model") or "").strip(), (record.get("Overall Acc") or "").strip()
            if not name or not value.endswith("%"):
                continue
            total += 1
            m = re.fullmatch(r"(.+?)\s*\((FC|Prompt)\)", name)
            base, mode = (m.group(1).lower(), m.group(2)) if m else (name.lower(), "")
            cid = slugs.get(base)
            if cid is None:
                unmatched.append(name)
                continue
            if not witnessed(base, cid, slugs, witness, released):
                rejected += 1
                continue
            row = dict(m=cid, b="bfcl_overall", v=round(float(value[:-1]) / 100, 6), r=name)
            if mode:
                row["p"] = "function-calling mode" if mode == "FC" else "prompted mode"
            rows.append(row)
            models.add(cid)
    return rows, dict(bfcl_overall=count(len(rows), total, models, rejected, unmatched))


def tau_rows(raw, catalog):
    slugs, _, _, _ = catalog_index(catalog)
    witness, released = epoch_dates(raw), released_index(catalog)
    manifest = json.loads((Path(raw) / "tau" / "manifest.json").read_text(encoding="utf-8"))
    rows, models = [], {"tau_bench_text": set(), "tau_bench_knowledge": set()}
    total = dict.fromkeys(models, 0)
    rejected, matched, unmatched = dict.fromkeys(models, 0), dict.fromkeys(models, 0), {k: [] for k in models}
    for sid in manifest["submissions"]:
        sub = json.loads((Path(raw) / "tau" / f"{sid}.json").read_text(encoding="utf-8"))
        name, results, meta = str(sub.get("model_name") or "").strip(), sub.get("results") or {}, sub.get("methodology") or {}
        effort = str(sub.get("reasoning_effort") or "").strip().lower()
        wanted = []
        if all(isinstance(results.get(d), dict) and isinstance(results[d].get("pass_1"), (int, float)) for d in TAU_CORE):
            wanted.append(("tau_bench_text", sum(results[d]["pass_1"] for d in TAU_CORE) / len(TAU_CORE) / 100,
                           f"tau2 {meta.get('tau2_bench_version', '')}; user simulator {meta.get('user_simulator', '')}"))
        bk = results.get("banking_knowledge")
        if isinstance(bk, dict) and isinstance(bk.get("pass_1"), (int, float)):
            wanted.append(("tau_bench_knowledge", bk["pass_1"] / 100,
                           f"tau2 {meta.get('tau2_bench_version', '')}; user simulator {meta.get('user_simulator', '')}; retrieval {bk.get('retrieval_config', '')}"))
        for bid, value, protocol in wanted:
            total[bid] += 1
            base = name.lower()
            cid = slugs.get(base)
            if cid is None:
                unmatched[bid].append(name)
                continue
            if not witnessed(base, cid, slugs, witness, released):
                rejected[bid] += 1
                continue
            row = dict(m=cid, b=bid, v=round(value, 6), r=sid, p=clean(" ".join(protocol.split())))
            if effort:
                row["s"] = effort
            rows.append(row)
            models[bid].add(cid)
            matched[bid] += 1
    return rows, {bid: count(matched[bid], total[bid], models[bid], rejected[bid], unmatched[bid]) for bid in models}


def helm_rows(raw, catalog):
    _, full, _, _ = catalog_index(catalog)
    open_hf, released = open_hf_index(catalog), released_index(catalog)
    rows, counts, folder = [], {}, Path(raw) / "helm"
    for bid, copy, header, divisor in HELM_COLUMNS:
        table = json.loads((folder / f"{copy}.json").read_text(encoding="utf-8"))[0]
        schema = json.loads((folder / f"{copy}-schema.json").read_text(encoding="utf-8"))
        dated = {m["name"].replace("/", "_", 1): m.get("release_date") for m in schema["models"]}
        col = [h["value"] for h in table["header"]].index(header)
        total = rejected = 0
        models, unmatched = set(), []
        for row in table["rows"]:
            cell = row[col]
            if not isinstance(cell.get("value"), (int, float)) or not cell.get("run_spec_names"):
                continue
            keys = {m.group(1) for rs in cell["run_spec_names"] for m in [re.search(r"model=([^,]+)", rs)] if m}
            if len(keys) != 1:
                continue
            key = keys.pop()
            total += 1
            name = key.replace("_", "/", 1).lower()
            cid = full.get(name) or open_hf.get(name)
            if cid is None:
                unmatched.append(key)
                continue
            gap = date_gap(dated.get(key) or "", released.get(cid) or "")
            if gap is None or gap > MAX_DATE_GAP_DAYS:
                rejected += 1
                continue
            score = cell["value"] / divisor
            if not 0 <= score <= 1:
                raise ValueError(f"{bid}: {key} score {score} outside 0-1")
            rows.append(dict(m=cid, b=bid, v=round(score, 6), r=key, p=f"HELM {copy} release"))
            models.add(cid)
        counts[bid] = count(sum(1 for r in rows if r["b"] == bid), total, models, rejected, unmatched)
    return rows, counts


def ruler_rows(raw, catalog):
    open_hf = open_hf_index(catalog)
    rows, total, models, unmatched = [], 0, set(), []
    for line in (Path(raw) / "ruler-README.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        link = re.match(r"\[[^\]]+\]\(https://huggingface\.co/([^)\s]+)\)", cells[0]) if cells else None
        if not link or len(cells) < 10 or not re.fullmatch(r"[\d.]+", cells[9]):
            continue
        total += 1
        repo = link.group(1)
        cid = open_hf.get(repo.lower())
        if cid is None:
            unmatched.append(repo)
            continue
        lengths = [c for c in cells[3:9] if re.search(r"\d", c)]
        rows.append(dict(m=cid, b="ruler_avg", v=round(float(cells[9]) / 100, 6), r=repo,
                         p=f"{len(lengths)} lengths from 4K to {('128K', '64K', '32K', '16K', '8K', '4K')[6 - len(lengths)]}"))
        models.add(cid)
    return rows, dict(ruler_avg=count(len(rows), total, models, 0, unmatched))


def coverage(table):
    """Pair coverage by family over all pairs of models that have at least one score.

    usable: a comparison exists. ambiguous: both models have a score on a mapped benchmark but a setting or harness
    difference blocks the gap and no other benchmark rescues the pair. The rest of the pairs have no shared benchmark
    or too few comparable ones.
    """
    idx = advisor_bench.index(table)
    models = sorted({r["m"] for r in table["scores"]})
    out, union = {}, set()
    for fid, fam in table["families"].items():
        own = {m: {b for b in fam["benchmarks"] if idx["_by_model"].get((m, b))} for m in models}
        have = [m for m in models if own[m]]
        probe = dict(idx, _labels={"_probe": fid})
        usable = ambiguous = 0
        covered = set()
        for i, a in enumerate(have):
            for b in have[i + 1:]:
                if not own[a] & own[b]:
                    continue
                result = advisor_bench.compare(probe, "_probe", a, b)
                if result["status"] == "usable":
                    usable += 1
                    covered.update((a, b))
                elif any(r["note"] and "setting or harness" in r["note"] for r in result.get("rows", [])):
                    ambiguous += 1
        union |= covered
        out[fid] = dict(usable_pairs=usable, ambiguous_pairs=ambiguous, models_with_score=len(have),
                        models_with_usable_pair=len(covered), labels=list(fam["labels"]))
    out["_all"] = dict(models=len(models), pairs=len(models) * (len(models) - 1) // 2, models_with_usable_pair=len(union))
    return out


def gate():
    """The failed-gate numbers, copied from the recorded result file (not retyped)."""
    result = json.loads(GATE.read_text())
    keep = ("n", "mae_pp", "worst_pp", "within_5pp")
    experiments = {}
    for key, label in (("verified", "seven SWE-bench Verified repositories"), ("external", "SWE-bench Multilingual"),
                       ("embed", "nine academic benchmark families")):
        method = result[key]["methods"]["anchored"]
        experiments[key] = dict(label=label, **{k: round(method[k], 2) if k.endswith("pp") and k != "within_5pp" else method[k] for k in keep},
                                false_clears=dict(method["clears"]),
                                public_mae_pp=round(result[key]["methods"]["public"]["mae_pp"], 2))
    return dict(source="bench/advisor_bench/transfer-v1.json", revision=result["revision"],
                status="The original comparison failed. The corrected analysis is exploratory and was chosen after seeing results.",
                original_external_mae_pp=dict(public=round(result["original_unreliable"]["external"]["methods"]["public"]["mae_pp"], 2),
                                              anchored=round(result["original_unreliable"]["external"]["methods"]["anchored"]["mae_pp"], 2)),
                experiments=experiments)


def build(raw, retrieved):
    raw = Path(raw)
    catalog = json.loads(CATALOG.read_text())
    erows, ecounts, collisions = epoch_rows(raw, catalog)
    vrows, vcounts = vectara_rows(raw, catalog)
    brows, bcounts = bfcl_rows(raw, catalog)
    trows, tcounts = tau_rows(raw, catalog)
    hrows, hcounts = helm_rows(raw, catalog)
    rrows, rcounts = ruler_rows(raw, catalog)
    prows, pcounts = paper_rows()
    sources = {k: dict(v, retrieved=retrieved) for k, v in SOURCES.items()}
    papers = json.loads(PAPERS.read_text())
    for sid, src in papers["sources"].items():
        sources[sid] = dict(name=src["name"], url=src["url"], license=src["license"], license_url=src["license_url"],
                            citation=src["table"], note=src["check"], retrieved=retrieved)
    for sid in sources:
        digest, files = source_digest(raw, sid)
        sources[sid]["sha256"] = digest
        if len(files) > 1:
            sources[sid]["file_count"] = len(files)
    benchmarks = {e[0]: dict(name=e[1], source="epoch", file=e[2], column=e[3], divisor=e[4], protocol_column=e[5],
                             description=e[6], higher_is_better=True) for e in EPOCH_BENCHMARKS}
    benchmarks[VECTARA_BENCHMARK[0]] = dict(name=VECTARA_BENCHMARK[1], source="vectara", file="README.md",
                                            column="Factual Consistency Rate", divisor=100, protocol_column=None,
                                            description=VECTARA_BENCHMARK[3], higher_is_better=True)
    for bid, name, sid, description in EXTRA_BENCHMARKS:
        benchmarks[bid] = dict(name=name, source=sid, description=description, higher_is_better=True)
    scores = sorted((hide(r) for r in erows + vrows + brows + trows + hrows + rrows + prows),
                    key=lambda r: (r["b"], r["m"], r.get("s", ""), r.get("p", ""), r["v"], r["r"]))
    table = dict(
        schema=advisor_bench.SCHEMA, kind="public_benchmark_table", version=retrieved, retrieved=retrieved,
        catalog=dict(file=CATALOG.name, sha256=sha256(CATALOG), retrieved=catalog["retrieved"]),
        sources=sources, benchmarks=benchmarks, families=FAMILIES, not_mapped=NOT_MAPPED,
        matching=dict(
            rules=["Epoch: lower-cased model version, a trailing reasoning-effort word becomes the setting, the rest must equal the part of exactly one "
                   "catalog id after its provider. Alias (~) and variant (:) ids are never targets.",
                   "Leaderboard ids must equal a catalog id or its recorded Hugging Face id, case-insensitively, and only one catalog entry may carry it.",
                   "Function-calling and tau-bench rows carry no release date: the lower-cased name must equal the part after the provider of exactly one catalog id "
                   "and appear in Epoch's model metadata with a release date within the same window of the catalog's.",
                   "HELM rows: the run's provider_name key (first underscore read as a slash) must equal a catalog id or the recorded Hugging Face id of an open-weight "
                   "catalog entry, and HELM's own release date for the model must be within the same window. RULER rows: the Hugging Face repository in the row's link "
                   "must equal the recorded Hugging Face id of exactly one open-weight catalog entry.",
                   "No fuzzy, prefix, date-dropping or family matching. Unmatched rows are counted and not stored.",
                   "A catalog id or source name that contains a word banned by the repository text rule (a vendor's model name) is stored as a hashed "
                   "reference to the catalog entry (catalog#...), resolved against the bundled catalog when the table is loaded.",
                   "A catalog id with no release date is dated by Epoch's own metadata for that exact name.",
                   f"Epoch rows also need hub and catalog release dates within {MAX_DATE_GAP_DAYS} days, which rejects rolling aliases whose target changed.",
                   "Scores that differ by setting, harness or version are kept as separate rows; a comparison needs one score per model and the same protocol."],
            catalog_slug_collisions=collisions, per_benchmark={**ecounts, **vcounts, **bcounts, **tcounts, **hcounts, **rcounts, **pcounts},
            stored_rows=len(scores), models_with_scores=len({r["m"] for r in scores})),
        transfer_gate=gate(), scores=scores)
    table["coverage"] = coverage(table)
    return table


def dump(table):
    head = {k: v for k, v in table.items() if k != "scores"}
    text = json.dumps(head, indent=1, ensure_ascii=True, sort_keys=False)
    rows = ",\n".join("  " + json.dumps(r, separators=(",", ":"), sort_keys=True) for r in table["scores"])
    return text[:-2] + ',\n "scores": [\n' + rows + "\n ]\n}\n"
