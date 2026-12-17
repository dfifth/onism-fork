"""Download pinned public datasets into untracked data/ and write one normalized JSON-lines file per source.

    python -m bench.advisor.fetch data

Needs the optional ``pyarrow`` package, only to read Parquet files. Raw files go to data/raw and each is checked
against the SHA-256 in RAW before use; normalized rows go to data/<source>.jsonl. Nothing here is tracked or
redistributed. Row format: text (the request as a user would type it), context (pasted material, may be empty),
label (advisor label or "other"), group (rows sharing a group stay in one fold).
"""
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
CAP = 3000  # rows kept per large source, chosen by SHA-256 order of the text so the sample is reproducible

# (name, repo, revision, path, license)
REPOS = {
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "CC-BY-4.0"),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", "MIT"),
    "codeinst": ("TokenBender/code_instructions_122k_alpaca_style", "19b59da67914b5fb2e0a5dff937e9917c0cfb7e4", "Apache-2.0"),
    "canitedit": ("nuprl/CanItEdit", "3c07f38b1f9385f3214fcea94d4664c79df0d36a", "MIT"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT"),
    "math": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", "MIT"),
    "litsearch": ("mteb/LitSearchRetrieval", "f9c8810dcec439c17a4a6ed18baec1922a49b0c4", "MIT"),
    "databench": ("cardiffnlp/databench", "e75d53add267d2f9cfa32efd65ad77f0807adfad", "MIT"),
    "clinc": ("clinc/clinc_oos", "155b9c710419136e17307b80d0a13e68cd46b4ec", "CC-BY-3.0"),
    "swebench": ("SWE-bench/SWE-bench_Multilingual", "846e647b9f33c0b51b739d005d13d85493c9af09", "MIT"),
    "glaive": ("glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac", "Apache-2.0"),
    "bfcl_live": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda", "Apache-2.0"),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "CC-BY-SA-4.0"),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "MIT"),
    "csqa": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155", "MIT"),
    "truthfulqa": ("truthfulqa/truthful_qa", "741b8276f2d1982aa3d5b832d3ee81ed3b896490", "Apache-2.0"),
    "niv2": ("allenai/natural-instructions", "55a365637381ce7f3748fa2eac7aef1a113bbb82", "Apache-2.0"),
}
# Natural Instructions v2 task categories -> advisor label. Task definitions (the instruction text) are Apache-2.0;
# the instances of each task keep their own licenses and only their length is read. Every other category is a negative.
NIV2_LABELS = {
    "classification": ("Text Categorization", "Sentiment Analysis", "Toxic Language Detection", "Spam Classification",
                       "Section Classification", "Intent Identification", "Irony Detection", "Stance Detection",
                       "Ethics Classification", "Gender Classification", "Stereotype Detection", "Commonsense Classification",
                       "Coherence Classification", "Cause Effect Classification", "Answerability Classification",
                       "Word Relation Classification", "Dialogue Act Recognition", "Negotiation Strategy Detection"),
    "extraction": ("Information Extraction", "Named Entity Recognition", "Keyword Tagging", "Overlap Extraction"),
    "summarization": ("Summarization", "Sentence Compression"),
    "writing": ("Story Composition", "Poem Generation"),
}
NIV2_LABEL_OF = {category: label for label, categories in NIV2_LABELS.items() for category in categories}
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")
BFCL_FILES = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple")  # user-contributed queries only
SMALL_TALK = {"greeting", "goodbye", "thank_you", "what_are_your_hobbies", "do_you_have_pets", "how_old_are_you", "who_made_you",
              "what_is_your_name", "where_are_you_from", "are_you_a_bot", "meaning_of_life", "who_do_you_work_for"}
OTHER_TASK = re.compile(r"\b(?:debug|fix|bug|error|refactor|optimi[sz]e|improve|review|explain|translate|convert|complete|rewrite|edit|modify)\w*", re.I)
CHANGE_KIND = {"corrective": "debugging", "perfective": "refactoring", "adaptive": "coding"}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fetch(name, path, raw, hashes):
    repo, rev, _ = REPOS[name]
    target = raw / (name + "__" + path.replace("/", "__"))
    if not target.exists():
        with urllib.request.urlopen(HUB.format(repo=repo, rev=rev, path=path), timeout=300) as r:
            target.write_bytes(r.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    key = name + ":" + path
    if key in hashes and hashes[key] != digest:
        raise ValueError("Unexpected input hash: " + key)
    hashes[key] = digest
    return target


def parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def capped(rows, cap=CAP):
    return sorted(rows, key=lambda r: sha(r["text"]))[:cap]


def row(text, label, source, context="", group=None):
    return dict(text=text.strip(), context=context.strip(), label=label, source=source, group=group or text.strip())


def build(folder, hashes):
    raw = Path(folder) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    out = {}
    rows = []
    for split in ("train", "test", "validation", "prompt"):
        rows += [row(r["text"], "coding", "mbpp") for r in parquet(fetch("mbpp", f"full/{split}-00000-of-00001.parquet", raw, hashes))]
    out["mbpp"] = rows
    out["humaneval"] = [row(r["prompt"], "code completion", "humaneval") for r in
                        parquet(fetch("humaneval", "openai_humaneval/test-00000-of-00001.parquet", raw, hashes))]
    data = json.loads(fetch("codeinst", "code_instructions_120k.json", raw, hashes).read_text(encoding="utf-8"))
    # Instructions that name another task (fix, optimize, explain, ...) are left out rather than labeled coding.
    out["codeinst"] = capped([row(r["instruction"], "coding", "codeinst", "" if r["input"].strip().lower() in ("not applicable", "n/a") else r["input"])
                              for r in data if not OTHER_TASK.search(r["instruction"])])
    rows = []
    for r in parquet(fetch("canitedit", "data/test-00000-of-00001.parquet", raw, hashes)):
        label = CHANGE_KIND[r["taxonomy"]["change_kind"]]
        for field in ("instruction_descriptive", "instruction_lazy"):
            rows.append(row(r[field], label, "canitedit", r["before"], group=r["name"]))
    out["canitedit"] = rows
    rows = []
    for split in ("train", "test"):
        rows += [row(r["question"], "math", "gsm8k") for r in parquet(fetch("gsm8k", f"main/{split}-00000-of-00001.parquet", raw, hashes))]
    out["gsm8k"] = capped(rows)
    rows = []
    for subject in MATH_SUBJECTS:
        for split in ("train", "test"):
            rows += [row(r["problem"], "math", "math") for r in parquet(fetch("math", f"{subject}/{split}-00000-of-00001.parquet", raw, hashes))]
    out["math"] = capped(rows)
    out["litsearch"] = [row(r["text"], "research", "litsearch") for r in
                        parquet(fetch("litsearch", "queries/test-00000-of-00001.parquet", raw, hashes))]
    repo, rev, _ = REPOS["databench"]
    listing = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/data", timeout=60))
    rows = []
    for entry in sorted(listing, key=lambda e: e["path"]):
        if entry["type"] == "directory":
            rows += [row(r["question"], "analysis", "databench") for r in
                     parquet(fetch("databench", entry["path"] + "/qa.parquet", raw, hashes))]
    out["databench"] = rows
    rows = []
    names = None
    for split in ("train", "validation", "test"):
        for r in parquet(fetch("clinc", f"plus/{split}-00000-of-00001.parquet", raw, hashes)):
            rows.append(r)
    names = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/clinc/clinc_oos", timeout=60))
    names = names["cardData"]["dataset_info"][1]["features"][1]["dtype"]["class_label"]["names"]
    out["clinc"] = [row(r["text"], "conversation", "clinc") for r in rows if names[str(r["intent"])] in SMALL_TALK]
    out["swebench"] = [row(r["problem_statement"], "agent", "swebench") for r in
                       parquet(fetch("swebench", "data/test-00000-of-00001.parquet", raw, hashes))]
    rows = []
    for part in BFCL_FILES:
        path = fetch("bfcl_live", f"BFCL_v3_{part}.json", raw, hashes)
        for line in path.read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["question"][0][0]["content"]
            if len(text) <= 600 and not text.startswith("You are"):  # a few records hold a system prompt instead of a request
                rows.append(row(text, "tool use", "bfcl_live"))
    out["bfcl_live"] = rows
    data = json.loads(fetch("glaive", "glaive-function-calling-v2.json", raw, hashes).read_text(encoding="utf-8"))
    rows = []
    for r in data:
        chat = r["chat"]
        if chat.startswith("USER:"):
            user, _, rest = chat[5:].partition("\n\n\nASSISTANT:")
            if rest.lstrip().startswith("<functioncall>") and user.strip():
                rows.append(row(user, "tool use", "glaive"))
    out["glaive"] = capped(rows)
    rows = []
    for config in ("ARC-Challenge", "ARC-Easy"):
        for split in ("train", "validation", "test"):
            rows += [row(r["question"], "other", "arc") for r in
                     parquet(fetch("arc", f"{config}/{split}-00000-of-00001.parquet", raw, hashes))]
    out["arc"] = capped(rows)
    out["mmlu"] = capped([row(r["question"], "other", "mmlu") for r in parquet(fetch("mmlu", "all/test-00000-of-00001.parquet", raw, hashes))])
    rows = []
    for split in ("train", "validation"):
        rows += [row(r["question"], "other", "csqa") for r in parquet(fetch("csqa", f"data/{split}-00000-of-00001.parquet", raw, hashes))]
    out["csqa"] = capped(rows)
    out["truthfulqa"] = [row(r["question"], "other", "truthfulqa") for r in
                         parquet(fetch("truthfulqa", "generation/validation-00000-of-00001.parquet", raw, hashes))]
    out["niv2"] = niv2(folder, raw)
    return out


def niv2(folder, raw):
    """Task definitions of English-to-English Natural Instructions v2 tasks, with the length of one instance as pasted material."""
    import subprocess
    repo, rev, _ = REPOS["niv2"]
    root = raw / "natural-instructions"
    if not root.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/" + repo + ".git", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", rev], check=True)
    rows = []
    for path in sorted((root / "tasks").glob("task*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        if task.get("Input_language") != ["English"] or task.get("Output_language") != ["English"] or not task["Instances"]:
            continue
        labels = {NIV2_LABEL_OF[c] for c in task["Categories"] if c in NIV2_LABEL_OF}
        label = labels.pop() if len(labels) == 1 else "other"
        if len(labels) > 1:
            continue
        # Only the length of the instance matters, so keep a same-length filler instead of the instance text.
        size = len(task["Instances"][0]["input"])
        for definition in task["Definition"]:
            rows.append(row(definition, label, "niv2", "x" * min(size, 1500), group=path.stem))
    return rows


def main(folder):
    hashes_path = Path(__file__).with_name("raw-hashes.json")
    hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    out = build(folder, hashes)
    for name, rows in out.items():
        seen, kept = set(), []
        for r in rows:
            if r["text"] and r["text"] not in seen:
                seen.add(r["text"])
                kept.append(r)
        with open(Path(folder) / (name + ".jsonl"), "w", encoding="utf-8") as stream:
            for r in kept:
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(kept), REPOS[name][2] if name in REPOS else "")
    hashes_path.write_text(json.dumps(dict(sorted(hashes.items())), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
