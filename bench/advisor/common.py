"""Shared loaders and metrics for the public classifier checks. Rows stay in untracked data/."""
from collections import Counter
import hashlib
import json
from pathlib import Path

# Dolly category -> advisor label. Other Dolly categories are negatives ("other").
LABELS = dict(classification="classification", information_extraction="extraction",
              summarization="summarization", creative_writing="writing")
OLD_TARGETS = tuple(LABELS.values())
NEW_TARGETS = ("coding", "code completion", "debugging", "refactoring", "math", "analysis", "research",
               "tool use", "agent", "conversation")
TARGETS = OLD_TARGETS + NEW_TARGETS
ABSTAIN = {"unknown", "question"}
OASST = "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7"
DOLLY = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
LICENSES = dict(dolly="CC-BY-SA-3.0", oasst="Apache-2.0")
SOURCES = ("mbpp", "codeinst", "humaneval", "canitedit", "gsm8k", "math", "litsearch", "databench", "clinc",
           "swebench", "bfcl_live", "glaive", "arc")
# Training sources whose data is permissively licensed (MIT, Apache-2.0, CC0, CC BY) and not written by a hosted model.
# Dolly (CC BY-SA 3.0) and ARC (CC BY-SA 4.0) are share-alike. code instructions 122k and Glaive function calling have
# no stated provenance for their model-written parts, so they are left out as well.
PERMISSIVE_SOURCES = ("mbpp", "humaneval", "canitedit", "gsm8k", "math", "litsearch", "databench", "clinc", "swebench",
                      "bfcl_live", "niv2", "mmlu", "csqa", "truthfulqa")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(path, expected):
    if digest(path) != expected:
        raise ValueError("Unexpected input hash: " + str(path))


def _key(group):
    return int(hashlib.sha256(group.encode()).hexdigest(), 16)


def fold_of(group):
    """Fold 0 develops and trains, fold 1 is held out. The key is the SHA-256 of the exact request text
    (or of the shared group text, so paraphrases of one item never straddle the two folds)."""
    return _key(group) % 2


def inner_of(group):
    """Validation bucket inside fold 0 only (used for thresholds, never for fold 1)."""
    return (_key(group) >> 8) % 5 == 0


def load(folder, sources=None, dolly=True):
    """Return rows: dict(text, context, label, fold, val, source, group). Dolly comes from the pinned file, the other
    sources from the normalized files that bench.advisor.fetch writes. A text that appears with two labels is dropped."""
    folder = Path(folder)
    rows = []
    if dolly:
        pin(folder / "dolly.jsonl", DOLLY)
        with open(folder / "dolly.jsonl", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                rows.append(dict(text=r["instruction"], context=r["context"], label=LABELS.get(r["category"], "other"),
                                 source="dolly", group=r["instruction"], category=r["category"]))
    for name in (SOURCES if sources is None else sources):
        with open(folder / (name + ".jsonl"), encoding="utf-8") as stream:
            rows += [json.loads(line) for line in stream]
    if (folder / "oasst.gz").exists():
        rows += natural_negatives(folder / "oasst.gz")
    labels = {}
    for r in rows:
        labels.setdefault(r["text"], set()).add(r["label"])
    seen, out = set(), []
    for r in rows:
        if len(labels[r["text"]]) > 1 or r["text"] in seen:
            continue
        seen.add(r["text"])
        r["fold"], r["val"] = fold_of(r["group"]), inner_of(r["group"])
        out.append(r)
    return out


def oasst_prompts(path):
    """English first prompts of the pinned OASST1 trees, as (text, fold) pairs. They carry no labels."""
    import gzip
    pin(path, OASST)
    out, seen = [], set()
    with gzip.open(path) as trees:
        for line in trees:
            node = json.loads(line)["prompt"]
            if node["text"] and not node["deleted"] and node["lang"] == "en" and node["text"] not in seen:
                seen.add(node["text"])
                out.append((node["text"], fold_of(node["text"])))
    return out


def natural_negatives(path):
    """Natural prompts that no explicit rule labels. The task model only runs on such requests, so they are the
    background it must not fire on. They count as "other", which is noisy: a few are true greetings or word problems,
    so measured precision on narrow labels is a lower bound. Depends on the rules of the current checkout."""
    from onism import advisor_tasks
    return [dict(text=t, context="", label="other", source="oasst", group=t) for t, _ in oasst_prompts(path)
            if not advisor_tasks._labels(advisor_tasks._window(t))]


def metrics(pairs):
    """pairs: iterable of (truth, predicted). Precision, recall and F1 per target label, macro-F1,
    and coverage/abstention reported separately."""
    pairs = list(pairs)
    n = len(pairs)
    actual, predicted, hit = Counter(), Counter(), Counter()
    for truth, pred in pairs:
        actual[truth] += 1
        predicted[pred] += 1
        hit[truth] += truth == pred
    per = {}
    for label in TARGETS:
        p = hit[label] / predicted[label] if predicted[label] else 0.0
        r = hit[label] / actual[label] if actual[label] else 0.0
        per[label] = dict(matches=hit[label], predicted=predicted[label], actual=actual[label], precision=round(p, 4),
                          recall=round(r, 4), f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)
    abstained = sum(predicted[a] for a in ABSTAIN)
    on_target = sum(predicted[t] for t in TARGETS)
    support = sum(actual[t] for t in TARGETS)
    labeled = [v for v in per.values() if v["actual"]]
    return dict(total=n, per_label=per,
                macro_f1=round(sum(v["f1"] for v in labeled) / len(labeled), 4) if labeled else 0.0,
                micro_precision=round(sum(hit[t] for t in TARGETS) / on_target, 4) if on_target else 0.0,
                micro_recall=round(sum(hit[t] for t in TARGETS) / support, 4) if support else 0.0,
                coverage=round(1 - abstained / n, 4) if n else 0.0, abstention=round(abstained / n, 4) if n else 0.0,
                predicted_target=on_target, predicted_other_task=n - abstained - on_target)


def prompt(row, with_context):
    """The text an advisor would see: the instruction, optionally followed by pasted material."""
    return row["text"] + ("\n\n" + row["context"] if with_context and row["context"] else "")
