"""Train the bundled task model on fold 0 of public instruction data. Standard library only.

    python -m bench.advisor.train data onism/data/advisor-task-model.json --policy bench/advisor/natural-policy.json
    python -m bench.advisor.train data private/advisor-task-model-sharealike.json --share-alike --policy bench/advisor/natural-policy.json

Run ``python -m bench.advisor.fetch data`` first. Training reads only rows whose SHA-256 fold is 0. Thresholds are
tuned on a validation bucket inside fold 0 and the final weights are refit on all of fold 0. Fold 1 is never read
here. Output is deterministic for the pinned inputs.
"""
from collections import Counter
import json
import math
import random
import sys

from onism import advisor_lang
from bench.advisor import common, fetch

CLASSES = list(common.TARGETS) + ["other"]
SCALE = 0.05  # stored integers are logits in units of 0.05
HYPER = dict(epochs=8, rate=0.3, l2=1e-4, min_df=20, keep=3, precision=0.90, min_hits=3, seed=7)


def examples(rows):
    """Each row as its instruction alone and, when it has pasted material, instruction plus material."""
    out = []
    for r in rows:
        out.append((common.prompt(r, False), r["label"]))
        if r["context"]:
            out.append((common.prompt(r, True), r["label"]))
    return out


def fit(rows, hyper):
    """Multinomial logistic regression with Adagrad on binary sparse features."""
    docs = [(advisor_lang.features(text), CLASSES.index(label)) for text, label in rows]
    df = Counter(f for feats, _ in docs for f in feats)
    vocab = {f: i for i, f in enumerate(sorted(f for f, c in df.items() if c >= hyper["min_df"]))}
    k = len(CLASSES)
    w = [[0.0] * k for _ in vocab]
    g = [[1e-8] * k for _ in vocab]
    bias, gbias = [0.0] * k, [1e-8] * k
    data = [([vocab[f] for f in feats if f in vocab], y) for feats, y in docs]
    rng = random.Random(hyper["seed"])
    for _ in range(hyper["epochs"]):
        rng.shuffle(data)
        for idx, y in data:
            z = list(bias)
            for i in idx:
                row = w[i]
                for c in range(k):
                    z[c] += row[c]
            top = max(z)
            e = [math.exp(v - top) for v in z]
            s = sum(e)
            for c in range(k):
                err = e[c] / s - (c == y)
                gbias[c] += err * err
                bias[c] -= hyper["rate"] * err / math.sqrt(gbias[c])
                for i in idx:
                    grad = err + hyper["l2"] * w[i][c]
                    g[i][c] += grad * grad
                    w[i][c] -= hyper["rate"] * grad / math.sqrt(g[i][c])
    return {f: w[i] for f, i in vocab.items()}, bias


def pack(weights, bias, hyper):
    """Quantize relative to the final class (other = 0) and drop negligible features."""
    ref = CLASSES.index("other")
    out = {}
    for feat, row in weights.items():
        q = [round((v - row[ref]) / SCALE) for v in row]
        if max(abs(v) for v in q) >= hyper["keep"]:
            out[feat] = q
    b = [round((v - bias[ref]) / SCALE) for v in bias]
    return dict(labels=CLASSES, scale=1.0 * SCALE, bias=b, weights=dict(sorted(out.items())), default="other")


def tune(params, rows, floor, min_hits=3):
    """Per-label threshold: highest F1 among those with precision >= floor on validation rows and at least
    min_hits correct predictions. A label that never qualifies gets 1.1 and is never proposed.
    Returns (thresholds, validation stats)."""
    scored = [(advisor_lang.scores(text, dict(params, thresholds={})), y) for text, y in rows]
    thresholds, stats = {}, {}
    for label in common.TARGETS:
        best = None
        support = sum(1 for _, y in scored if y == label)
        for t in [x / 100 for x in range(50, 100)]:
            tp = fp = 0
            for p, y in scored:
                top = max(p, key=p.get)
                if top == label and p[top] >= t:
                    tp += y == label
                    fp += y != label
            if tp < min_hits:
                continue
            prec, rec = tp / (tp + fp), tp / support
            f1 = 2 * prec * rec / (prec + rec)
            if prec >= floor and (best is None or f1 > best[0]):
                best = (f1, t, dict(validation_precision=round(prec, 4), validation_recall=round(rec, 4), validation_hits=tp))
        thresholds[label] = best[1] if best else 1.1
        stats[label] = best[2] if best else dict(validation_support=support, never_proposed=True)
    return thresholds, stats


def build(rows, hyper=HYPER):
    """Packed model for fold 0 rows: thresholds from a validation bucket, weights refit on all rows."""
    train = examples([r for r in rows if not r["val"]])
    val = examples([r for r in rows if r["val"]])
    weights, bias = fit(train, hyper)
    params = pack(weights, bias, hyper)
    thresholds, stats = tune(params, val, hyper["precision"], hyper["min_hits"])
    # Final refit on all of fold 0, keeping the thresholds chosen on the validation bucket.
    weights, bias = fit(examples(rows), hyper)
    final = pack(weights, bias, hyper)
    final["thresholds"] = thresholds
    final["validation"] = stats
    return final


def apply_policy(final, path):
    """List the labels a natural-prompt check ruled out. The runtime never proposes them; thresholds stay as tuned."""
    policy = json.loads(open(path, encoding="utf-8").read())
    final["suppressed"] = sorted(policy["suppress_model_labels"])
    final["meta"]["natural_policy"] = dict(bar_upper_ci95=policy["bar_upper_ci95"], suppressed=policy["suppress_model_labels"])


def main(folder, target, share_alike=False, policy=None):
    """Default: permissively licensed sources only. With share_alike, also Dolly, ARC, code instructions and Glaive."""
    hyper = dict(HYPER)
    permissive = not share_alike
    if permissive:
        rows = [r for r in common.load(folder, common.PERMISSIVE_SOURCES, dolly=False) if r["fold"] == 0]
    else:
        rows = [r for r in common.load(folder) if r["fold"] == 0]
    final = build(rows, hyper)
    final["meta"] = dict(source="public English instruction data, fold 0 only (see bench/advisor/README.md)",
                         rows=len(rows), by_source=dict(sorted(Counter(r["source"] for r in rows).items())),
                         hyper=hyper, features=len(final["weights"]), inputs=dict(dolly=None if permissive else common.DOLLY, oasst=common.OASST))
    licenses = {name: fetch.REPOS[name][2] for name in {r["source"] for r in rows} if name in fetch.REPOS}
    licenses.update(oasst="Apache-2.0", **({} if permissive else dict(dolly="CC-BY-SA-3.0")))
    final["meta"]["source_licenses"] = dict(sorted(licenses.items()))
    if permissive:
        final["meta"]["license_profile"] = ("permissive only: MIT, Apache-2.0, CC0 and CC BY sources, no share-alike data "
                                            "and no model-written instruction sets; see docs/guides/TASKS.md")
    else:
        final["meta"]["license_profile"] = ("share-alike: also trained on Dolly (CC BY-SA 3.0) and ARC (CC BY-SA 4.0), and on two sets "
                                            "whose model-written parts have no stated provenance; see docs/guides/TASKS.md")
    if policy:
        apply_policy(final, policy)
    with open(target, "w", encoding="utf-8") as out:
        json.dump(final, out, ensure_ascii=False, separators=(",", ":"))
        out.write("\n")
    print(json.dumps(dict(rows=len(rows), features=len(final["weights"]), thresholds=final["thresholds"])))


if __name__ == "__main__":
    args = sys.argv[3:]
    main(sys.argv[1], sys.argv[2], "--share-alike" in args, args[args.index("--policy") + 1] if "--policy" in args else None)
