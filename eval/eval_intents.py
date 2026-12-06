"""Intent-classifier evaluation (brief 1.a).

  python -m eval.eval_intents --tune   development set only: checks the embedder, chooses the
                                       embedding classifier's MIN_SCORE and MARGIN, writes
                                       eval/results/embedding_thresholds.json
  python -m eval.eval_intents --test   frozen labelled test set: accuracy and confusion matrix of
                                       both classifiers, and the deployment decision

Rules fixed before any result was seen:
  * thresholds are chosen on the development set only: the (MIN_SCORE, MARGIN) pair with the
    highest development accuracy; ties go to the higher MIN_SCORE, then the higher MARGIN (the
    more cautious setting, which asks to rephrase rather than guess);
  * an "ask the user to rephrase" answer always counts as wrong;
  * the deployed classifier is the one with the higher test accuracy; on a tie the rule-based
    classifier is deployed (simpler, no model to load - the Milestone 1 baseline-first principle);
  * the test set must be byte-identical to the version frozen in git (SHA-256 below).
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nlu.entities import extract                      # noqa: E402
from nlu.intents import LABELS, REPHRASE               # noqa: E402
from nlu.rule_classifier import RuleClassifier         # noqa: E402

TEST_FILE = ROOT / "eval" / "intent_test_set.csv"
DEV_FILE = ROOT / "eval" / "intent_dev_set.csv"
RESULTS = ROOT / "eval" / "results"
FROZEN_TEST_SHA256 = "786702766dfcdaa400d519ea5e7884a60efd83e2db22b38ab5537de35389b691"
MIN_GRID = [round(x, 2) for x in np.arange(0.30, 0.801, 0.05)]
MARGIN_GRID = [round(x, 2) for x in np.arange(0.00, 0.101, 0.01)]
PRED_LABELS = LABELS + [REPHRASE]
SHORT = {"driver_performance": "driver", "constructor_season_stats": "team stats",
         "constructor_reliability": "reliability", "head_to_head": "head-to-head", "race_result": "race",
         "circuit_facts": "circuit", "qualifying_grid": "qualifying", "pit_stops": "pit stops",
         "season_history": "season", "podium_prediction": "prediction", "out_of_scope": "out of scope",
         REPHRASE: "ask rephrase"}


def read_set(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------- tuning
def embedder_sanity(embedder):
    pairs = [("who won the race", "who was the winner of the race"),
             ("who won the race", "give me a recipe for pasta")]
    v = embedder.encode([pairs[0][0], pairs[0][1], pairs[1][1]])
    norms = np.linalg.norm(v, axis=1)
    similar, unrelated = float(v[0] @ v[1]), float(v[0] @ v[2])
    ok = v.shape[1] == 384 and np.allclose(norms, 1, atol=1e-4) and similar > unrelated + 0.2
    return {"dimension": int(v.shape[1]), "norms": [round(float(n), 5) for n in norms],
            "similar_pair": round(similar, 4), "unrelated_pair": round(unrelated, 4), "ok": bool(ok)}


def tune():
    from nlu.embedding_classifier import EmbeddingClassifier
    RESULTS.mkdir(parents=True, exist_ok=True)
    clf = EmbeddingClassifier(min_score=0.0, margin=0.0)
    sanity = embedder_sanity(clf.embedder)
    print("embedder check:", sanity)
    if not sanity["ok"]:
        raise SystemExit("EMBEDDER_CHECK_FAILED")
    dev = read_set(DEV_FILE)
    exts = [extract(r["question"]) for r in dev]
    scores = [clf.intent_scores(e.masked)[0] for e in exts]
    rows, best = [], None
    for min_score in MIN_GRID:
        for margin in MARGIN_GRID:
            clf.min_score, clf.margin = min_score, margin
            correct = sum(clf.classify(e, r["prev_intent"] or None, scores=s).label == r["intent"]
                          for r, e, s in zip(dev, exts, scores))
            acc = correct / len(dev)
            rows.append({"min_score": min_score, "margin": margin, "dev_accuracy": round(acc, 4)})
            key = (acc, min_score, margin)
            if best is None or key > best:
                best = key
    acc, min_score, margin = best
    with open(RESULTS / "embedding_tuning_dev.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    clf.min_score, clf.margin = min_score, margin
    detail = []
    for r, e, s in zip(dev, exts, scores):
        res = clf.classify(e, r["prev_intent"] or None, scores=s)
        detail.append({"id": r["id"], "question": r["question"], "gold": r["intent"], "predicted": res.label,
                       "score": res.score, "margin": res.margin, "best": res.best, "reason": res.reason})
    with open(RESULTS / "embedding_dev_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=detail[0].keys())
        w.writeheader()
        w.writerows(detail)
    rule = RuleClassifier()
    rule_acc = sum(rule.classify(e, r["prev_intent"] or None).label == r["intent"] for r, e in zip(dev, exts)) / len(dev)
    out = {"min_score": min_score, "margin": margin, "dev_accuracy": round(acc, 4),
           "rule_based_dev_accuracy": round(rule_acc, 4), "dev_items": len(dev), "embedder_check": sanity,
           "selection_rule": "highest dev accuracy; ties -> higher min_score, then higher margin"}
    (RESULTS / "embedding_thresholds.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    for d in detail:
        if d["predicted"] != d["gold"]:
            print(f"  dev miss {d['id']}: gold={d['gold']} predicted={d['predicted']} ({d['reason']})")
    print("TUNING_DONE")


# ------------------------------------------------------------------------------------------- testing
def confusion(gold, pred):
    m = np.zeros((len(LABELS), len(PRED_LABELS)), dtype=int)
    for g, p in zip(gold, pred):
        m[LABELS.index(g), PRED_LABELS.index(p)] += 1
    return m


def save_confusion(m, name, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(RESULTS / f"confusion_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted"] + PRED_LABELS)
        for label, row in zip(LABELS, m):
            w.writerow([label] + list(row))
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(PRED_LABELS)), [SHORT[l] for l in PRED_LABELS], rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), [SHORT[l] for l in LABELS])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black", fontsize=10)
    ax.set_xlabel("predicted intent")
    ax.set_ylabel("true intent")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
    plt.close(fig)


def evaluate(clf, rows, exts):
    preds, latencies, detail = [], [], []
    for r, e in zip(rows, exts):
        t0 = time.perf_counter()
        res = clf.classify(e, r["prev_intent"] or None)
        latencies.append(time.perf_counter() - t0)
        preds.append(res.label)
        detail.append({"id": r["id"], "category": r["category"], "question": r["question"], "gold": r["intent"],
                       "predicted": res.label, "correct": res.label == r["intent"], "followup": res.followup,
                       "score": res.score, "margin": res.margin, "reason": res.reason})
    gold = [r["intent"] for r in rows]
    correct = [p == g for p, g in zip(preds, gold)]
    answered = [p != REPHRASE for p in preds]
    by_cat, by_intent = defaultdict(list), defaultdict(list)
    for r, c in zip(rows, correct):
        by_cat[r["category"]].append(c)
        by_intent[r["intent"]].append(c)
    per_intent = {}
    for label in LABELS:
        tp = sum(1 for g, p in zip(gold, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, preds) if g == label and p != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_intent[label] = {"precision": round(prec, 3), "recall": round(rec, 3),
                             "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                             "support": tp + fn}
    metrics = {
        "accuracy": round(sum(correct) / len(rows), 4),
        "correct": int(sum(correct)), "items": len(rows),
        "asked_to_rephrase": int(len(rows) - sum(answered)),
        "accuracy_on_answered": round(sum(c for c, a in zip(correct, answered) if a) / max(1, sum(answered)), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_intent.values()])), 4),
        "accuracy_by_category": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_cat.items())},
        "accuracy_by_intent": {k: round(sum(v) / len(v), 3) for k, v in by_intent.items()},
        "per_intent": per_intent,
        "mean_latency_ms": round(1000 * float(np.mean(latencies)), 2),
    }
    return metrics, confusion(gold, preds), detail


MAX_EXAMPLE_OVERLAP = 0.75     # token Jaccard; 0.75+ means identical or one word apart


def example_overlap(rows, exts):
    """Brief 1.a: labelled questions must be phrased differently from the classifier examples."""
    from nlu.intent_examples import EXAMPLES
    examples = [t for texts in EXAMPLES.values() for t in texts]
    worst = []
    for r, e in zip(rows, exts):
        words = set(e.masked.split())
        best = max(examples, key=lambda x: len(words & set(x.split())) / len(words | set(x.split())))
        overlap = len(words & set(best.split())) / len(words | set(best.split()))
        worst.append((round(overlap, 3), r["id"], e.masked, best))
    return sorted(worst, reverse=True)


def test():
    digest = sha256(TEST_FILE)
    if digest != FROZEN_TEST_SHA256:
        raise SystemExit(f"TEST_SET_CHANGED: {digest} != frozen {FROZEN_TEST_SHA256}")
    from nlu.embedding_classifier import THRESHOLDS_FILE, EmbeddingClassifier
    if not THRESHOLDS_FILE.exists():
        raise SystemExit("Run --tune first: the embedding thresholds must come from the development set.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = read_set(TEST_FILE)
    exts = [extract(r["question"]) for r in rows]
    overlap = example_overlap(rows, exts)
    too_close = [o for o in overlap if o[0] >= MAX_EXAMPLE_OVERLAP]
    if too_close:
        raise SystemExit(f"TEST_QUESTIONS_TOO_CLOSE_TO_EXAMPLES: {too_close}")
    print(f"phrasing check: highest overlap between a test question and an example = {overlap[0][0]} "
          f"({overlap[0][1]}), limit {MAX_EXAMPLE_OVERLAP}")
    counts = Counter(r["intent"] for r in rows)
    assert len(rows) >= 50 and min(counts[l] for l in LABELS) >= 4, "brief: >= 50 questions, >= 4 per intent"
    results = {}
    classifiers = {"rule_based": RuleClassifier(), "embedding": EmbeddingClassifier()}
    for name, clf in classifiers.items():
        metrics, matrix, detail = evaluate(clf, rows, exts)
        results[name] = metrics
        title = f"{clf.name} - accuracy {metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['items']})"
        save_confusion(matrix, name, title)
        with open(RESULTS / f"predictions_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=detail[0].keys())
            w.writeheader()
            w.writerows(detail)
    acc_rule, acc_emb = results["rule_based"]["accuracy"], results["embedding"]["accuracy"]
    deployed = "embedding" if acc_emb > acc_rule else "rule_based"
    emb = classifiers["embedding"]
    summary = {
        "test_set": {"file": str(TEST_FILE.relative_to(ROOT)), "sha256": digest, "items": len(rows),
                     "per_intent": dict(counts), "categories": dict(Counter(r["category"] for r in rows))},
        "embedding_thresholds": {"min_score": emb.min_score, "margin": emb.margin},
        "results": results,
        "deployed": deployed,
        "deployment_rule": "higher test accuracy; tie -> rule-based",
        "phrasing_check": {"max_overlap": overlap[0][0], "closest": overlap[0][1:], "limit": MAX_EXAMPLE_OVERLAP},
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    (RESULTS / "intent_eval_results.json").write_text(json.dumps(summary, indent=2))
    for name, m in results.items():
        print(f"{name:11s} accuracy {m['accuracy']:.3f} ({m['correct']}/{m['items']}), macro-F1 {m['macro_f1']:.3f}, "
              f"asked to rephrase {m['asked_to_rephrase']}, mean latency {m['mean_latency_ms']} ms")
        print("            by category:", m["accuracy_by_category"])
    print("deployed:", deployed)
    print("TEST_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.tune:
        tune()
    if args.test:
        test()
    if not (args.tune or args.test):
        parser.print_help()
