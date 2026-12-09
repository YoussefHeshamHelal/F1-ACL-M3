"""Summarise the qualitative sheet once both raters have filled it in by hand (brief section 6).

The sheet (eval/results/llm/<run>/qualitative_sheet.csv) has, for every answer, a 1-5 fluency score and a
causal-language flag (yes / no) from Rater 1 and Rater 2. This script joins it with the key file (which model
wrote each answer) and reports, per model: mean fluency per rater and overall, the share of answers flagged
as causal, and how far the two raters agree (exact, within one point, quadratic-weighted kappa).

Run from the project root:   python -m eval.score_sheet --run run1
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    with open(path, encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def weighted_kappa(a, b, k=5):
    """Quadratic-weighted Cohen's kappa for two lists of scores 1..k."""
    n = len(a)
    if n == 0:
        return None
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x - 1][y - 1] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return None if den == 0 else round(1 - num / den, 3)


def _score(v):
    v = (v or "").strip()
    return int(v) if v in {"1", "2", "3", "4", "5"} else None


def _flag(v):
    v = (v or "").strip().lower()
    return True if v in {"yes", "y", "1", "true"} else False if v in {"no", "n", "0", "false"} else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    args = ap.parse_args(argv)
    folder = os.path.join(ROOT, "eval", "results", "llm", args.run)
    sheet = _read(os.path.join(folder, "qualitative_sheet.csv"))
    key = {(k["sheet_item"], k["answer_code"]): k["model"] for k in _read(os.path.join(folder, "qualitative_sheet_key.csv"))}
    per = defaultdict(lambda: {"f1": [], "f2": [], "c1": [], "c2": []})
    blanks = 0
    for row in sheet:
        model = key[(row["sheet_item"], row["answer_code"])]
        f1, f2 = _score(row["fluency_rater1"]), _score(row["fluency_rater2"])
        c1, c2 = _flag(row["causal_rater1"]), _flag(row["causal_rater2"])
        if None in (f1, f2, c1, c2):
            blanks += 1
            continue
        for k, v in (("f1", f1), ("f2", f2), ("c1", c1), ("c2", c2)):
            per[model][k].append(v)
    if blanks:
        print(f"{blanks} of {len(sheet)} rows are not fully filled in (fluency 1-5 and causal yes/no for both "
              "raters); they are left out.")
    lines = ["| model | answers | fluency rater 1 | fluency rater 2 | fluency mean | causal rater 1 | "
             "causal rater 2 | same fluency | within 1 point | weighted kappa | same causal flag |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    all_a, all_b = [], []
    from llm.models import MODEL_IDS
    order = {m: i for i, m in enumerate(MODEL_IDS)}
    for model, d in sorted(per.items(), key=lambda kv: order.get(kv[0], len(order))):
        n = len(d["f1"])
        all_a += d["f1"]
        all_b += d["f2"]
        mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
        lines.append("| " + " | ".join(str(x) for x in [
            model, n, mean(d["f1"]), mean(d["f2"]), mean(d["f1"] + d["f2"]),
            sum(d["c1"]), sum(d["c2"]),
            mean([float(a == b) for a, b in zip(d["f1"], d["f2"])]),
            mean([float(abs(a - b) <= 1) for a, b in zip(d["f1"], d["f2"])]),
            weighted_kappa(d["f1"], d["f2"]),
            mean([float(a == b) for a, b in zip(d["c1"], d["c2"])])]) + " |")
    lines.append(f"\nAll answers: weighted kappa between the raters = {weighted_kappa(all_a, all_b)}")
    text = "\n".join(lines)
    with open(os.path.join(folder, "qualitative_summary.md"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
