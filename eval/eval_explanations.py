"""Score the driver-and-race explanation cases (eval/explanation_cases.csv) with the saved model.

For every case: the chat-style pre-fill (real pre-race values), the prediction, the live SHAP and LIME
explanations, and the pre-race graph facts. Checks:
  * the saved model reproduces the Milestone 1 notebook's check probabilities (meta.json `checks`);
  * SHAP adds up: base value + sum of contributions = predicted probability;
  * every graph fact comes from a race strictly before the scored race (the templates filter on the date);
  * LIME agrees with SHAP on direction for the features both rank in their top 10 (reported, not required).
The explanation context and the fallback text are saved for the language-model comparison (Part C).

Run from the project root:
    python -m eval.eval_explanations               (graph facts from Neo4j)
    python -m eval.eval_explanations --reference   (graph facts from the pandas templates, no Neo4j)
"""

import argparse
import csv
import json
import os
import sys

from prediction.model import PodiumModel
from prediction.prefill import RaceInfo, prefill
from prediction.service import score_and_explain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, "eval", "explanation_cases.csv")
OUT = os.path.join(ROOT, "eval", "results", "explanation_cases.json")
FIG_DIR = os.path.join(ROOT, "eval", "results", "explanation_plots")


def runner_for(reference):
    if reference:
        from eval.template_reference import Reference
        ref = Reference()
        return (lambda call: getattr(ref, call.name)(call.params)), (lambda: None)
    from retrieval.graph import Graph
    graph = Graph.from_config()
    return (lambda call: graph.run_call(call).rows), graph.close


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    model, info = PodiumModel(), RaceInfo()
    run, close = runner_for(args.reference)
    checks = {(c["raceId"], c["driverId"]): c["p_podium"] for c in model.meta["checks"]}
    os.makedirs(FIG_DIR, exist_ok=True)
    out, problems = [], []
    try:
        with open(CASES, encoding="utf-8") as handle:
            cases = list(csv.DictReader(handle))
        for case in cases:
            rid, did = int(case["race_id"]), int(case["driver_id"])
            pf = prefill(model, info, did, rid)
            res = score_and_explain(model, pf.record, pf.no_history, pf.context, runner=run)
            p = res["prediction"]
            additivity = abs(res["base_value"] + sum(c[2] for c in res["contributions"]) - p.probability)
            if additivity > 1e-6:
                problems.append(f"{case['id']}: SHAP does not add up ({additivity:.2e})")
            if (rid, did) in checks and abs(round(p.probability, 4) - checks[(rid, did)]) > 1e-4:
                problems.append(f"{case['id']}: probability {p.probability:.4f} differs from Milestone 1 "
                                f"{checks[(rid, did)]}")
            shap_top = {c[0]: c[2] for c in res["contributions"][:10]}
            lime_top = dict(res["lime"]["features"])
            both = set(shap_top) & set(lime_top)
            agree = sum((shap_top[f] > 0) == (lime_top[f] > 0) for f in both)
            if not args.no_plots:
                title = f"{pf.context.driver}, {pf.context.race_label}"
                model.shap_figure(p.record, f"SHAP - {title}").savefig(
                    os.path.join(FIG_DIR, f"{case['id']}_shap.png"), dpi=110, bbox_inches="tight")
                model.lime_figure(res["lime"], f"LIME - {title}").savefig(
                    os.path.join(FIG_DIR, f"{case['id']}_lime.png"), dpi=110, bbox_inches="tight")
                import matplotlib.pyplot as plt
                plt.close("all")
            print(f"{case['id']} {case['label']:<44} p={p.probability:.4f} "
                  f"{'PODIUM' if p.podium else 'no podium':<9} actual {pf.context.actual_finish:<30} "
                  f"LIME/SHAP same direction {agree}/{len(both)}  facts={[len(g['rows']) for g in res['graph_facts']]}")
            out.append({"id": case["id"], "label": case["label"], "why": case["why"],
                        "actual_finish": pf.context.actual_finish, "actual_podium": pf.context.actual_podium,
                        "probability": p.probability, "predicted_podium": p.podium,
                        "shap_additivity_error": additivity, "lime_fit_r2": res["lime"]["score"],
                        "lime_shap_same_direction": [agree, len(both)],
                        "context": res["context"], "prompt": res["prompt"], "fallback": res["fallback"]})
    finally:
        close()
    calls = [o["predicted_podium"] for o in out]
    if not (any(calls) and not all(calls)):
        problems.append("the cases need at least one predicted podium and one predicted non-podium")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1, ensure_ascii=False, default=str)
    print(f"\n{len(out)} cases: {sum(calls)} predicted podium, {len(calls) - sum(calls)} predicted no podium")
    for pr in problems:
        print("PROBLEM:", pr)
    print("EXPLANATION_CASES_OK" if not problems else "EXPLANATION_CASES_FAILED")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
