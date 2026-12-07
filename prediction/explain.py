"""Build the explanation context and prompt for one podium prediction (brief section 4.c).

The prompt receives only facts:
  * the feature values of the scored row (with plain-English labels),
  * the strongest positive and negative SHAP contributions (probability points, live for this row),
  * the LIME rules for the same row (a second view; Milestone 1 compared the two),
  * the Milestone 1 global SHAP findings,
  * pre-race graph facts from the Cypher templates, restricted to races strictly before the scored race.
The language model only turns these facts into sentences. It must not present a contribution as a cause
and must not add a feature, value or fact that is not in the context. `fallback_text` gives the same
facts as plain sentences when the language-model call fails.
"""

import json

from prediction.feature_info import FEATURES as INFO, GLOBAL_SHAP_GROUP_SHARE, GLOBAL_SHAP_NOTES

TOP_K = 5


def _fmt(v):
    if v is None:
        return "no history"
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.3f}".rstrip("0").rstrip(".")


def build_context(prediction, base_value, contributions, lime_result, graph_facts, race_context):
    """A plain dict, also saved in the log; `graph_facts` is a list of {template, rows, cypher, params}."""
    pos = [c for c in contributions if c[2] > 0][:TOP_K]
    neg = [c for c in contributions if c[2] < 0][:TOP_K]
    def item(f, v, c):
        return {"feature": f, "label": INFO[f]["label"], "value": _fmt(v), "contribution": round(float(c), 4)}
    ctx = race_context
    return {
        "driver": ctx.driver, "race": ctx.race_label, "team": ctx.constructor, "circuit": ctx.circuit,
        "probability": round(prediction.probability, 4), "threshold": round(prediction.threshold, 4),
        "predicted_class": "podium" if prediction.podium else "no podium",
        "base_value": round(base_value, 4),
        "pushed_up": [item(*c) for c in pos],
        "pushed_down": [item(*c) for c in neg],
        "feature_values": {INFO[f]["label"]: _fmt(prediction.record.get(f)) for f in prediction.record},
        "lime": [{"rule": r, "weight": round(w, 4)} for r, w in lime_result["weights"]] if lime_result else [],
        "global_importance": {"group_share_of_mean_abs_shap": GLOBAL_SHAP_GROUP_SHARE, "notes": GLOBAL_SHAP_NOTES},
        "graph_facts": [{"template": g["template"], "rows": g["rows"]} for g in graph_facts],
        "warnings": prediction.warnings,
    }


PERSONA = ("You are the race-data analyst of a Formula 1 fan website. You explain what a statistical podium "
           "model said about one driver before one race, in friendly, plain English for fans who are not data "
           "scientists.")

TASK = """Write the explanation in 2 short paragraphs (at most 150 words in total):
1. State the predicted podium probability as a percentage and the predicted class (podium if the probability
   is at least the threshold, otherwise no podium).
2. Say which features pushed the probability up and which pushed it down, and by roughly how much, using the
   contributions in percentage points (for example "+11 points"). Use the feature labels, not the codes.
3. Where they help, add the pre-race graph facts (only races before this one) and the global importance.
Rules:
- Use only the facts in the context. Do not add a feature, a value, a race or a fact that is not there.
- A contribution shows what the model relies on. Never say a feature caused, guaranteed or will lead to a
  podium; say "the model gives weight to", "pushed the estimate up", or similar.
- If there are warnings, mention them in one short sentence."""


# Part C before-and-after (docs/part_c_llm_layer.md): in the first run the explanations often left out one of
# the three largest contributions, so version 2 asks for them first. Everything else is unchanged.
TASK_V2 = TASK.replace(
    "2. Say which features pushed the probability up and which pushed it down, and by roughly how much, using the\n"
    "   contributions in percentage points (for example \"+11 points\"). Use the feature labels, not the codes.",
    "2. First name the three features with the largest contributions in size (up or down), each with its\n"
    "   contribution in percentage points (for example \"+11 points\"). Then say which other features pushed the\n"
    "   probability up and which pushed it down, and by roughly how much. Use the feature labels, not the codes.")
TASKS = {"v1": TASK, "v2": TASK_V2}
PROMPT_VERSION = "v2"        # the version the app uses (chosen from the Part C evaluation)


def build_prompt(context, version=None):
    return {
        "system": PERSONA,
        "user": "CONTEXT (JSON):\n" + json.dumps(context, ensure_ascii=False, indent=1) + "\n\nTASK:\n"
                + TASKS[version or PROMPT_VERSION],
    }


def fallback_text(context):
    """The same facts without a language model (used when the API call fails)."""
    def pts(c):
        return f"{c['contribution'] * 100:+.1f} points"
    up = ", ".join(f"{c['label']} ({c['value']}, {pts(c)})" for c in context["pushed_up"]) or "none"
    down = ", ".join(f"{c['label']} ({c['value']}, {pts(c)})" for c in context["pushed_down"]) or "none"
    lines = [
        f"The model gives {context['driver']} a {context['probability']:.0%} podium probability for the "
        f"{context['race'] or 'race'}: predicted {context['predicted_class']} (threshold "
        f"{context['threshold']:.0%}; the average prediction is {context['base_value']:.0%}).",
        f"Pushed the estimate up: {up}.",
        f"Pushed it down: {down}.",
        "These are the features the model relies on for this row, not causes of the result.",
    ]
    lines.extend(context["warnings"])
    return "\n".join(lines)
