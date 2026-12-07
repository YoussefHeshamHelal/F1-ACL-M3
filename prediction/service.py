"""One call that the app and the evaluation share: score a row and gather its explanation facts."""

from prediction.explain import build_context, build_prompt, fallback_text
from retrieval.router import pre_race_calls


def graph_facts(runner, ctx):
    """Pre-race facts from the Cypher templates; only races strictly before the scored race.

    `runner(call)` returns the rows of one template call (Neo4j in the app, pandas in offline tests).
    Without a known race date (a race after 2024) or team, the facts that need them are skipped.
    """
    if ctx.date is None or ctx.driver_id is None:
        return []
    facts = []
    for call in pre_race_calls(ctx.driver_id, ctx.constructor_id, ctx.circuit_id, ctx.year, ctx.date):
        if any(call.params.get(k) is None for k in ("driver", "circuit", "season", "constructor")
               if k in call.params):
            continue
        rows = runner(call)
        facts.append({"template": call.name, "params": {k: v for k, v in call.params.items() if k != "mechanical"},
                      "cypher": call.template.cypher.strip(), "rows": rows})
    return facts


def score_and_explain(model, record, no_history, ctx, runner=None, with_lime=True):
    pred = model.predict(record, no_history)
    base, contribs = model.contributions(pred.record)
    lime_result = model.lime(pred.record) if with_lime else None
    facts = graph_facts(runner, ctx) if runner else []
    context = build_context(pred, base, contribs, lime_result, facts, ctx)
    return {"prediction": pred, "base_value": base, "contributions": contribs, "lime": lime_result,
            "graph_facts": facts, "context": context, "prompt": build_prompt(context),
            "fallback": fallback_text(context)}
