"""The grounded-answer prompt (brief section 3.a) and the direct reading used when the model call fails.

The prompt has the three parts the brief asks for:
  * PERSONA  - the system message: the statistics desk of a Formula 1 fan website;
  * CONTEXT  - the user's question (and, for a follow-up or a clarification, the earlier question), the
               detected intent, the extracted entities, the retrieved rows and the scope notes;
  * TASK     - answer only from the context, quote numbers exactly, say when the context is insufficient,
               state the scope of the figures, add no count or name that is not in the context.
Three prompt styles; the CONTEXT and TASK are the same in all of them:
  zero      persona + context + task;
  few       worked examples (llm/fewshot.py) inside the same message, before the context (first run);
  few_chat  the same worked examples as earlier chat turns (an example context, then its answer), so the
            last message is exactly the zero-shot message. This is the before-and-after improvement: in the
            first run the "few" layout made gpt-oss-20b ask for the question instead of answering it and
            made ALLaM copy facts from the examples (docs/part_c_llm_layer.md).

The language model never runs when retrieval returned no rows: the app then shows the knowledge graph's
"no data" message instead (brief section 2.b), and an out-of-scope question never reaches retrieval.
"""

import json

from retrieval.definitions import SCOPE
from retrieval.templates import TEMPLATES

PERSONA = ("You are the statistics desk of a Formula 1 fan website. You answer fans' questions only from the "
           "race records you are given, like a careful sports statistician: friendly, short and exact.")

TASK_V1 = """Answer the QUESTION for a Formula 1 fan in 1 to 3 short sentences, using only the CONTEXT above.
Rules:
- Use only the facts in the results. Do not use your own knowledge of Formula 1, even if you think the
  results are incomplete or out of date.
- Quote every number exactly as it appears in the results (a rate such as 0.834 may be written as 83.4%).
  Do not calculate new totals, differences or averages.
- Do not add a count, a name, a race or a season that is not in the context.
- If the results do not contain what the question asks, say that the knowledge graph results do not
  contain it, and give only the related facts that are there.
- Finish with one short sentence on the scope of the figures, based on the scope notes (what the data
  covers and what it leaves out).
- The entities may come from earlier in the conversation (a follow-up); answer for those entities.
- Write plain sentences: no tables, no JSON, and do not mention templates, queries or columns."""

TASKS = {"v1": TASK_V1}
DEFAULT_VERSION = "v1"
EXAMPLES_HEADER = ("WORKED EXAMPLES (other questions with their context and a good answer; they show the style "
                   "only - never use their facts):")


def _value(v):
    if isinstance(v, float):
        if v != v:
            return None
        return round(v, 3)
    if isinstance(v, list):
        return [_value(x) for x in v]
    return v


def _result_parts(r):
    if isinstance(r, dict):
        name, rows, columns = r["template"], r["rows"], r.get("columns")
    else:                                     # retrieval.graph.TemplateResult
        name, rows, columns = r.name, r.rows, r.columns
    columns = list(columns or (rows[0].keys() if rows else []))
    return name, columns, rows


def build_context(question, intent, entities, results, earlier_question=None, clarified_by=None):
    """The CONTEXT part as a plain dict (also written to the turn log).

    `results` are the template results of one retrieval: retrieval.graph.TemplateResult objects (app) or
    dicts with `template` and `rows` (evaluation, from eval/results/qa_results.json).
    `earlier_question`: the previous question of a follow-up, or the question a clarification answered.
    `clarified_by`: the user's reply to a clarifying question ("Lewis").
    """
    ctx = {"question": question}
    if clarified_by is not None:
        ctx["conversation"] = (f"The user asked: \"{earlier_question}\". The assistant asked which one was "
                               f"meant, and the user answered: \"{clarified_by}\".")
        ctx["question"] = earlier_question
    elif earlier_question:
        ctx["conversation"] = (f"This is a follow-up. The previous question was: \"{earlier_question}\". "
                               "Entities the follow-up did not name were kept from it.")
    ctx["intent"] = intent
    ctx["entities"] = dict(entities or {})
    ctx["results"] = []
    scope_keys = []
    for r in results:
        name, columns, rows = _result_parts(r)
        t = TEMPLATES.get(name)
        ctx["results"].append({
            "template": name,
            "describes": t.answers if t else "",
            "columns": columns,
            "rows": [[_value(row.get(c)) for c in columns] for row in rows],
        })
        if t:
            scope_keys.extend(k for k in t.scope if k not in scope_keys)
    ctx["scope_notes"] = [SCOPE[k] for k in scope_keys]
    return ctx


def context_json(ctx):
    return json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))


STYLES = ("zero", "few", "few_chat")
DEFAULT_STYLE = "zero"      # the style the app uses (chosen from the evaluation)


def build_prompt(ctx, style=DEFAULT_STYLE, version=DEFAULT_VERSION, examples=None):
    """{"system": persona, ["turns": examples as chat turns,] "user": [examples] + CONTEXT + TASK}."""
    if style in ("few", "few_chat") and examples is None:
        from llm.fewshot import examples as load_examples
        examples = load_examples()
    if style == "few_chat":
        prompt = build_prompt(ctx, "zero", version)
        prompt["turns"] = [{"user": "CONTEXT (JSON):\n" + context_json(ex["context"]), "assistant": ex["answer"]}
                           for ex in examples]
        return prompt
    parts = []
    if style == "few":
        lines = [EXAMPLES_HEADER]
        for i, ex in enumerate(examples, 1):
            lines.append(f"\nExample {i}\nCONTEXT (JSON): {context_json(ex['context'])}\nANSWER: {ex['answer']}")
        parts.append("\n".join(lines))
    elif style != "zero":
        raise ValueError(f"unknown prompt style {style!r}")
    parts.append("CONTEXT (JSON):\n" + context_json(ctx))
    parts.append("TASK:\n" + TASKS[version])
    return {"system": PERSONA, "user": "\n\n".join(parts)}


# --------------------------------------------------------------------------------------------- fallback
MAX_ROWS_READ = 10


def _label(column):
    if column.endswith("_s"):
        return column[:-2].replace("_", " ") + " (s)"
    return column.replace("_", " ")


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v) or "none"
    return str(v)


def direct_reading(ctx):
    """The retrieved results read out without a language model (shown when the API call fails)."""
    lines = ["Here is what the knowledge graph returned:"]
    for r in ctx["results"]:
        cols, rows = r["columns"], r["rows"]
        if not rows:
            continue
        if len(rows) == 1:
            lines.append("- " + "; ".join(f"{_label(c)}: {_fmt(v)}" for c, v in zip(cols, rows[0])))
            continue
        lines.append(f"- {r['describes'] or r['template']} ({len(rows)} rows"
                     + (f", first {MAX_ROWS_READ} shown" if len(rows) > MAX_ROWS_READ else "") + "):")
        for row in rows[:MAX_ROWS_READ]:
            lines.append("  - " + "; ".join(f"{_label(c)}: {_fmt(v)}" for c, v in zip(cols, row)))
    if ctx.get("scope_notes"):
        lines.append("Scope: " + " ".join(ctx["scope_notes"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- the call
def answer(client, model, ctx, style=DEFAULT_STYLE, version=DEFAULT_VERSION):
    """Ask one model; returns {"model", "style", "prompt", "result", "text", "fallback", "user_message"}.

    `text` is what the chat shows: the model's answer, or the direct reading when the call failed (then
    `user_message` is "API connection error"). With no retrieved rows no model is called and `text` is the
    knowledge graph's "no data" message.
    """
    from llm.client import to_messages
    if not any(r["rows"] for r in ctx["results"]):
        # brief 2.b: no rows -> say so; the model is never asked to fill the gap
        from retrieval.graph import NO_DATA_MESSAGE
        return {"model": model, "style": style, "version": version, "prompt": None, "result": None,
                "text": NO_DATA_MESSAGE, "fallback": False, "user_message": None}
    prompt = build_prompt(ctx, style, version)
    result = client.chat(model, to_messages(prompt))
    return {"model": model, "style": style, "version": version, "prompt": prompt, "result": result,
            "text": result.text if result.ok else direct_reading(ctx), "fallback": not result.ok,
            "user_message": result.user_message}
