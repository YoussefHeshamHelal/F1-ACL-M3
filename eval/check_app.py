"""Drive the real Streamlit app through every Part D requirement and check each one (brief section 5).

    python -m eval.check_app

Needs Neo4j running and the Groq keys in .env (one scenario removes the keys on purpose to show the
"API connection error" fallback). It uses Streamlit's own test runner (streamlit.testing.v1.AppTest), so the
app runs exactly as in the browser, without a browser. The turns are logged to
eval/results/app_logs/sample_turns.jsonl (the committed sample of the turn log) and the checks to
eval/results/app_logs/check_app.md. Prints APP_OK when every check passes.
"""

import json
import re
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "eval", "results", "app_logs")
LOG = os.path.join(OUT_DIR, "sample_turns.jsonl")
APP = os.path.join(ROOT, "app.py")
KEY_VARS = ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3")

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def new_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    return at


sent = []


def say(at, text):
    sent.append(text)
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def last_entry(at):
    return at.session_state["chat"].messages[-1]


def cache(at):
    return at.session_state["chat"].cache()


def texts(at):
    return [m.value for m in at.markdown]


def chat_scenarios():
    at = new_app()
    check("app starts without an exception", not at.exception)
    check("two model pickers default to the deployed pair",
          (at.sidebar.selectbox(key="model_a").value, at.sidebar.selectbox(key="model_b").value)
          == ("openai/gpt-oss-120b", "qwen/qwen3.8-27b"))

    # 1. clarifying question in the same thread, then the answer
    say(at, "How many wins did Hamilton have at Silverstone before 2020?")
    e = last_entry(at)
    check("ambiguous name -> clarifying question shown in the thread",
          e["kind"] == "clarify" and "Lewis Hamilton" in e["text"], e["text"][:120])
    check("no retrieval trace for a clarifying question", e["trace"] is None)
    say(at, "Lewis")
    e = last_entry(at)
    roles = [m["role"] for m in at.session_state["chat"].messages]
    check("the reply to the clarification is answered, same thread",
          e["kind"] == "answer" and roles == ["user", "assistant", "user", "assistant"], str(roles))
    check("context of the answer names the original question",
          e["trace"]["clarified"] and e["trace"]["question"].startswith("How many wins did Hamilton"))
    labels = [m.value for m in at.markdown if m.value.startswith("**`")]
    check("two answers side by side, each labelled with its model id",
          len(e["answers"]) == 2 and "**`openai/gpt-oss-120b`**" in labels and "**`qwen/qwen3.8-27b`**" in labels)
    check("both answers ok", all(not a["fallback"] for a in e["answers"]),
          str([a["user_message"] for a in e["answers"]]))

    # 2. follow-ups and the entity cache
    say(at, "How many points did Fernando Alonso score in 2019?")
    check("cache after a new question", cache(at).get("driver") == "Fernando Alonso" and cache(at).get("season") == "2019",
          str(cache(at)))
    say(at, "And in 2020?")
    e = last_entry(at)
    check("'And in 2020?' keeps the driver and replaces the season",
          e["trace"]["followup"] and e["trace"]["entities"].get("driver") == "Fernando Alonso"
          and e["trace"]["entities"].get("season") == "2020", str(e["trace"]["entities"]))
    side = [d.value.to_dict("records") for d in at.sidebar.dataframe]
    check("the entity cache is shown in the interface (sidebar)",
          side and {"slot": "season", "value": "2020"} in side[0] and
          {"slot": "driver", "value": "Fernando Alonso"} in side[0], str(side))
    say(at, "What about Norris?")
    e = last_entry(at)
    check("'What about Norris?' keeps the season and replaces the driver",
          e["trace"]["entities"].get("driver") == "Lando Norris" and e["trace"]["entities"].get("season") == "2020",
          str(e["trace"]["entities"]))
    before = dict(cache(at))

    # 3. out-of-domain refusals: no trace, cache unchanged
    for q in ("What is the capital of France?", "What tyres did Lewis Hamilton use at the 2021 British Grand Prix?"):
        say(at, q)
        e = last_entry(at)
        check(f"out of scope refused without a trace: {q}",
              e["kind"] == "out_of_scope" and e["trace"] is None and "don't have the knowledge" in e["text"])
    n_exp = len(at.expander)
    check("refusals add no retrieval-trace expander", n_exp == sum(
        1 for m in at.session_state["chat"].messages if m["role"] == "assistant" and m.get("trace") is not None
        and m["kind"] in ("answer", "no_data", "prediction")))
    check("an out-of-domain question does not clear the cache", cache(at) == before, f"{before} -> {cache(at)}")
    say(at, "How many points did he score in 2019?")
    e = last_entry(at)
    check("'he' reuses the cached driver after the refusals",
          e["trace"]["entities"].get("driver") == "Lando Norris", str(e["trace"]["entities"]))

    # 4. graphical trace: drawing, node table, edge table, statements, Cypher, parameters, raw results
    say(at, "Who won the 2019 German Grand Prix?")
    e = last_entry(at)
    r = e["trace"]["results"][0]
    check("graphical result has a subgraph", r["graphical"] and r["subgraph"] and r["subgraph"]["nodes"])
    check("subgraph drawn (graphviz chart)", len(at.get("graphviz_chart")) >= 1)
    md = texts(at)
    check("node table, edge table and relationship statements shown",
          "Nodes" in md and "Edges" in md and "Relationship statements" in md)
    codes = [c.value for c in at.code]
    check("relationship statement (Result)-[:BY_DRIVER]->(Driver) shown",
          any("(Result)-[:BY_DRIVER]->(Driver)" in c for c in codes))
    check("Cypher query shown", any("MATCH" in c for c in codes))
    check("parameters and raw results shown (JSON)", len(at.json) >= 2)

    # 5. non-graphical: the value only
    say(at, "How reliable was Williams between 2014 and 2021?")
    e = last_entry(at)
    r = e["trace"]["results"][0]
    check("non-graphical result: value table, no subgraph", not r["graphical"] and r["subgraph"] is None
          and e["kind"] == "answer")

    # 6. empty result: no-data message, no model call
    say(at, "How many points did Lando Norris score in 2015?")
    e = last_entry(at)
    check("empty result -> 'no data' message, no model answer",
          e["kind"] == "no_data" and e["text"] == "The knowledge graph has no data for that question."
          and not e["answers"])

    # 7. prediction request from the chat
    say(at, "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th")
    check("podium_prediction switches to the prediction view", at.session_state["view"] == "Prediction")
    return at


def prediction_scenarios(at):
    ni = {n.key: n for n in at.number_input}
    check("grid slot from the message is pre-filled", ni["f_grid_f"].value == 17)
    caps = [c.value for c in at.caption]
    check("message value marked 'from your message'", "from your message" in caps)
    css = "".join(m.value for m in at.markdown if m.value.startswith("<style>"))
    check("defaults shown in gray, the message value not", ".st-key-f_drv_elo input" in css
          and ".st-key-f_grid_f input" not in css)
    check("read-only derived fields are disabled", ni["f_grid_penalty_d"].disabled and
          ni["f_years_since_reg_change"].disabled)
    from prediction.model import PodiumModel
    lo, hi = PodiumModel().valid_range("grid_f")
    check("each field shows its valid range from the data (caption and help)",
          f"valid range {lo:g} to {hi:g}" in caps and "Valid range" in (ni["f_grid_f"].help or ""),
          f"{lo:g}-{hi:g}")
    check("number inputs have a step and a unit in the label", ni["f_drv_age"].step == 0.1
          and "(years)" in ni["f_drv_age"].label)
    predict(at)
    metrics = {m.label: m.value for m in at.metric}
    check("probability, predicted class and actual finish shown",
          {"Podium probability", "Predicted class", "Actual finish"} <= set(metrics), str(metrics))
    check("actual finish of Verstappen at the 2024 São Paulo GP is P1", metrics.get("Actual finish") == "P1",
          str(metrics))
    check("SHAP plot shown beside the explanation", len(at.get("imgs")) >= 1 or len(at.get("image")) >= 1)
    p = at.session_state["pred"]
    check("explanation written by the explanation model", p["explanation"]["model"] == "qwen/qwen3.8-27b"
          and not p["explanation"]["fallback"], str(p["explanation"].get("user_message")))
    check("pre-race graph facts used", len(p["graph_facts"]) >= 1)

    # Norris, 2024 Abu Dhabi: the Milestone 1 check value
    say_to_chat(at, "Predict Lando Norris at the 2024 Abu Dhabi Grand Prix")
    predict(at)
    p = at.session_state["pred"]
    check("Milestone 1 check value: Norris 2024 Abu Dhabi = 0.7274", round(p["prediction"].probability, 4) == 0.7274,
          f"{p['prediction'].probability:.4f}")
    check("explanation written for the Norris case too", not p["explanation"]["fallback"],
          str(p["explanation"].get("user_message")))

    # an edited field turns from gray to the user's value
    at.number_input(key="f_drv_elo").set_value(1700.0).run()
    caps = [c.value for c in at.caption]
    css = "".join(m.value for m in at.markdown if m.value.startswith("<style>"))
    check("an edited field is no longer gray and is marked 'your value'",
          "your value" in caps and ".st-key-f_drv_elo input" not in css)
    check("a stale result is flagged after an edit", any("changed since this result" in i.value for i in at.info))

    # manual entry: typical values, then a missing value and an out-of-range value are refused
    [b for b in at.button if b.label == "Fill every field with typical values"][0].click().run()
    at.checkbox(key="nh_drv_champ_pos").uncheck().run()
    at.number_input(key="f_drv_champ_pos").set_value(None).run()
    at.number_input(key="f_drv_age").set_value(99.0).run()
    predict(at, paced=False)
    errs = " ".join(e.value for e in at.error)
    check("missing value refused with a clear message", "Driver's championship position before the race: a value "
          "is required" in errs, errs[:200])
    check("out-of-range value refused with its valid range", "Driver's age on race day: 99 is outside the valid range"
          in errs, errs[:200])
    check("no probability when refused", not [m for m in at.metric if m.label == "Podium probability"])
    at.number_input(key="f_drv_age").set_value(25.0).run()
    at.checkbox(key="nh_drv_champ_pos").check().run()
    predict(at)
    check("manual entry with 'no history' ticked is scored",
          [m for m in at.metric if m.label == "Podium probability"] and not at.error, " ".join(e.value for e in at.error)[:300])

    # the form survives a trip to the chat view and back
    at.number_input(key="f_drv_elo").set_value(1650.0).run()
    at.sidebar.radio(key="view").set_value("Chat").run()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    check("form values kept after switching views", at.number_input(key="f_drv_elo").value == 1650.0,
          str(at.number_input(key="f_drv_elo").value))


_last_scored = [0.0]


def predict(at, paced=True):
    """Press Predict. Scored predictions are a minute apart, as a person would press them: the free plan
    allows qwen3.8-27b 7,000 input tokens a minute and one explanation prompt is about 2,600 tokens."""
    import time
    if paced:
        wait = 60 - (time.time() - _last_scored[0])
        if wait > 0:
            time.sleep(wait)
        _last_scored[0] = time.time()
    [b for b in at.button if b.label == "Predict"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]


def say_to_chat(at, text):
    at.sidebar.radio(key="view").set_value("Chat").run()
    say(at, text)


def failure_scenario():
    """No API key: both columns show 'API connection error' and the direct reading of the rows."""
    import streamlit as st
    saved = {k: os.environ.get(k) for k in KEY_VARS}
    for k in KEY_VARS:
        os.environ[k] = ""                    # load_dotenv does not override variables that are already set
    st.cache_resource.clear()
    try:
        at = new_app()
        say(at, "How many podiums did Charles Leclerc get in 2022?")
        e = last_entry(at)
        check("missing key: both columns show 'API connection error'",
              len(e["answers"]) == 2 and all(a["user_message"] == "API connection error" for a in e["answers"]))
        check("missing key: both columns show the direct reading of the rows",
              all(a["text"].startswith("Here is what the knowledge graph returned") and "Podiums: 11" in a["text"]
                  for a in e["answers"]), e["answers"][0]["text"][:200])
        errs = [x.value for x in at.error]
        check("the only failure text shown is 'API connection error'", errs and set(errs) == {"API connection error"},
              str(errs))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        st.cache_resource.clear()


def log_checks():
    with open(LOG, encoding="utf-8") as handle:
        recs = [json.loads(line) for line in handle]
    chat = [r for r in recs if r["type"] == "chat"]
    answered = [r for r in chat if r.get("answers")]
    need = ("message", "intent", "entities", "templates", "context")
    per_model = ("prompt", "answer", "model", "latency_s", "input_tokens", "output_tokens")
    check("every chat turn is logged", [r["message"] for r in chat] == sent, f"{len(chat)} logged, {len(sent)} sent")
    check("answered turns log message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, "
          "tokens", answered and all(all(k in r for k in need) and r["templates"][0]["cypher"]
                                     and "rows" in r["templates"][0]
                                     and all(all(k in a for k in per_model) for a in r["answers"])
                                     for r in answered))
    check("predictions are logged (scored and refused)",
          {"scored", "refused"} <= {r.get("status") for r in recs if r["type"] == "prediction"})
    with open(LOG, encoding="utf-8") as handle:
        raw = handle.read()
    check("no API key and no account id in the log", ("gsk" + "_") not in raw and not re.search(r"\borg_[A-Za-z0-9]{6,}", raw))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    os.environ["F1_APP_LOG"] = LOG
    at = chat_scenarios()
    prediction_scenarios(at)
    failure_scenario()
    log_checks()
    failed = [c for c in checks if not c[1]]
    lines = ["# App check (`python -m eval.check_app`)", "",
             f"{len(checks) - len(failed)} of {len(checks)} checks passed. Turn log: `sample_turns.jsonl`.", "",
             "| Check | Result |", "|---|---|"]
    lines += [f"| {n} | {'pass' if ok else 'FAIL: ' + d} |" for n, ok, d in checks]
    with open(os.path.join(OUT_DIR, "check_app.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    print("APP_OK" if not failed else "APP_FAILED")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
