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
    """Send a chat message. Messages are 7 s apart, as a person would type them: on the free plan qwen3.8-27b
    takes 7,000 input tokens a minute and each answered question sends it about 650."""
    import time
    time.sleep(7)
    sent.append(text)
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def last_entry(at):
    return at.session_state["chat"].messages[-1]


def cache(at):
    return at.session_state["chat"].cache()


def styles(at):
    """The CSS of the gray defaults (st.html)."""
    return "".join(h.proto.body for h in at.get("html"))


def switch(at, view):
    """Open the Chat or the Prediction tab, as a click on the tab does."""
    at.session_state["view"] = view
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def field_help(at, f):
    """The help of a feature's label: its definition, valid range and where the value comes from."""
    label = at.number_input(key=f"f_{f}").label
    return [m.proto.help for m in at.markdown if m.value == label][0]


def texts(at):
    return [m.value for m in at.markdown]


def example_scenario():
    """The start screen: a clicked example question is answered like a typed one, and the examples go away."""
    import time
    at = new_app()
    pills = at.pills
    check("the start screen offers example questions", len(pills) == 1 and len(pills[0].options) >= 4)
    q = "How reliable was Williams between 2014 and 2021?"
    time.sleep(7)
    sent.append(q)
    pills[0].set_value(q).run()
    msgs = at.session_state["chat"].messages
    check("a clicked example question is sent once and answered like a typed one, and the examples disappear",
          not at.exception and [m.get("text") for m in msgs if m["role"] == "user"] == [q]
          and msgs[-1]["kind"] == "answer" and not at.pills, str([m.get("kind") for m in msgs]))


def chat_scenarios():
    at = new_app()
    check("app starts without an exception", not at.exception)
    check("two model pickers default to the deployed pair",
          (at.sidebar.selectbox(key="model_a").value, at.sidebar.selectbox(key="model_b").value)
          == ("openai/gpt-oss-120b", "qwen/qwen3.8-27b"))

    # 0. a first message the classifier cannot place: ask to rephrase, no trace. (Later in a conversation a
    #    bare name is a follow-up of the cached intent, as the brief asks.)
    say(at, "Hamilton")
    e = last_entry(at)
    check("unclear first message -> ask to rephrase, no trace", e["kind"] == "rephrase" and e["trace"] is None,
          e["kind"])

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
          e["kind"] == "answer" and roles[-4:] == ["user", "assistant", "user", "assistant"], str(roles))
    check("context of the answer names the original question",
          e["trace"]["clarified"] and e["trace"]["question"].startswith("How many wins did Hamilton"))
    badges = " ".join(m.value for m in at.markdown if "-badge[" in m.value)
    check("two answers side by side, each labelled with its model id",
          len(e["answers"]) == 2 and "[openai/gpt-oss-120b]" in badges and "[qwen/qwen3.8-27b]" in badges)
    check("both answers ok", all(not a["fallback"] for a in e["answers"]),
          str([a["user_message"] for a in e["answers"]]))

    # 2. follow-ups and the entity cache
    say(at, "How many points did Carlos Sainz score in 2019?")
    check("cache after a new question", cache(at).get("driver") == "Carlos Sainz" and cache(at).get("season") == "2019",
          str(cache(at)))
    say(at, "And in 2020?")
    e = last_entry(at)
    check("'And in 2020?' keeps the driver and replaces the season (and nothing else)",
          e["kind"] == "answer" and e["trace"]["followup"]
          and e["trace"]["entities"] == {"driver": "Carlos Sainz", "season": "2020"},
          str(e["trace"]["entities"]))
    side = [d.value.to_dict("records") for d in at.sidebar.dataframe]
    check("the entity cache is shown in the interface (sidebar)",
          side and {"slot": "season", "value": "2020"} in side[0] and
          {"slot": "driver", "value": "Carlos Sainz"} in side[0], str(side))
    say(at, "What about Norris?")
    e = last_entry(at)
    check("'What about Norris?' keeps the season and replaces the driver (and nothing else)",
          e["trace"]["entities"] == {"driver": "Lando Norris", "season": "2020"}, str(e["trace"]["entities"]))
    before = dict(cache(at))

    # 3. out-of-domain refusals: no trace, cache unchanged
    for q in ("What is the capital of France?", "What tyres did Lewis Hamilton use at the 2021 British Grand Prix?"):
        say(at, q)
        e = last_entry(at)
        check(f"out of scope refused without a trace: {q}",
              e["kind"] == "out_of_scope" and e["trace"] is None and "don't have the knowledge" in e["text"])
    n_exp = len([x for x in at.expander if x.label == "Retrieval trace"])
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
          {"**Nodes**", "**Edges**", "**Relationship statements**"} <= set(md))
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

    # 6b. a bare year as a follow-up ("2021?") reuses the cached driver (brief 1.b)
    say(at, "How many points did Lewis Hamilton score in 2019?")
    say(at, "2021?")
    e = last_entry(at)
    check("'2021?' reuses the cached driver and replaces the season (no entity of older questions)",
          e["kind"] == "answer" and e["trace"]["entities"] == {"driver": "Lewis Hamilton", "season": "2021"},
          str(e["trace"]["entities"]))

    # 6c. a driver-to-team switch asks first; "yes" answers the team question as a follow-up
    say(at, "What about Ferrari?")
    e = last_entry(at)
    check("'What about Ferrari?' after a driver question asks before switching",
          e["kind"] == "clarify" and "(yes / no)" in e["text"])
    say(at, "yes")
    e = last_entry(at)
    check("'yes' gives the team answer", e["kind"] == "answer" and e["trace"]["intent"] == "constructor_season_stats"
          and e["trace"]["entities"].get("constructor") == "Ferrari", str(e["trace"]["entities"]))

    # 6d. renamed team: the clarification uses the Milestone 1 lineage
    say(at, "How reliable was Alpine in 2015?")
    e = last_entry(at)
    check("renamed team -> clarifying question naming the 2015 team", e["kind"] == "clarify" and "Lotus F1" in e["text"],
          e["text"][:150])
    say(at, "yes")
    e = last_entry(at)
    check("'yes' answers for Lotus F1", e["kind"] == "answer" and e["trace"]["entities"].get("constructor") == "Lotus F1",
          str(e["trace"]["entities"]))

    # 6f. changing the models: model B never offers model A; the next answer uses the new pair
    at.sidebar.selectbox(key="model_a").set_value("openai/gpt-oss-20b").run()
    check("model B does not offer the model chosen as A",
          "openai/gpt-oss-20b" not in at.sidebar.selectbox(key="model_b").options)
    say(at, "Who won the 2021 Monaco Grand Prix?")
    e = last_entry(at)
    check("a second race question uses its own race, not the cached one",
          e["trace"]["entities"].get("race") == "2021 Monaco Grand Prix", str(e["trace"]["entities"]))
    check("answers are labelled with the newly chosen models",
          [a["model"] for a in e["answers"]] == ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
          str([a["model"] for a in e["answers"]]))
    at.sidebar.selectbox(key="model_a").set_value("openai/gpt-oss-120b").run()

    # 6g. a prediction for a race that was not held asks, and does not open the prediction view
    say(at, "Predict Lando Norris at the 2025 Miami Grand Prix")
    e = last_entry(at)
    check("prediction for a race not in the data -> clarifying question, view stays on the chat",
          e["kind"] == "clarify" and at.session_state["view"] == "Chat", e["text"][:120])
    say(at, "2024")
    check("answering it with a year opens the prediction view for that race",
          at.session_state["view"] == "Prediction" and at.session_state["form"].context.race_label == "2024 Miami Grand Prix")
    switch(at, "Chat")

    # 7. prediction request from the chat
    say(at, "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th")
    check("podium_prediction switches to the prediction view", at.session_state["view"] == "Prediction")
    return at


def prediction_scenarios(at):
    ni = {n.key: n for n in at.number_input}
    check("grid slot from the message is pre-filled", ni["f_grid_f"].value == 17)
    check("message value marked 'from your message'", "Source: from your message." in field_help(at, "grid_f"))
    css = styles(at)
    check("defaults shown in gray, the message value not", ".st-key-f_drv_elo input" in css
          and ".st-key-f_grid_f input" not in css)
    check("read-only derived fields are disabled", ni["f_grid_penalty_d"].disabled and
          ni["f_years_since_reg_change"].disabled)
    from prediction.model import PodiumModel
    lo, hi = PodiumModel().valid_range("grid_f")
    check("each field shows its valid range from the data (field help)",
          f"Valid range: {lo:g} to {hi:g}" in field_help(at, "grid_f"), f"{lo:g}-{hi:g}")
    check("number inputs have a step, the unit in the help and the scale in the label", ni["f_drv_age"].step == 0.1
          and "Unit: years." in field_help(at, "drv_age") and ni["f_drv_form_podium"].label.endswith("(0-1)"))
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
    css = styles(at)
    check("an edited field is no longer gray and is marked 'your value'",
          "Source: your value." in field_help(at, "drv_elo") and ".st-key-f_drv_elo input" not in css)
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
    switch(at, "Chat")
    switch(at, "Prediction")
    check("form values kept after switching views", at.number_input(key="f_drv_elo").value == 1650.0,
          str(at.number_input(key="f_drv_elo").value))

    # a driver and race chosen in the form itself (manual input mode, real pre-race values)
    from prediction.prefill import RaceInfo
    races = RaceInfo().races
    monaco = int(races[(races["year"] == 2024) & (races["name"] == "Monaco Grand Prix")]["raceId"].iloc[0])
    at.selectbox(key="pick_year").set_value(2024).run()
    at.selectbox(key="pick_race").set_value(monaco).run()
    at.selectbox(key="pick_driver").set_value(844).run()
    [b for b in at.button if b.label == "Fill with this driver's pre-race values"][0].click().run()
    form = at.session_state["form"]
    check("form filled from a driver and race picked in the form (Leclerc, 2024 Monaco, actual finish P1)",
          form.context.driver == "Charles Leclerc" and form.context.race_label == "2024 Monaco Grand Prix"
          and form.context.actual_finish == "P1", f"{form.context.driver} {form.context.race_label} "
                                                   f"{form.context.actual_finish}")
    at.selectbox(key="pick_year").set_value(1988).run()
    check("changing the season in the picker lists that season's races",
          not at.exception and at.selectbox(key="pick_race").value in set(races[races["year"] == 1988]["raceId"])
          and len(at.selectbox(key="pick_race").options) == int((races["year"] == 1988).sum()))

    # changing the grid slot for a race in the data re-reads the grid-based features from that race
    prior0 = at.number_input(key="f_circuit_grid_prior").value
    at.number_input(key="f_grid_f").set_value(10).run()          # Leclerc started the 2024 Monaco GP from pole
    check("grid change re-reads 'past podium rate from this grid slot' from the same race",
          at.number_input(key="f_circuit_grid_prior").value != prior0
          and "Source: re-read for this grid slot from the same race." in field_help(at, "circuit_grid_prior"),
          f"{prior0} -> {at.number_input(key='f_circuit_grid_prior').value}")

    # a prediction with a driver but no race: typical values, actual finish unknown, no graph facts
    say_to_chat(at, "Predict Lando Norris")
    check("prediction without a race opens the view with typical values",
          at.session_state["view"] == "Prediction" and at.session_state["form"].context.race_id is None)
    predict(at)
    metrics = {m.label: m.value for m in at.metric}
    p = at.session_state["pred"]
    check("without a race: probability shown, actual finish 'unknown', no graph facts",
          "Podium probability" in metrics and metrics.get("Actual finish") == "unknown" and not p["graph_facts"],
          str(metrics))

    # an earlier prediction message can reopen its pre-filled form
    switch(at, "Chat")
    idx = [i for i, m in enumerate(at.session_state["chat"].messages) if m.get("kind") == "prediction"
           and m.get("prefill") is not None and m["prefill"].context.race_label == "2024 São Paulo Grand Prix"][0]
    at.button(key=f"open_pred_{idx}").click().run()
    check("'Open the prediction view' on an earlier message reloads its pre-filled form",
          at.session_state["view"] == "Prediction" and at.number_input(key="f_grid_f").value == 17)

    # a new conversation empties the entity cache
    [b for b in at.sidebar.button if b.label == "New conversation"][0].click().run()
    check("'New conversation' empties the entity cache and the thread",
          at.session_state["chat"].cache() == {"intent": None} and not at.session_state["chat"].messages,
          str(at.session_state["chat"].cache()))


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
    switch(at, "Chat")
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
    example_scenario()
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
