"""The Streamlit application (brief section 5): a chat view and a prediction view.

Run from the project folder (Neo4j running, see README):
    python -m streamlit run app.py

The logic lives in integration/ (chat turn, prediction form, subgraph, turn log); this file only draws.
Shared, read-only objects are loaded once for all sessions (st.cache_resource): the Neo4j connection, the
saved Milestone 1 model, the race tables and the Groq client. Everything that belongs to one conversation
is in st.session_state: the chat session (with its entity cache and thread), the two chosen models, the
prediction form and the last prediction.
"""

import io

import pandas as pd
import streamlit as st

from integration import turnlog
from integration.chat import ChatSession
from integration.prediction import (SOURCE_CAPTION, current_record, from_prefill, manual_form, prefill_from_slots,
                                    resync_grid, run_prediction, widget_spec)
from integration.subgraph import edge_table, node_table, to_dot
from llm.models import DEFAULT_PAIR, EXPLANATION_MODEL, MODEL_IDS
from prediction.feature_info import FEATURES as INFO, GROUP_LABELS
from prediction.prefill import prefill

st.set_page_config(page_title="F1 Graph-RAG assistant", page_icon="🏁", layout="wide")


# ================================================================================ shared resources
@st.cache_resource(show_spinner="Connecting to the knowledge graph ...")
def load_graph():
    from retrieval.graph import Graph
    return Graph.from_config()


@st.cache_resource(show_spinner="Loading the Milestone 1 podium model ...")
def load_model():
    from prediction.model import PodiumModel
    return PodiumModel()


@st.cache_resource(show_spinner=False)
def load_info():
    from prediction.prefill import RaceInfo
    return RaceInfo()


@st.cache_resource(show_spinner=False)
def load_client():
    from llm.client import GroqClient
    return GroqClient()


def graph_or_none():
    try:
        return load_graph()
    except Exception:            # config.txt missing or invalid; the chat then reports it per question
        return None


# ================================================================================ session state
ss = st.session_state
if "chat" not in ss:
    ss.chat = ChatSession()
ss.setdefault("view", "Chat")
ss.setdefault("model_a", DEFAULT_PAIR[0])
ss.setdefault("model_b", DEFAULT_PAIR[1])
ss.setdefault("form", None)
ss.setdefault("pred", None)
if ss.get("switch_to"):                       # set by the chat for a podium_prediction message
    ss.view = ss.pop("switch_to")


def field_key(f):
    return f"f_{f}"


def load_form(form):
    """Put a FormState into the widgets (only from a callback or before the widgets are drawn)."""
    ss.form = form
    ss.pred = None
    for f, v in form.record.items():
        ss[field_key(f)] = bool(v) if INFO[f]["kind"] == "bool" and v is not None else v
        if INFO[f].get("no_history"):
            ss[f"nh_{f}"] = f in form.no_history


def new_conversation():
    ss.chat = ChatSession()


def md(text):
    """Model text as Markdown without accidental LaTeX ($) ."""
    return (text or "").replace("$", "\\$")


# ================================================================================ sidebar
with st.sidebar:
    st.title("🏁 F1 Graph-RAG assistant")
    st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)

    st.subheader("Language models")
    st.selectbox("Model A", MODEL_IDS, key="model_a")
    options_b = [m for m in MODEL_IDS if m != ss.model_a]
    if ss.model_b not in options_b:
        ss.model_b = DEFAULT_PAIR[1] if DEFAULT_PAIR[1] in options_b else options_b[0]
    st.selectbox("Model B", options_b, key="model_b")
    st.caption("Both models answer every question from the same retrieved rows.")

    st.subheader("Entity cache")
    cache = ss.chat.cache()
    shown = {k: v for k, v in cache.items() if v is not None}
    if shown:
        st.dataframe(pd.DataFrame([{"slot": k, "value": str(v)} for k, v in shown.items()]),
                     hide_index=True, width="stretch", key="cache_table")
    else:
        st.caption("Empty: no question answered yet.")
    st.caption("A follow-up such as \"And in 2020?\" keeps these entities and replaces only the one it names.")
    st.button("New conversation", on_click=new_conversation, width="stretch")
    st.caption("Turn log: " + turnlog.display_path())


# ================================================================================ chat view
def render_trace(trace, idx):
    st.markdown(f"**Intent:** `{trace['intent']}`")
    ents = trace["entities"]
    if ents:
        st.dataframe(pd.DataFrame([{"entity": k, "value": str(v)} for k, v in ents.items()]), hide_index=True,
                     key=f"ents_{idx}")
    notes = []
    if trace.get("followup"):
        notes.append("Follow-up: the entities it did not name were taken from the entity cache.")
    if trace.get("clarified"):
        notes.append(f"Answer to a clarifying question; the question answered is: \"{trace['question']}\"")
    notes.extend(trace.get("notes") or [])
    for n in notes:
        st.caption(n)
    for j, r in enumerate(trace["results"]):
        st.markdown(f"**Template `{r['template']}`** · {len(r['rows'])} row(s) · {r['ms']:.0f} ms")
        tabs = (["Subgraph", "Cypher and parameters", "Raw results"] if r["graphical"] and r["subgraph"]
                else ["Value", "Cypher and parameters", "Raw results"])
        t_main, t_cypher, t_raw = st.tabs(tabs)
        with t_main:
            if r["graphical"] and r["subgraph"]:
                sg = r["subgraph"]
                st.graphviz_chart(to_dot(sg), width="stretch")
                st.markdown("Nodes")
                st.dataframe(pd.DataFrame(node_table(sg)), hide_index=True, key=f"nodes_{idx}_{j}")
                st.markdown("Edges")
                st.dataframe(pd.DataFrame(edge_table(sg)), hide_index=True, key=f"edges_{idx}_{j}")
                st.markdown("Relationship statements")
                st.code("\n".join(sg["statements"]), language=None)
            elif r["rows"]:            # not graphical (a count, a maximum, an average): just the values
                st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, key=f"value_{idx}_{j}")
            else:
                st.caption("No rows.")
            for s in r["scope"]:
                st.caption("Scope: " + s)
        with t_cypher:
            st.code(r["cypher"], language="cypher")
            st.json(r["params"], expanded=False)
        with t_raw:
            st.json(r["rows"], expanded=len(r["rows"]) <= 3)


def render_assistant(entry, idx):
    kind = entry["kind"]
    if kind == "answer":
        cols = st.columns(len(entry["answers"]))
        for col, a in zip(cols, entry["answers"]):
            with col:
                st.markdown(f"**`{a['model']}`**")
                if a["user_message"]:
                    st.error(a["user_message"])
                st.markdown(md(a["text"]))
                if a["latency_s"] is not None and not a["fallback"]:
                    st.caption(f"{a['latency_s']:.2f} s · {a['input_tokens']} tokens in · "
                               f"{a['output_tokens']} tokens out")
    elif kind == "clarify":
        st.markdown(md(entry["text"]))
        st.caption("Clarifying question: your next message is read as the answer.")
    else:
        st.markdown(md(entry["text"]))
    if kind == "prediction" and entry.get("prefill") is not None:
        st.button("Open the prediction view", key=f"open_pred_{idx}", on_click=open_prediction, args=(entry,))
    # brief 5: an out-of-domain refusal has no retrieval trace
    if entry.get("trace") is not None and kind in ("answer", "no_data", "prediction"):
        with st.expander("Retrieval trace", key=f"trace_{idx}"):
            render_trace(entry["trace"], idx)


def open_prediction(entry):
    load_form(from_prefill(entry["prefill"]))
    ss.view = "Prediction"


def chat_view():
    st.header("Chat")
    st.caption("Ask about Formula 1 results 1950-2024: drivers, teams, reliability, head-to-head, races, circuits, "
               "qualifying, pit stops and seasons. Or ask for a podium prediction, for example "
               "\"Predict Norris at the 2024 Miami Grand Prix\".")
    for idx, m in enumerate(ss.chat.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(md(m["text"]))
            else:
                render_assistant(m, idx)
    text = st.chat_input("Ask a question")
    if text:
        with st.chat_message("user"):
            st.markdown(md(text))
        with st.chat_message("assistant"):
            with st.spinner("Thinking ..."):
                model, info = load_model(), load_info()
                entry = ss.chat.handle(text, graph_or_none(), load_client(), [ss.model_a, ss.model_b],
                                       prefill_fn=lambda slots: prefill_from_slots(model, info, slots))
        if entry["kind"] == "prediction" and entry.get("prefill") is not None:
            load_form(from_prefill(entry["prefill"]))
            ss.switch_to = "Prediction"
        st.rerun()          # redraw the thread and the entity cache in the sidebar


# ================================================================================ prediction view
def on_grid_change():
    form = ss.form
    values = {f: ss.get(field_key(f)) for f in form.record}
    for f, v in resync_grid(load_model(), form, values):
        ss[field_key(f)] = v
        form.origin[f] = (v, "derived")


def load_from_data():
    model, info = load_model(), load_info()
    race_id, driver_id = ss.get("pick_race"), ss.get("pick_driver")
    if race_id is None or driver_id is None:
        return
    load_form(from_prefill(prefill(model, info, driver_id, race_id), origin_label="data"))


def load_manual():
    load_form(manual_form(load_model()))


def caption_for(form, f, value):
    src = form.source(f, value)
    if src == "derived" and not INFO[f].get("derived"):
        return "re-read for this grid slot from the same race"
    if src == "derived":
        return "computed from other fields (read-only)"
    return SOURCE_CAPTION[src]


def gray_css(keys):
    if not keys:
        return
    rules = []
    for k in keys:
        cls = ".st-key-" + k
        rules.append(f"{cls} input {{ color: #9aa0a6 !important; -webkit-text-fill-color: #9aa0a6 !important; }}")
        rules.append(f"{cls} label p {{ color: #9aa0a6 !important; }}")
    st.markdown("<style>" + "\n".join(rules) + "</style>", unsafe_allow_html=True)


def race_picker():
    info = load_info()
    with st.expander("Start from a driver and race in the data, or from typical values", key="picker"):
        years = sorted(info.races["year"].unique().tolist(), reverse=True)
        c1, c2, c3 = st.columns(3)
        year = c1.selectbox("Season", years, key="pick_year")
        races = info.races[info.races["year"] == year].sort_values("round")
        race_opts = dict(zip(races["raceId"].tolist(), races["name"].tolist()))
        if ss.get("pick_race") not in race_opts:          # a new season: start from its first race
            ss["pick_race"] = next(iter(race_opts), None)
        c2.selectbox("Race", list(race_opts), format_func=lambda r: race_opts[r], key="pick_race")
        res = info.results[info.results["raceId"] == ss.get("pick_race")]
        drivers = {int(d): info.drivers.get(int(d), str(d)) for d in res["driverId"].tolist()}
        if ss.get("pick_driver") not in drivers:          # a new race: start from its first driver
            ss["pick_driver"] = next(iter(drivers), None)
        c3.selectbox("Driver", list(drivers), format_func=lambda d: drivers[d], key="pick_driver")
        b1, b2 = st.columns(2)
        b1.button("Fill with this driver's pre-race values", on_click=load_from_data, width="stretch")
        b2.button("Fill every field with typical values", on_click=load_manual, width="stretch")


def prediction_view():
    model = load_model()
    st.header("Podium prediction")
    if ss.form is None:
        load_form(manual_form(model))
    form = ss.form
    # Streamlit forgets a widget's value when the widget was not drawn (the chat view was shown), so the
    # values are kept in the FormState and put back into the widgets here.
    for f, v in form.record.items():
        if field_key(f) not in ss:
            ss[field_key(f)] = bool(v) if INFO[f]["kind"] == "bool" and v is not None else v
        if INFO[f].get("no_history") and f"nh_{f}" not in ss:
            ss[f"nh_{f}"] = f in form.no_history
    race_picker()

    ctx = form.context
    head = [f"**Driver:** {ctx.driver}"] if ctx.driver_id else ["**Driver:** not chosen (manual entry)"]
    if ctx.race_label:
        head.append(f"**Race:** {ctx.race_label}")
    if ctx.constructor:
        head.append(f"**Team:** {ctx.constructor}")
    if ctx.circuit:
        head.append(f"**Circuit:** {ctx.circuit}")
    st.markdown(" · ".join(head))
    st.caption(form.note + " Gray = a default you did not supply; black = your value. Every field can be "
               "changed. Hover over ⓘ for the definition and the valid range.")

    values, no_history, gray = {}, set(), []
    groups = {}
    for f in model.features:
        groups.setdefault(INFO[f]["group"], []).append(f)
    for g, feats in groups.items():
        st.markdown(f"##### {GROUP_LABELS[g]}")
        cols = st.columns(3)
        for i, f in enumerate(feats):
            spec = widget_spec(model, f)
            key = field_key(f)
            with cols[i % 3]:
                if spec["derived"]:
                    v = current_record(form, {x: ss.get(field_key(x)) for x in model.features}, set()).get(f)
                    ss[key] = None if v is None else int(v)
                    st.number_input(spec["label"], value=None, step=1, format="%d", key=key, help=spec["help"],
                                    disabled=True)
                    values[f] = ss[key]
                elif spec["kind"] == "bool":
                    st.checkbox(spec["label"], key=key, help=spec["help"])
                    values[f] = int(bool(ss[key]))
                else:
                    nh = spec["nullable"] and ss.get(f"nh_{f}", False)
                    # No hard min/max on the widget: Streamlit would silently drop a value outside them, and
                    # the brief asks for a refusal with a clear message. The range is shown under the field and
                    # in its help, and PodiumModel.validate refuses anything outside it at Predict.
                    st.number_input(spec["label"], value=None,
                                    step=spec["step"], format=spec["format"], key=key, help=spec["help"],
                                    disabled=nh, placeholder="no history" if nh else "required",
                                    on_change=on_grid_change if f == "grid_f" else None)
                    values[f] = ss[key]
                if spec["nullable"]:
                    st.checkbox("no history", key=f"nh_{f}", help=INFO[f]["no_history"])
                    if ss.get(f"nh_{f}"):
                        no_history.add(f)
                if f in no_history:
                    st.caption("no history: the model uses its missing-value branch")
                else:
                    st.caption(caption_for(form, f, values[f]))
                if spec["kind"] != "bool" and not spec["derived"]:
                    st.caption(f"valid range {spec['min']:g} to {spec['max']:g}")
                if f not in no_history and form.is_gray(f, values[f]):
                    gray.append(key)
    gray_css(gray)
    form.record, form.no_history = dict(values), set(no_history)

    record = current_record(form, values, no_history)
    if st.button("Predict", type="primary", width="stretch"):
        with st.spinner("Scoring the row, computing SHAP and LIME, and writing the explanation ..."):
            out = run_prediction(model, record, no_history, ctx, graph=graph_or_none(), client=load_client(),
                                 explain_model=EXPLANATION_MODEL)
        ss.pred = package_prediction(model, out, record, no_history, form)
        log_prediction(out, record, no_history, form)
    show_prediction(ss.pred, record, no_history)


def _png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def package_prediction(model, out, record, no_history, form):
    """What the view shows, computed once at Predict (plots as PNG bytes)."""
    if "errors" in out:
        return {"errors": out["errors"], "record": record, "no_history": set(no_history)}
    pred = out["prediction"]
    return {"record": record, "no_history": set(no_history), "prediction": pred, "context": form.context,
            "shap_png": _png(model.shap_figure(pred.record)),
            "lime_png": _png(model.lime_figure(out["lime"])) if out["lime"] else None,
            "lime": out["lime"]["weights"] if out["lime"] else [], "explanation": out["explanation"],
            "graph_facts": out["graph_facts"], "graph_error": out["graph_error"], "prompt": out["prompt"],
            "contributions": out["contributions"][:10], "base_value": out["base_value"]}


def log_prediction(out, record, no_history, form):
    rec = {"type": "prediction", "session": ss.chat.id, "origin": form.origin_label,
           "driver": form.context.driver, "race": form.context.race_label,
           "record": record, "no_history": sorted(no_history),
           "source": {f: form.source(f, record.get(f)) for f in record}}
    if "errors" in out:
        rec.update(status="refused", errors=out["errors"])
    else:
        pred = out["prediction"]
        rec.update(status="scored", probability=pred.probability, predicted_class="podium" if pred.podium
                   else "no podium", threshold=pred.threshold, warnings=pred.warnings,
                   actual_finish=form.context.actual_finish, base_value=out["base_value"],
                   contributions=[{"feature": f, "value": v, "shap": c} for f, v, c in out["contributions"][:10]],
                   lime=out["lime"]["weights"] if out["lime"] else [],
                   graph_facts=out["graph_facts"], graph_error=out["graph_error"],
                   explanation=turnlog.llm_entry(out["explanation"]) if out["explanation"]["model"] else
                   {"model": None, "answer": out["explanation"]["text"], "fallback": True})
    turnlog.write(rec)


def show_prediction(p, record, no_history):
    if p is None:
        return
    if p["record"] != record or p["no_history"] != no_history:
        st.info("The form has changed since this result. Press Predict again to score the new values.")
    if "errors" in p:
        st.error("The values were refused, so no probability was computed:\n\n"
                 + "\n".join(f"- {e}" for e in p["errors"]))
        return
    pred, ctx = p["prediction"], p["context"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Podium probability", f"{pred.probability:.1%}")
    c2.metric("Predicted class", "Podium" if pred.podium else "No podium",
              help=f"Podium when the probability is at least the Milestone 1 threshold {pred.threshold:.4f}.")
    if ctx.actual_finish:
        c3.metric("Actual finish", ctx.actual_finish, help="The real result of this race in the data "
                                                           "(it does not change when you edit the fields).")
    else:
        c3.metric("Actual finish", "unknown", help="This race is not in the data (1950-2024).")
    for w in pred.warnings:
        st.warning(w)

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Local explanation (SHAP): what moved the estimate for this row**")
        st.image(p["shap_png"], width="stretch")
    with right:
        exp = p["explanation"]
        st.markdown(f"**Explanation** · `{exp['model'] or EXPLANATION_MODEL}`")
        if exp["user_message"]:
            st.error(exp["user_message"])
        st.markdown(md(exp["text"]))
        st.caption("A contribution shows what the model relies on, not a cause of the result.")
    with st.expander("LIME explanation (second view, Milestone 1 setup)", key="lime_exp"):
        if p["lime_png"]:
            st.image(p["lime_png"], width="stretch")
        st.dataframe(pd.DataFrame(p["lime"], columns=["rule", "weight"]), hide_index=True, key="lime_table")
    with st.expander("Pre-race facts from the knowledge graph (races before this one only)", key="facts_exp"):
        if p["graph_error"]:
            st.caption("The knowledge graph could not be reached, so no graph facts were used.")
        if not p["graph_facts"]:
            st.caption("No graph facts for this row (no driver and race chosen, or a race not in the data).")
        for k, gf in enumerate(p["graph_facts"]):
            st.markdown(f"**`{gf['template']}`**")
            st.code(gf["cypher"], language="cypher")
            st.json(gf["params"], expanded=False)
            st.dataframe(pd.DataFrame(gf["rows"]), hide_index=True, key=f"fact_{k}")
    with st.expander("Explanation prompt", key="prompt_exp"):
        st.code(p["prompt"]["system"], language=None, wrap_lines=True)
        st.code(p["prompt"]["user"], language="json", wrap_lines=True)


# ================================================================================ main
if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
