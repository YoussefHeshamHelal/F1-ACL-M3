"""The Streamlit application (brief section 5): a chat view and a prediction view.

Run from the project folder (Neo4j running, see README):
    python -m streamlit run app.py

The logic lives in integration/ (chat turn, prediction form, subgraph, turn log); this file only draws.
Shared, read-only objects are loaded once for all sessions (st.cache_resource): the Neo4j connection, the
saved Milestone 1 model, the race tables and the Groq client. Everything that belongs to one conversation
is in st.session_state: the chat session (with its entity cache and thread), the two chosen models, the
prediction form and the last prediction. Colours, fonts and the light/dark modes are in .streamlit/config.toml.

The two views are two tabs that are both drawn on every run, so switching between them shows content that is
already on the page. The prediction view is a fragment: editing a field reruns only that view.
"""

import io
import os

import pandas as pd
import streamlit as st

from integration import turnlog
from integration.chat import ChatSession
from integration.prediction import (SOURCE_CAPTION, current_record, finish_help, finish_label, from_prefill,
                                    manual_form, prefill_from_slots, resync_grid, run_prediction, widget_spec)
from integration.subgraph import edge_table, node_table, to_dot
from llm.models import DEFAULT_PAIR, EXPLANATION_MODEL, MODEL_IDS
from prediction.feature_info import FEATURES as INFO, GROUP_LABELS
from prediction.prefill import prefill

LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.svg")
st.set_page_config(page_title="F1 Assistant", page_icon=LOGO, layout="wide")
st.logo(LOGO, size="large")

# The layout rules the theme cannot express: no clear (x) button in the number fields (deleting the text still
# empties a field, so a missing value is still refused), the send button kept beside a message of several lines (so
# each new line adds one line of height), the chat input at the very bottom of the window (the same small margin below
# it as above it), the result cards' values scaled to the card width on narrow windows (so the longest actual finish,
# "Did not qualify", is never cut off), and the example questions centred.
st.html("""<style>
[data-testid="stNumberInputClearButton"] { display: none; }
[data-testid="stChatInput"] > div > div:has(textarea) { flex-direction: row !important; align-items: flex-end; }
[data-testid="stChatInput"] > div > div:has(textarea) > div:last-child { width: auto !important; flex: 0 0 auto; }
[data-testid="stBottomBlockContainer"] { padding-bottom: 1rem; }
[data-testid="stMetric"] { container-type: inline-size; }
[data-testid="stMetricValue"] { font-size: min(1.9rem, 11cqi) !important; }
[class*="st-key-examples_"] [data-testid="stButtonGroup"] > div { justify-content: center; }
</style>""")

VIEWS = ["Chat", "Prediction"]
FIELD_COLS = [8, 6, 4, 1, 8, 6, 4]          # label, input, "no history", gap, label, input, "no history"
USER, ASSISTANT = ":material/person:", LOGO
EXAMPLES = [
    "How many points did Carlos Sainz score in 2019?",
    "Who won the 2019 German Grand Prix?",
    "How reliable was Williams between 2014 and 2021?",
    "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th",
]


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
if ss.view not in VIEWS:
    ss.view = "Chat"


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
    ctx = form.context                  # the driver and race picker shows the race the form was filled for
    if ctx is not None and ctx.race_id is not None:
        ss["pick_year"], ss["pick_race"] = ctx.year, ctx.race_id
        if ctx.driver_id is not None:
            ss["pick_driver"] = ctx.driver_id


def new_conversation():
    ss.chat = ChatSession()


def md(text):
    """Model text as Markdown without accidental LaTeX ($) ."""
    return (text or "").replace("$", "\\$")


def badge(text):
    """A value as a gray Markdown badge (square brackets would end it)."""
    return ":gray-badge[" + str(text).replace("[", "(").replace("]", ")") + "]"


# ================================================================================ sidebar
with st.sidebar:
    st.title("F1 Assistant", anchor=False)
    st.tabs(VIEWS, key="view", on_change="rerun")
    st.selectbox("Model A", MODEL_IDS, key="model_a", filter_mode=None)
    options_b = [m for m in MODEL_IDS if m != ss.model_a]
    if ss.model_b not in options_b:
        ss.model_b = DEFAULT_PAIR[1] if DEFAULT_PAIR[1] in options_b else options_b[0]
    st.selectbox("Model B", options_b, key="model_b", filter_mode=None)
    st.button("New conversation", on_click=new_conversation, width="stretch")
    st.markdown("**Entity cache**", help="The entities of the last answered question. A follow-up such as "
                                         "\"And in 2020?\" keeps them and replaces only the one it names.")
    cache = ss.chat.cache()
    shown = {k: v for k, v in cache.items() if v is not None}
    if shown:
        st.dataframe(pd.DataFrame([{"slot": k, "value": str(v)} for k, v in shown.items()]),
                     hide_index=True, width="stretch", key="cache_table",
                     alt="The entities of the last answered question, reused by a follow-up")
    # Every dropdown list (models, season, race, driver) also closes when its field is clicked again, not only its
    # arrow. Fixed code, no user input; the listener is added once per page.
    st.html("""<script>
if (!window.__f1DropdownToggle) {
  window.__f1DropdownToggle = true;
  document.addEventListener("pointerdown", (e) => {
    const field = e.target.closest && e.target.closest('input[role="combobox"]');
    if (!field || field.getAttribute("aria-expanded") !== "true") return;
    const arrow = field.parentElement.querySelector('button[aria-haspopup="listbox"]');
    if (!arrow) return;
    e.preventDefault();
    e.stopPropagation();
    arrow.click();
  }, true);
}
</script>""", unsafe_allow_javascript=True)


# ================================================================================ chat view
def render_trace(trace, idx):
    st.markdown("**Intent** &nbsp;" + badge(trace["intent"]))
    if trace["entities"]:
        st.markdown("**Entities** &nbsp;" + " ".join(badge(f"{k}: {v}") for k, v in trace["entities"].items()))
    many = len(trace["results"]) > 1
    for j, r in enumerate(trace["results"]):
        if many:
            st.markdown(f"**`{r['template']}`**")
        graphical = r["graphical"] and r["subgraph"]
        t_main, t_cypher, t_raw = st.tabs(["Subgraph" if graphical else "Value", "Cypher and parameters",
                                           "Raw results"])
        with t_main:
            if graphical:
                sg = r["subgraph"]
                names = [n["name"] for n in node_table(sg)]
                st.graphviz_chart(to_dot(sg), width="stretch",
                                  alt=f"Subgraph behind this answer, {len(names)} nodes: " + ", ".join(names[:6]))
                st.markdown("**Nodes**")
                st.dataframe(pd.DataFrame(node_table(sg)), hide_index=True, key=f"nodes_{idx}_{j}",
                             alt="Nodes of the subgraph with their label and properties")
                st.markdown("**Edges**")
                st.dataframe(pd.DataFrame(edge_table(sg)), hide_index=True, key=f"edges_{idx}_{j}",
                             alt="Edges of the subgraph: from node, relationship type, to node")
                st.markdown("**Relationship statements**")
                st.code("\n".join(sg["statements"]), language=None)
            elif r["rows"]:            # not graphical (a count, a maximum, an average): just the values
                st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, key=f"value_{idx}_{j}",
                             alt="The value the knowledge graph returned for this question")
            else:
                st.caption("No rows")
        with t_cypher:
            st.code(r["cypher"], language="cypher")
            st.json(r["params"], expanded=False)
        with t_raw:
            st.json(r["rows"], expanded=len(r["rows"]) <= 3)


def render_assistant(entry, idx):
    kind = entry["kind"]
    if kind == "answer":
        for col, a in zip(st.columns(len(entry["answers"]), border=True), entry["answers"]):
            with col:
                st.markdown(badge(a["model"]))
                if a["user_message"]:
                    st.error(a["user_message"])
                st.markdown(md(a["text"]))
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


def chat_view(text):
    examples_key = f"examples_{ss.chat.id}"
    history = st.container()
    if text is None and not ss.chat.messages and ss.get(examples_key):
        text = ss[examples_key]                 # a clicked example is sent like a typed question
    with history:
        if not ss.chat.messages and text is None:
            st.space(150)
            with st.container(horizontal_alignment="center", gap="small"):
                st.image(LOGO, width=64)
                st.title("Ask about Formula 1", anchor=False, text_alignment="center")
                st.space("small")
                st.pills("Examples", EXAMPLES, label_visibility="collapsed", key=examples_key)
        for idx, m in enumerate(ss.chat.messages):
            if m["role"] == "user":
                with st.chat_message("user", avatar=USER):
                    st.markdown(md(m["text"]))
            else:
                with st.chat_message("assistant", avatar=ASSISTANT):
                    render_assistant(m, idx)
        if text:
            with st.chat_message("user", avatar=USER):
                st.markdown(md(text))
            with st.chat_message("assistant", avatar=ASSISTANT):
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
    """The brief: defaults "shown in gray". A darker gray on the light theme and a lighter one on the dark theme,
    both readable and both clearly different from the normal text colour. The only CSS in the app."""
    if not keys:
        return
    gray = "#8B93A1" if st.context.theme.type == "dark" else "#6B7280"
    rules = []
    for f in keys:
        rules.append(f".st-key-{field_key(f)} input {{ color: {gray} !important; "
                     f"-webkit-text-fill-color: {gray} !important; }}")
        rules.append(f".st-key-lbl_{f} p {{ color: {gray} !important; }}")
    st.html("<style>" + "\n".join(rules) + "</style>")


def race_picker():
    info = load_info()
    with st.container(border=True, key="picker"):
        st.markdown("**Driver and race**")
        years = sorted(info.races["year"].unique().tolist(), reverse=True)
        c1, c2, c3 = st.columns(3)
        year = c1.selectbox("Season", years, key="pick_year", filter_mode=None)
        races = info.races[info.races["year"] == year].sort_values("round")
        race_opts = dict(zip(races["raceId"].tolist(), races["name"].tolist()))
        if ss.get("pick_race") not in race_opts:          # a new season: start from its first race
            ss["pick_race"] = next(iter(race_opts), None)
        c2.selectbox("Race", list(race_opts), format_func=lambda r: race_opts[r], key="pick_race", filter_mode=None)
        res = info.results[info.results["raceId"] == ss.get("pick_race")]
        drivers = {int(d): info.drivers.get(int(d), str(d)) for d in res["driverId"].tolist()}
        if ss.get("pick_driver") not in drivers:          # a new race: start from its first driver
            ss["pick_driver"] = next(iter(drivers), None)
        c3.selectbox("Driver", list(drivers), format_func=lambda d: drivers[d], key="pick_driver", filter_mode=None)
        b1, b2 = st.columns(2)
        b1.button("Fill with this driver's pre-race values", on_click=load_from_data, width="stretch")
        b2.button("Fill every field with typical values", on_click=load_manual, width="stretch")


def field_row(model, form, f, values, no_history, cols):
    """One feature in three columns: label | input | "no history"."""
    spec = widget_spec(model, f)
    key = field_key(f)
    c_label, c_input, c_nh = cols
    if spec["derived"]:
        v = current_record(form, {x: ss.get(field_key(x)) for x in model.features}, set()).get(f)
        ss[key] = None if v is None else int(v)
        c_input.number_input(spec["label"], value=None, step=1, format="%d", key=key, disabled=True,
                             label_visibility="collapsed")
        values[f] = ss[key]
    elif spec["kind"] == "bool":
        c_input.checkbox(spec["label"], key=key, label_visibility="collapsed")
        values[f] = int(bool(ss[key]))
    else:
        nh = spec["nullable"] and ss.get(f"nh_{f}", False)
        # No hard min/max on the widget: Streamlit would silently drop a value outside them, and the brief asks
        # for a refusal with a clear message. The range is in the help, and PodiumModel.validate refuses anything
        # outside it at Predict.
        c_input.number_input(spec["label"], value=None, step=spec["step"], format=spec["format"], key=key,
                             disabled=nh, placeholder="no history" if nh else "required",
                             label_visibility="collapsed", on_change=on_grid_change if f == "grid_f" else None)
        values[f] = ss[key]
    if spec["nullable"]:
        c_nh.checkbox("no history", key=f"nh_{f}")
        if ss.get(f"nh_{f}"):
            no_history.add(f)
    source = ("no history: the model uses its missing-value branch" if f in no_history
              else caption_for(form, f, values[f]))
    with c_label.container(key=f"lbl_{f}"):
        st.markdown(spec["label"], help=spec["help"] + f" Source: {source}.")
    return f not in no_history and form.is_gray(f, values[f])


@st.fragment
def prediction_view():
    model = load_model()
    if ss.form is None:
        load_form(manual_form(model))
    form = ss.form
    for f, v in form.record.items():          # put the kept values back into widgets that lost them
        if field_key(f) not in ss:
            ss[field_key(f)] = bool(v) if INFO[f]["kind"] == "bool" and v is not None else v
        if INFO[f].get("no_history") and f"nh_{f}" not in ss:
            ss[f"nh_{f}"] = f in form.no_history

    ctx = form.context
    who = " · ".join(x for x in (ctx.driver if ctx.driver_id else None, ctx.race_label, ctx.constructor) if x)
    st.markdown(f"**{who}**" if who else "**Manual entry**",
                help="Gray values are defaults you did not supply; every value can be changed. Hover over a "
                     "field's ⓘ for its definition, unit, valid range and source.")
    race_picker()

    values, no_history, gray = {}, set(), []
    groups = {}
    for f in model.features:
        groups.setdefault(INFO[f]["group"], []).append(f)
    for g, feats in groups.items():
        with st.container(border=True):
            st.markdown(f"**{GROUP_LABELS[g]}**")
            # Two fields per row, all six columns in one row, so both inputs sit on the same line even when one
            # label wraps.
            for i in range(0, len(feats), 2):
                cols = st.columns(FIELD_COLS, vertical_alignment="center", gap="small")
                for j, f in enumerate(feats[i:i + 2]):
                    if field_row(model, form, f, values, no_history, cols[4 * j:4 * j + 3]):
                        gray.append(f)
    gray_css(gray)
    form.record, form.no_history = dict(values), set(no_history)

    record = current_record(form, values, no_history)
    if st.button("Predict", type="primary", width="stretch"):
        with st.spinner("Scoring and explaining ..."):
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
        st.error("\n".join(f"- {e}" for e in p["errors"]), title="Refused, no probability computed")
        return
    pred, ctx = p["prediction"], p["context"]
    rule = f"Podium when the probability is at least the Milestone 1 threshold {pred.threshold:.4f}."
    c1, c2, c3 = st.columns(3)
    c1.metric("Podium probability", f"{pred.probability:.1%}", border=True, help=rule)
    c2.metric("Predicted class", "Podium" if pred.podium else "No podium", border=True, help=rule)
    c3.metric("Actual finish", finish_label(ctx), border=True, help=finish_help(ctx))
    for w in pred.warnings:
        st.warning(w)

    left, right = st.columns(2, border=True)
    with left:
        st.markdown("**Local explanation (SHAP)**")
        top = ", ".join(INFO[f]["label"] if f in INFO else f for f, _, _ in p["contributions"][:3])
        st.image(p["shap_png"], width="stretch",
                 alt=f"SHAP contributions that move the podium estimate to {pred.probability:.1%}; "
                     f"the largest come from {top}")
    with right:
        exp = p["explanation"]
        st.markdown("**Explanation** &nbsp;" + badge(exp["model"] or EXPLANATION_MODEL))
        if exp["user_message"]:
            st.error(exp["user_message"])
        st.markdown(md(exp["text"]))
    with st.expander("Details: LIME, graph facts and the explanation prompt", key="details_exp"):
        if p["lime_png"]:
            st.image(p["lime_png"], width="stretch",
                     alt="LIME rules and their weights for this row, the second local explanation")
        st.dataframe(pd.DataFrame(p["lime"], columns=["rule", "weight"]), hide_index=True, key="lime_table",
                     alt="LIME rules and weights")
        if p["graph_error"]:
            st.caption("The knowledge graph could not be reached, so no graph facts were used.")
        for k, gf in enumerate(p["graph_facts"]):
            st.markdown(f"**`{gf['template']}`** (races before this one only)")
            st.code(gf["cypher"], language="cypher")
            st.json(gf["params"], expanded=False)
            st.dataframe(pd.DataFrame(gf["rows"]), hide_index=True, key=f"fact_{k}",
                         alt=f"Rows returned by {gf['template']}")
        st.code(p["prompt"]["system"], language=None, wrap_lines=True)
        st.code(p["prompt"]["user"], language="json", wrap_lines=True)


# ================================================================================ main
# Both views are drawn on every run, so a switch in the sidebar shows the other view at once and neither loses its
# content; the view not chosen is hidden.
# The chat input sits at the bottom of the window (outside the views), and is hidden with the chat view.
st.html("<style>.st-key-pane_" + ("pred" if ss.view == "Chat" else "chat") + " { display: none; }"
        + ("" if ss.view == "Chat" else ' [data-testid="stBottom"] { display: none; }') + "</style>")
text = st.chat_input("Ask a question", submit_mode="disable")
with st.container(key="pane_chat"):
    chat_view(text)
with st.container(key="pane_pred"):
    prediction_view()
