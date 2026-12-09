"""Part D integration: chat turns, the turn log, the subgraph views and the prediction form (offline).

The graph and the language models are replaced by small fakes, so these tests need neither Neo4j nor an API
key. `python -m eval.check_app` runs the same requirements on the real app, the real graph and the real models.
"""

import json
import threading

import pytest

from integration import turnlog
from integration.chat import ChatSession
from integration.prediction import (current_record, finish_help, finish_label, from_prefill, manual_form, run_prediction,
                                    widget_spec)
from integration.subgraph import edge_table, node_table, to_dot
from llm.client import LLMResult
from nlu.pipeline import OUT_OF_SCOPE_MESSAGE
from retrieval.graph import NO_DATA_MESSAGE, Retrieval, TemplateResult

MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]


class FakeGraph:
    def __init__(self, rows=None, fail=False):
        self.rows = [{"Driver": "Lewis Hamilton", "Wins": 6}] if rows is None else rows
        self.fail = fail
        self.calls = []

    def retrieve(self, intent, slots, text=""):
        self.calls.append((intent, slots.display(), text))
        if self.fail:
            raise ConnectionError("Neo4j is not running")
        r = TemplateResult(name="driver_stats", intent=intent, cypher="MATCH (d:Driver) RETURN d LIMIT 1",
                           params=slots.params(), columns=list(self.rows[0]) if self.rows else [],
                           rows=self.rows, scope=[], graphical=False)
        return Retrieval(intent, [r])


class FakeClient:
    """Both calls must be in flight at the same time (a barrier), which proves the two models run in parallel."""

    def __init__(self, ok=True, parallel=2):
        self.ok = ok
        self.calls = []
        self.barrier = threading.Barrier(parallel, timeout=5) if parallel > 1 else None

    def chat(self, model, messages, max_tokens=None):
        self.calls.append((model, messages))
        if self.barrier:
            self.barrier.wait()
        if not self.ok:
            return LLMResult(model, False, error_kind="connection", error_detail="org_abcdef123 refused", key_slot=1)
        return LLMResult(model, True, text=f"answer from {model}", latency_s=0.5, input_tokens=600,
                         output_tokens=40, key_slot=1)


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "turns.jsonl"
    monkeypatch.setenv("F1_APP_LOG", str(path))
    return path


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_answer_turn_calls_both_models_in_parallel_on_the_same_context(log_file):
    chat, graph, client = ChatSession(), FakeGraph(), FakeClient()
    e = chat.handle("How many points did Fernando Alonso score in 2019?", graph, client, MODELS)
    assert e["kind"] == "answer" and [a["model"] for a in e["answers"]] == MODELS
    assert [a["text"] for a in e["answers"]] == [f"answer from {m}" for m in MODELS]
    assert client.calls[0][1] == client.calls[1][1]            # same prompt, same rows
    assert e["trace"]["intent"] == "driver_performance" and e["trace"]["results"][0]["cypher"]
    rec = read_log(log_file)[0]
    for k in ("message", "intent", "entities", "templates", "context", "answers", "cache_after"):
        assert k in rec
    for a in rec["answers"]:
        for k in ("prompt", "answer", "model", "latency_s", "input_tokens", "output_tokens"):
            assert k in a


def test_out_of_scope_has_no_trace_no_retrieval_and_keeps_the_cache(log_file):
    chat, graph, client = ChatSession(), FakeGraph(), FakeClient()
    chat.handle("How many points did Fernando Alonso score in 2019?", graph, client, MODELS)
    before = chat.cache()
    e = chat.handle("What is the capital of France?", graph, FakeClient(parallel=1), MODELS)
    assert e["kind"] == "out_of_scope" and e["text"] == OUT_OF_SCOPE_MESSAGE and e["trace"] is None
    assert len(graph.calls) == 1 and chat.cache() == before
    assert read_log(log_file)[-1]["status"] == "out_of_scope"


def test_follow_up_context_names_the_previous_question(log_file):
    chat, graph = ChatSession(), FakeGraph()
    chat.handle("How many points did Fernando Alonso score in 2019?", graph, FakeClient(), MODELS)
    client = FakeClient()
    e = chat.handle("And in 2020?", graph, client, MODELS)
    assert e["trace"]["followup"] and e["trace"]["entities"]["season"] == "2020"
    assert e["trace"]["entities"]["driver"] == "Fernando Alonso"
    ctx = read_log(log_file)[-1]["context"]
    assert "Fernando Alonso score in 2019" in ctx["conversation"] and ctx["question"] == "And in 2020?"


def test_clarification_is_in_the_thread_and_the_answer_uses_the_original_question(log_file):
    chat, graph = ChatSession(), FakeGraph()
    e = chat.handle("How many wins did Hamilton have at Silverstone before 2020?", graph, FakeClient(parallel=1),
                    MODELS)
    assert e["kind"] == "clarify" and e["trace"] is None and not graph.calls
    e = chat.handle("Lewis", graph, FakeClient(), MODELS)
    assert e["kind"] == "answer" and e["trace"]["clarified"]
    assert graph.calls[0][2].startswith("How many wins did Hamilton")      # the router reads the question
    assert [m["role"] for m in chat.messages] == ["user", "assistant", "user", "assistant"]
    ctx = read_log(log_file)[-1]["context"]
    assert ctx["question"].startswith("How many wins did Hamilton") and "\"Lewis\"" in ctx["conversation"]


def test_yes_to_a_team_switch_is_answered_as_a_follow_up(log_file):
    chat, graph = ChatSession(), FakeGraph()
    chat.handle("How many points did Fernando Alonso score in 2019?", graph, FakeClient(), MODELS)
    e = chat.handle("What about Ferrari?", graph, FakeClient(parallel=1), MODELS)
    assert e["kind"] == "clarify" and "(yes / no)" in e["text"]
    e = chat.handle("yes", graph, FakeClient(), MODELS)
    assert e["kind"] == "answer" and e["trace"]["intent"] == "constructor_season_stats"
    assert graph.calls[-1][2] == "What about Ferrari?"
    ctx = read_log(log_file)[-1]["context"]
    assert ctx["question"] == "What about Ferrari?" and "Fernando Alonso score in 2019" in ctx["conversation"]


def test_no_rows_gives_the_no_data_message_and_calls_no_model(log_file):
    chat, client = ChatSession(), FakeClient(parallel=1)
    e = chat.handle("How many points did Lando Norris score in 2015?", FakeGraph(rows=[]), client, MODELS)
    assert e["kind"] == "no_data" and e["text"] == NO_DATA_MESSAGE and not e["answers"] and not client.calls


def test_failed_calls_show_only_api_connection_error_and_the_direct_reading(log_file):
    e = ChatSession().handle("How many points did Fernando Alonso score in 2019?", FakeGraph(),
                             FakeClient(ok=False), MODELS)
    for a in e["answers"]:
        assert a["user_message"] == "API connection error" and a["fallback"]
        assert a["text"].startswith("Here is what the knowledge graph returned") and "Wins: 6" in a["text"]
    raw = log_file.read_text(encoding="utf-8")
    assert "org_abcdef123" not in raw and "org_[redacted]" in raw


def test_graph_down_is_reported_without_a_model_call(log_file):
    client = FakeClient(parallel=1)
    e = ChatSession().handle("How many points did Fernando Alonso score in 2019?", FakeGraph(fail=True), client,
                             MODELS)
    assert e["kind"] == "error" and "Neo4j" in e["text"] and not client.calls


def test_prediction_request_goes_to_the_prefill(log_file):
    seen = []
    e = ChatSession().handle("Predict Lando Norris at the 2024 Miami Grand Prix", FakeGraph(), FakeClient(parallel=1),
                             MODELS, prefill_fn=lambda slots: seen.append(slots) or None)
    assert e["kind"] == "prediction" and seen and seen[0].driver is not None and seen[0].race is not None


SUB = {"nodes": [{"id": "a", "labels": ["Result"], "properties": {"positionOrder": 1, "grid": 2}},
                 {"id": "b", "labels": ["Driver"], "properties": {"forename": "Max", "surname": "Verstappen"}},
                 {"id": "c", "labels": ["Race"], "properties": {"year": 2019, "name": "German \"GP\""}}],
       "rels": [{"id": "r1", "type": "BY_DRIVER", "start": "a", "end": "b"},
                {"id": "r2", "type": "FOR_RACE", "start": "a", "end": "c"}],
       "statements": ["(Result)-[:BY_DRIVER]->(Driver)", "(Result)-[:FOR_RACE]->(Race)"]}


def test_subgraph_drawing_and_tables():
    dot = to_dot(SUB)
    assert dot.startswith("digraph") and dot.count("->") == 2 and "BY_DRIVER" in dot
    assert "Driver: Max Verstappen" in dot and '\\"GP\\"' in dot           # quotes escaped
    nodes, edges = node_table(SUB), edge_table(SUB)
    assert [n["name"] for n in nodes] == ["Result: P1 (grid 2)", "Driver: Max Verstappen", 'Race: 2019 German "GP"']
    assert edges[0] == {"from": "n0", "from_name": "Result: P1 (grid 2)", "relationship": "BY_DRIVER",
                        "to": "n1", "to_name": "Driver: Max Verstappen"}


# ------------------------------------------------------------------------------------------ prediction form
@pytest.fixture(scope="module")
def model():
    from prediction.model import PodiumModel
    return PodiumModel()


@pytest.fixture(scope="module")
def info():
    from prediction.prefill import RaceInfo
    return RaceInfo()


def test_gray_defaults_message_values_and_edits(model, info):
    from prediction.prefill import prefill
    form = from_prefill(prefill(model, info, 846, 1144, grid_position=3))
    assert form.source("grid_f", 3) == "message" and not form.is_gray("grid_f", 3)
    elo = form.record["drv_elo"]
    assert form.source("drv_elo", elo) == "data" and form.is_gray("drv_elo", elo)
    assert form.source("drv_elo", elo + 10) == "user" and not form.is_gray("drv_elo", elo + 10)
    assert form.source("grid_penalty_d", 0) == "derived" and form.is_gray("grid_penalty_d", 0)


def test_manual_form_starts_from_typical_values(model):
    form = manual_form(model)
    assert all(form.source(f, v) in ("default", "derived") for f, v in form.record.items())


def test_widget_spec_comes_from_feature_info_and_the_data_range(model):
    s = widget_spec(model, "drv_age")
    lo, hi = model.valid_range("drv_age")
    assert s["min"] == lo and s["max"] == hi and s["step"] == 0.1 and "Unit: years." in s["help"] and "(" not in s["label"]
    assert "Valid range" in s["help"]
    assert widget_spec(model, "drv_champ_pos")["nullable"] and widget_spec(model, "grid_penalty_d")["derived"]


def test_derived_fields_are_recomputed(model):
    form = manual_form(model)
    values = dict(form.record, grid_f=5, quali_pos_d=2, season=2016)
    rec = current_record(form, values, set())
    assert rec["grid_penalty_d"] == 3 and rec["years_since_reg_change"] == 2


def test_refused_values_return_no_probability(model):
    form = manual_form(model)
    values = dict(form.record, drv_age=99, drv_champ_pos=None)
    out = run_prediction(model, current_record(form, values, set()), set(), form.context)
    assert set(out) == {"errors"}
    text = "\n".join(out["errors"])
    assert "Driver's age on race day: 99 is outside the valid range" in text
    assert "Driver's championship position before the race: a value is required" in text


def test_prediction_without_a_client_falls_back_to_the_part_b_text(model, info):
    from prediction.prefill import prefill
    pf = prefill(model, info, 846, 1144)
    form = from_prefill(pf)
    out = run_prediction(model, current_record(form, form.record, form.no_history), form.no_history, form.context)
    assert round(out["prediction"].probability, 4) == 0.7274
    assert out["explanation"]["user_message"] == "API connection error"
    assert out["explanation"]["text"] == out["fallback"]


def test_turn_log_writes_one_json_line_per_record(tmp_path):
    path = tmp_path / "x" / "log.jsonl"
    turnlog.write({"type": "chat", "message": "São Paulo", "v": float("nan")}, path=str(path))
    turnlog.write({"type": "chat", "message": "two"}, path=str(path))
    recs = read_log(path)
    assert [r["message"] for r in recs] == ["São Paulo", "two"] and recs[0]["v"] is None and "time" in recs[0]


def test_actual_finish_card_shows_the_outcome_alone_and_the_reason_for_unknown():
    from prediction.prefill import RaceContext
    out = RaceContext(driver="Sergio Pérez", race_id=1, race_label="2024 Monaco Grand Prix",
                      actual_finish="Retired (Collision), ranked P18")
    assert finish_label(out) == "Retired"
    assert finish_help(out).startswith("Retired (Collision), ranked P18.")             # the detail stays in the help
    dsq = RaceContext(race_id=4, actual_finish="Disqualified, ranked P20")
    assert finish_label(dsq) == "Disqualified" and finish_help(dsq).startswith("Disqualified, ranked P20.")
    won = RaceContext(driver="Max Verstappen", race_id=2, race_label="2024 São Paulo Grand Prix", actual_finish="P1")
    assert finish_label(won) == "P1" and "does not change when you edit" in finish_help(won)
    absent = RaceContext(driver="Lando Norris", race_id=3, race_label="2015 Abu Dhabi Grand Prix")
    assert finish_label(absent) == "unknown"
    assert finish_help(absent) == "Lando Norris did not take part in the 2015 Abu Dhabi Grand Prix in the data."
    no_race = RaceContext(driver="Lando Norris")
    assert finish_label(no_race) == "unknown" and finish_help(no_race).startswith("No race was chosen")
