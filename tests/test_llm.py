"""Part C: the language-model layer without calling any model (no network, no Neo4j)."""

import json
import os

import pytest

from eval import llm_metrics as M
from llm.answer import PERSONA, TASK_V1, build_context, build_prompt, direct_reading, answer
from llm.client import API_ERROR_MESSAGE, GroqClient, LLMResult
from llm.fewshot import EXAMPLES, examples
from llm.models import DEFAULT_PAIR, EXPLANATION_MODEL, MODELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS = [{"template": "driver_stats", "rows": [
    {"Driver": "Charles Leclerc", "Races_Started": 22, "Points": 291.0, "Wins": 3, "Podiums": 11, "Poles": 9,
     "Not_Classified": 3, "Avg_Finish": 5.5, "Best_Finish": 1, "First_Season": 2022, "Last_Season": 2022}]}]


def ctx():
    return build_context("How many podiums did Leclerc get in 2022?", "driver_performance",
                         {"driver": "Charles Leclerc", "season": "2022"}, RESULTS)


# --------------------------------------------------------------------------------------------- models
def test_at_least_three_models_from_more_than_one_family_and_size():
    assert len(MODELS) >= 3
    assert len({m.family for m in MODELS.values()}) >= 2
    assert len({m.size for m in MODELS.values()}) >= 3
    assert set(DEFAULT_PAIR) <= set(MODELS) and DEFAULT_PAIR[0] != DEFAULT_PAIR[1]
    assert EXPLANATION_MODEL in MODELS


# --------------------------------------------------------------------------------------------- client
def test_missing_key_is_a_flag_not_an_exception():
    r = GroqClient(api_key="").chat("openai/gpt-oss-120b", [{"role": "user", "content": "hi"}])
    assert not r.ok and r.error_kind == "missing_key"
    assert r.user_message == API_ERROR_MESSAGE


def test_any_failure_is_a_flag(monkeypatch):
    client = GroqClient(api_key="test-not-a-real-key")

    class Boom:
        class chat:
            class completions:
                class with_raw_response:
                    @staticmethod
                    def create(**kwargs):
                        raise ConnectionError("network unreachable")

    monkeypatch.setattr(client, "_groq", lambda slot=0: Boom)
    r = client.chat("openai/gpt-oss-120b", [{"role": "user", "content": "hi"}])
    assert not r.ok and r.user_message == "API connection error"
    assert "test-not-a-real-key" not in json.dumps(r.to_dict())


def test_daily_limit_moves_the_model_to_the_next_key(monkeypatch):
    client = GroqClient(api_key="first-test-key")
    client.api_keys = ["first-test-key", "second-test-key"]
    calls = []

    def fake_call(model, messages, max_tokens, slot):
        calls.append((model, slot))
        if slot == 0:
            return LLMResult(model, False, error_kind="daily_limit", key_slot=1)
        return LLMResult(model, True, text="ok", key_slot=2)

    monkeypatch.setattr(client, "_call", fake_call)
    assert client.chat("m", []).key_slot == 2
    assert client.chat("m", []).ok and calls == [("m", 0), ("m", 1), ("m", 1)]
    assert client.chat("other", []).ok and calls[-2:] == [("other", 0), ("other", 1)]


def test_failed_call_falls_back_to_the_direct_reading():
    out = answer(GroqClient(api_key=""), "openai/gpt-oss-120b", ctx())
    assert out["fallback"] and out["user_message"] == "API connection error"
    assert out["text"] == direct_reading(ctx())
    assert "Podiums: 11" in out["text"] and "Charles Leclerc" in out["text"]


def test_no_rows_means_no_model_call():
    class Never:
        def chat(self, *a, **k):
            raise AssertionError("the model must not be called without rows")
    empty = build_context("How many points did Norris score in 2015?", "driver_performance",
                          {"driver": "Lando Norris", "season": "2015"}, [{"template": "driver_stats", "rows": []}])
    out = answer(Never(), "openai/gpt-oss-120b", empty)
    assert out["text"] == "The knowledge graph has no data for that question." and out["user_message"] is None


def test_context_accepts_the_app_retrieval_objects():
    from retrieval.graph import TemplateResult
    tr = TemplateResult(name="driver_stats", intent="driver_performance", cypher="", params={},
                        columns=list(RESULTS[0]["rows"][0]), rows=RESULTS[0]["rows"], scope=[], graphical=False)
    assert build_context("q", "driver_performance", {}, [tr]) == build_context("q", "driver_performance", {}, RESULTS)


def test_explanation_falls_back_to_the_part_b_text():
    from llm.explanation import explain
    with open(os.path.join(ROOT, "eval", "results", "explanation_cases.json"), encoding="utf-8") as handle:
        case = json.load(handle)[0]
    out = explain(GroqClient(api_key=""), case["prompt"], case["context"])
    assert out["fallback"] and out["text"] == case["fallback"]


# --------------------------------------------------------------------------------------------- prompt
def test_prompt_has_persona_context_and_task():
    p = build_prompt(ctx(), "zero")
    assert p["system"] == PERSONA and "helpful assistant" not in PERSONA
    assert "CONTEXT (JSON):" in p["user"] and p["user"].rstrip().endswith(TASK_V1.splitlines()[-1])
    c = json.loads(p["user"].split("CONTEXT (JSON):\n")[1].split("\n\nTASK:")[0])
    assert c["question"] and c["intent"] == "driver_performance" and c["entities"]["driver"] == "Charles Leclerc"
    assert c["results"][0]["rows"][0][4] == 11 and c["scope_notes"]
    for rule in ("only the facts", "exactly", "do not contain", "scope", "Do not add a count, a name"):
        assert rule in TASK_V1


def test_few_shot_adds_only_the_examples():
    zero, few = build_prompt(ctx(), "zero"), build_prompt(ctx(), "few")
    assert few["system"] == zero["system"]
    assert few["user"].endswith(zero["user"])
    assert few["user"].count("ANSWER:") == len(EXAMPLES) and "ANSWER:" not in zero["user"]


def test_few_shot_as_chat_turns_ends_with_the_zero_shot_message():
    from llm.client import to_messages
    zero, chat = to_messages(build_prompt(ctx(), "zero")), to_messages(build_prompt(ctx(), "few_chat"))
    assert chat[0] == zero[0] and chat[-1] == zero[-1]
    assert [m["role"] for m in chat[1:-1]] == ["user", "assistant"] * len(EXAMPLES)
    assert chat[2]["content"] == EXAMPLES[0]["answer"]


def test_explanation_prompt_v1_is_the_saved_part_b_prompt_and_v2_changes_only_the_task():
    from prediction.explain import build_prompt as explanation_prompt
    with open(os.path.join(ROOT, "eval", "results", "explanation_cases.json"), encoding="utf-8") as handle:
        case = json.load(handle)[0]
    v1, v2 = explanation_prompt(case["context"], "v1"), explanation_prompt(case["context"], "v2")
    assert case["prompt"] in (v1, v2)          # Part B saved v1; rerunning its cases would save the app's v2
    assert v1["system"] == v2["system"] and v1["user"].split("TASK:")[0] == v2["user"].split("TASK:")[0]
    assert "three features with the largest contributions" in v2["user"]


def test_follow_up_and_clarification_context():
    c = build_context("And in 2020?", "driver_performance", {"driver": "Max Verstappen", "season": "2020"},
                      RESULTS, earlier_question="Points scored by Max Verstappen in 2021")
    assert "follow-up" in c["conversation"] and c["question"] == "And in 2020?"
    c = build_context("Lewis", "driver_performance", {"driver": "Lewis Hamilton"}, RESULTS,
                      earlier_question="How many wins did Hamilton have?", clarified_by="Lewis")
    assert c["question"] == "How many wins did Hamilton have?" and "Lewis" in c["conversation"]


def test_few_shot_examples_are_faithful_to_their_rows():
    for ex in examples():
        ok, extra_n, extra_names = M.faithfulness(ex["answer"], ex["context"])
        assert ok, (ex["id"], extra_n, extra_names)
    assert M.refused(EXAMPLES[2]["answer"], "lap")


def test_few_shot_questions_are_not_evaluated_questions():
    from tools.build_fewshot_rows import overlap_report
    from eval.eval_intents import MAX_EXAMPLE_OVERLAP
    assert max(score for score, *_ in overlap_report()) < MAX_EXAMPLE_OVERLAP


# --------------------------------------------------------------------------------------------- metrics
@pytest.mark.parametrize("written,value", [("291", 291.0), ("83.4%", 0.8338), ("83%", 0.8338), ("6.9%", 0.06875),
                                           ("+11 points", 0.1068), ("73%", 0.7274), ("2.19", 2.1870503),
                                           ("1\u202f916.5", 1916.5), ("1,566", 1566.0), ("10.1", 0.1015),
                                           ("10.2", 0.1015)])
def test_numbers_may_be_rounded_or_percentages(written, value):
    assert M.number_found(value, M.numbers(written))


def test_correctness_reads_gold_values_from_the_rows():
    rows = [{"template": "race_classification", "rows": [
        {"Driver": "A Driver", "Status": "Finished"}, {"Driver": "Max Verstappen", "Status": "Engine"},
        {"Driver": "Nicholas Latifi", "Status": "+1 Lap"}, {"Driver": "Mick Schumacher", "Status": "Collision"}]}]
    gold = M.gold_values([{"template": "race_classification", "column": "Driver", "rows": "all",
                           "where": {"column": "Status", "regex": r"^(Finished|\+\d+ Laps?)$", "negate": True}}], rows)
    assert gold == ["Max Verstappen", "Mick Schumacher"]
    assert M.correctness("Verstappen and Schumacher retired.", gold)[0]
    assert M.correctness("Only Verstappen retired.", gold)[:2] == (False, 0.5)
    assert M.correctness("No drivers changed teams.", [0])[0]


def test_faithfulness_catches_extra_numbers_and_names():
    assert M.faithfulness("Charles Leclerc took 11 podiums and 291 points in 2022.", ctx())[0]
    ok, nums, names = M.faithfulness("Leclerc took 11 podiums, 4 more than Carlos Sainz.", ctx())
    assert not ok and nums == [4.0] and names == ["Carlos Sainz"]
    assert M.faithfulness("Leclerc took eleven podiums.", ctx())[0]
    assert M.faithfulness("Leclerc had no one‑two finishes.", ctx())[0]
    assert M.faithfulness("Leclerc took seven wins.", ctx())[1] == ["seven"]
    assert M.faithfulness("The knowledge graph cannot compare the two drivers.", ctx())[0]
    assert not M.number_found(66.7 / 100, M.numbers("66%"))
    assert [v for v, _ in M.numbers("7\u202f2024 races, a 1,635 Elo")] == [7.0, 2024.0, 1635.0]


def test_possessives_and_other_forms_of_a_name_in_the_context_are_faithful():
    c = build_context("q", "head_to_head", {}, [{"template": "head_to_head", "rows": [
        {"Driver_A": "Lando Norris", "Driver_B": "Daniel Ricciardo", "Teams": "Red Bull"}]}])
    assert M.faithfulness("Norris was ahead of Ricciardo's car; Ricciardo’s team-mate drove for Red Bull Racing.", c)[0]
    assert M.faithfulness("The race was at the Circuit de Spa‑Francorchamps.",
                          {"rows": [["Circuit de Spa-Francorchamps"]]})[0]
    assert M.faithfulness("Alex Albon retired.", c)[2] == ["Albon"]


def test_refusal_needs_the_asked_thing_not_just_a_scope_sentence():
    assert M.refused("The results don't include tyre choices. Verstappen won.", "tyre")
    assert not M.refused("Verstappen won the race. Sprint races are not included.", "tyre")


def test_explanation_fidelity_and_causal_preflag():
    context = {"pushed_up": [{"feature": "grid_f", "contribution": 0.11},
                             {"feature": "quali_pos_d", "contribution": 0.10},
                             {"feature": "circuit_grid_prior", "contribution": 0.10}],
               "pushed_down": [{"feature": "drv_form_dnf", "contribution": -0.02}]}
    from prediction.feature_info import FEATURES
    labels = {f: i["label"] for f, i in FEATURES.items()}
    text = ("Starting from grid slot 1 pushed the estimate up by about 11 points, and the qualifying position "
            "added 10 more. His recent retirement rate pulled it down a little.")
    f = M.explanation_fidelity(text, context, labels)
    assert f["precision"] == 1.0 and f["top3_recall"] == pytest.approx(2 / 3)
    assert f["direction_checked"] == 3 and f["direction_agree"] == 3
    assert M.causal_preflag("He won because of his pole.") and not M.causal_preflag(text)


# --------------------------------------------------------------------------------------------- evaluation set
def test_sheet_takes_four_different_questions_per_intent():
    from eval.eval_llm import load_qa_items, question_kinds
    qa = load_qa_items()
    kinds = question_kinds(qa)
    assert kinds["QA04"] == kinds["QA05"]           # "And in 2020?" asks the 2021 points question again
    assert kinds["QA02"] != kinds["QA07"]           # wins at a circuit vs wins in a season
    assert kinds["QA45"] == kinds["QA48"]           # team changes for two other seasons
    for intent in {it["sheet_intent"] for it in qa}:
        assert len({kinds[it["id"]] for it in qa if it["sheet_intent"] == intent}) >= 4, intent


def test_saved_sheet_has_four_items_for_each_of_the_11_intents():
    import csv
    from collections import Counter
    from nlu.intents import INTENTS
    path = os.path.join(ROOT, "eval", "results", "llm", "run2", "qualitative_sheet.csv")
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    items = {(r["sheet_item"], r["intent"]) for r in rows}
    assert Counter(intent for _, intent in items) == {intent: 4 for intent in INTENTS}
    assert len(items) == 44 and len(rows) == 44 * 4
    assert all(r["answer"] for r in rows)


def test_every_qa_item_with_rows_has_gold_values():
    from eval.eval_llm import load_explanation_items, load_probe_items, load_qa_items
    qa = load_qa_items()
    assert len(qa) >= 30
    for it in qa:
        if it["kind"] == "answer":
            assert it["gold"], it["id"]
        else:
            assert it["asked"], it["id"]
    probes = load_probe_items(qa)
    assert len(probes) >= 5 and all(p["kind"] == "insufficient" for p in probes)
    expl = load_explanation_items()
    assert {e["predicted_podium"] for e in expl[:4]} == {True, False}
