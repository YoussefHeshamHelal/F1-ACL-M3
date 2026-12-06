"""Every example question quoted in the Milestone 3 brief, through the full Part A flow."""
import pytest

from nlu.gazetteer import get_gazetteer
from nlu.pipeline import NLUSession

G = get_gazetteer()


@pytest.mark.parametrize("question,intent,expected", [
    ("How many podiums did Leclerc get in 2022?", "driver_performance", {"driver": "Charles Leclerc", "season": "2022"}),
    ("How reliable was Williams between 2014 and 2021?", "constructor_reliability",
     {"constructor": "Williams", "season": "2014-2021"}),
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head",
     {"driver": "Lando Norris", "driver2": "Daniel Ricciardo", "constructor": "McLaren"}),
    ("Who won the 2019 German Grand Prix?", "race_result", {"race": "2019 German Grand Prix"}),
    ("Which driver gained the most places from the grid at Monza in 2021?", "qualifying_grid",
     {"race": "2021 Italian Grand Prix"}),
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops", {"race": "2023 Qatar Grand Prix"}),
    ("Which drivers changed teams between 2020 and 2021?", "season_history", {"season": "2020-2021"}),
    ("Predict Norris at the 2024 Miami Grand Prix", "podium_prediction",
     {"driver": "Lando Norris", "race": "2024 Miami Grand Prix"}),
])
def test_brief_example_questions(question, intent, expected):
    t = NLUSession().process(question)
    assert t.status == "ready" and t.intent == intent
    shown = t.slots.display()
    for key, value in expected.items():
        assert shown[key] == value


def test_brief_hamilton_example_asks_then_answers():
    s = NLUSession()
    t = s.process("How many wins did Hamilton have at Silverstone before 2020?")
    assert t.status == "clarify" and t.clarification.kind == "ambiguous_driver"   # Lewis / Duncan Hamilton
    t = s.process("Lewis")
    shown = t.slots.display()
    assert t.status == "ready" and t.intent == "driver_performance"
    assert shown["driver"] == "Lewis Hamilton" and shown["circuit"] == "Silverstone Circuit"
    assert shown["season"] == "before 2020"


def test_brief_schumacher_example_asks():
    t = NLUSession().process("How many wins did Schumacher get in 2004?")
    assert t.status == "clarify" and len(t.clarification.candidates) == 3


def test_brief_out_of_domain_questions_are_refused():
    for q in ("What is the capital of Australia?", "What tyres did Hamilton use at the 2021 British GP?"):
        assert NLUSession().process(q).status == "out_of_scope"
