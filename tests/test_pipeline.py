"""Multi-turn checks: clarifying questions, follow-ups and the entity cache (brief 1.a / 1.b)."""
from nlu.gazetteer import get_gazetteer
from nlu.pipeline import NLUSession

G = get_gazetteer()


def name(driver_id):
    return G.drivers[driver_id]["name"]


def test_ambiguous_name_then_answer():
    s = NLUSession()
    t = s.process("How many wins did Schumacher get in 2004?")
    assert t.status == "clarify" and "Michael Schumacher" in t.message
    t = s.process("Michael")
    assert t.status == "ready" and t.intent == "driver_performance"
    assert name(t.slots.driver) == "Michael Schumacher" and t.slots.season.start == 2004


def test_brief_cache_examples_and_out_of_domain_keeps_cache():
    s = NLUSession()
    t = s.process("How many points did Fernando Alonso score in 2019?")
    assert t.status == "ready"
    t = s.process("And in 2020?")
    assert t.followup and name(t.slots.driver) == "Fernando Alonso" and t.slots.season.start == 2020
    t = s.process("What about Norris?")
    assert name(t.slots.driver) == "Lando Norris" and t.slots.season.start == 2020
    t = s.process("What is the capital of France?")
    assert t.status == "out_of_scope"
    assert s.cache_display()["driver"] == "Lando Norris"           # an out-of-domain question does not clear it
    t = s.process("2021?")
    assert t.status == "ready" and name(t.slots.driver) == "Lando Norris" and t.slots.season.start == 2021
    t = s.process("How many points did he score in 2019?")
    assert t.status == "ready" and name(t.slots.driver) == "Lando Norris" and t.slots.season.start == 2019


def test_missing_year_then_answer():
    s = NLUSession()
    t = s.process("Who won the German GP?")
    assert t.status == "clarify" and "Which year" in t.message
    t = s.process("2019")
    assert t.status == "ready" and G.race_label(t.slots.race) == "2019 German Grand Prix"


def test_renamed_team_answer_yes():
    s = NLUSession()
    t = s.process("How reliable was Alpine in 2015?")
    assert t.status == "clarify" and "Lotus F1" in t.message
    t = s.process("yes")
    assert t.status == "ready" and G.constructors[t.slots.constructor]["name"] == "Lotus F1"


def test_followup_keeps_cached_intent_and_asks_before_switching_to_a_team():
    s = NLUSession()
    s.process("How many points did Fernando Alonso score in 2019?")
    t = s.process("what about ferrari")
    assert t.status == "clarify" and t.intent == "driver_performance"      # cached intent kept (brief 1.a)
    t = s.process("yes")
    assert t.intent == "constructor_season_stats" and G.constructors[t.slots.constructor]["name"] == "Ferrari"
    assert t.slots.season.start == 2019


def test_followup_switch_declined():
    s = NLUSession()
    s.process("How many points did Fernando Alonso score in 2019?")
    assert s.process("what about ferrari").status == "clarify"
    t = s.process("no")
    assert t.status == "rephrase" and s.cache_display()["driver"] == "Fernando Alonso"


def test_followup_same_kind_keeps_intent_without_asking():
    s = NLUSession()
    s.process("How many points did Ferrari collect in 2018?")
    t = s.process("what about mclaren")
    assert t.status == "ready" and t.intent == "constructor_season_stats"
    assert G.constructors[t.slots.constructor]["name"] == "McLaren" and t.slots.season.start == 2018


def test_new_question_instead_of_an_answer():
    s = NLUSession()
    assert s.process("How many wins did Schumacher get in 2004?").status == "clarify"
    t = s.process("Who won the 2019 German Grand Prix?")
    assert t.status == "ready" and t.intent == "race_result"


def test_followup_race_new_edition_and_new_intent_reuses_race():
    s = NLUSession()
    s.process("Who won the 2019 German Grand Prix?")
    t = s.process("Who was on pole?")
    assert t.intent == "qualifying_grid" and G.race_label(t.slots.race) == "2019 German Grand Prix"
    t = s.process("And the 2018 edition?")
    assert t.status == "ready" and G.race_label(t.slots.race) == "2018 German Grand Prix"


def test_prediction_prefill():
    s = NLUSession()
    t = s.process("Could Piastri get a podium at Silverstone 2024 starting 3rd?")
    assert t.intent == "podium_prediction" and t.status == "ready"
    assert name(t.slots.driver) == "Oscar Piastri" and G.race_label(t.slots.race) == "2024 British Grand Prix"
    assert t.slots.grid_position == 3


# ---- the two entity-cache rules corrected in Part D (docs/part_d_app_and_integration.md, section 7) ----------

def test_new_question_naming_its_own_race_does_not_take_the_cached_race():
    s = NLUSession()
    s.process("Who won the 2019 German Grand Prix?")
    t = s.process("Who won the 2021 Monaco Grand Prix?")
    assert t.status == "ready" and not t.followup
    assert G.race_label(t.slots.race) == "2021 Monaco Grand Prix"


def test_new_question_naming_a_race_not_held_that_year_asks():
    s = NLUSession()
    s.process("Who won the 2019 German Grand Prix?")
    t = s.process("Who won the 2021 German GP?")
    assert t.status == "clarify" and "no German Grand Prix in 2021" in t.message


def test_new_question_replaces_the_cache():
    s = NLUSession()
    s.process("How many wins did Lewis Hamilton get in 2019?")
    t = s.process("Who won the 2019 German Grand Prix?")
    assert t.status == "ready" and not t.followup
    assert s.cache.driver is None                                   # the earlier driver does not stay behind
    assert s.cache_display() == {"intent": "race_result", "race": "2019 German Grand Prix", "season": "2019"}


def test_he_right_after_a_driver_question_uses_that_driver():
    s = NLUSession()
    s.process("How many wins did Lewis Hamilton get in 2019?")
    t = s.process("How many podiums did he get in 2020?")
    assert t.status == "ready" and name(t.slots.driver) == "Lewis Hamilton" and t.slots.season.start == 2020


def test_he_after_an_unrelated_race_question_asks_which_driver():
    s = NLUSession()
    s.process("How many wins did Lewis Hamilton get in 2019?")
    s.process("Who won the 2019 German Grand Prix?")                 # "he" could now be Hamilton or the winner
    t = s.process("How many podiums did he get in 2020?")
    assert t.status == "clarify" and t.message == "Which driver do you mean?"
