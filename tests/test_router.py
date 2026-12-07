"""Template library and router tests (no Neo4j needed)."""

import re

import pytest

from nlu.entities import Season, Slots
from retrieval.router import plan, pre_race_calls
from retrieval.templates import TEMPLATES

WRITE_CLAUSES = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+apoc)\b", re.I)
MILESTONE2_RELS = {"AT_CIRCUIT", "IN_SEASON", "FOR_RACE", "BY_DRIVER", "FOR_CONSTRUCTOR", "HAS_STATUS"}
MILESTONE2_LABELS = {"Driver", "Constructor", "Circuit", "Season", "Status", "Race", "Result", "Qualifying", "PitStop"}


def one(a):
    return Season(a, a, "single", str(a), [])


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_template_is_read_only_and_uses_the_milestone2_schema(name):
    t = TEMPLATES[name]
    for cypher in filter(None, [t.cypher, t.subgraph]):
        assert not WRITE_CLAUSES.search(cypher)
        assert set(re.findall(r"\[\w*:(\w+)\]", cypher)) <= MILESTONE2_RELS
        assert set(re.findall(r"\(\w*:(\w+)", cypher)) <= MILESTONE2_LABELS
    assert set(re.findall(r"\$(\w+)", t.cypher + (t.subgraph or ""))) == set(t.params)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_template_ends_with_limit_or_aggregation(name):
    last = TEMPLATES[name].cypher.strip().split("\n")
    tail = " ".join(last[-12:])
    assert re.search(r"\bLIMIT\b", last[-1]) or re.search(r"\b(count|sum|avg|min|max|collect)\(", tail)


def test_relationship_directions_follow_milestone2():
    wrong = [r"\(\w*:Circuit[^)]*\)-\[:AT_CIRCUIT\]->", r"\(\w*:Season[^)]*\)-\[:IN_SEASON\]->",
             r"\(\w*:Race[^)]*\)-\[:FOR_RACE\]->", r"\(\w*:Driver[^)]*\)-\[:BY_DRIVER\]->",
             r"\(\w*:Constructor[^)]*\)-\[:FOR_CONSTRUCTOR\]->", r"\(\w*:Status[^)]*\)-\[:HAS_STATUS\]->"]
    for t in TEMPLATES.values():
        for pattern in wrong:
            assert not re.search(pattern, t.cypher), (t.name, pattern)


def test_at_least_three_templates_cross_two_or_more_hops():
    multi = [t for t in TEMPLATES.values() if "(2 hops)" in t.hops or "(3 hops)" in t.hops or "(4 hops)" in t.hops]
    assert len({t.intent for t in multi}) >= 3


@pytest.mark.parametrize("intent, slots, text, expected", [
    ("driver_performance", Slots(driver=1, circuit=9), "", ["driver_stats"]),
    ("driver_performance", Slots(driver=1, race=35), "", ["driver_race"]),
    ("constructor_season_stats", Slots(constructor=6, season=one(2022)), "", ["constructor_stats"]),
    ("constructor_season_stats", Slots(season=one(1988)), "", ["constructor_ranking"]),
    ("constructor_reliability", Slots(season=one(2023)), "", ["reliability_ranking"]),
    ("head_to_head", Slots(driver=846, driver2=817), "", ["head_to_head"]),
    ("race_result", Slots(race=1020), "", ["race_classification"]),
    ("circuit_facts", Slots(country="USA"), "", ["circuits_in_country"]),
    ("qualifying_grid", Slots(season=one(2023)), "", ["pole_ranking"]),
    ("pit_stops", Slots(race=1115), "", ["pit_race_summary", "pit_race_stops"]),
    ("season_history", Slots(season=one(2021)), "who led in 2021", ["season_overview", "season_standings"]),
    ("season_history", Slots(season=one(2021)), "who changed teams in 2021", ["team_changes"]),
    ("out_of_scope", Slots(), "", []),
    ("podium_prediction", Slots(driver=846), "", []),
])
def test_router_picks_the_template(intent, slots, text, expected):
    assert [c.name for c in plan(intent, slots, text)] == expected


def test_parameters_are_ids_and_numbers_never_user_text():
    calls = plan("driver_performance", Slots(driver=1, circuit=9, season=Season(1950, 2019, "before", "", [])),
                 "How many wins did Hamilton have at Silverstone before 2020?")
    p = calls[0].params
    assert p["driver"] == 1 and p["circuit"] == 9 and p["season_end"] == 2019
    assert "Hamilton" not in calls[0].template.cypher


def test_team_change_single_season_compares_with_the_previous_one():
    call = plan("season_history", Slots(season=one(2021)), "which drivers switched teams in 2021")[0]
    assert (call.params["season_a"], call.params["season_b"]) == (2020, 2021)


def test_pre_race_calls_are_restricted_to_earlier_races():
    calls = pre_race_calls(846, 1, 24, 2024, "2024-12-08")
    assert [c.name for c in calls] == ["pre_driver_circuit", "pre_driver_season", "pre_team_season"]
    for c in calls:
        assert "ra.date < date($before_date)" in c.template.cypher
