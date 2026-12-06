"""Automated checks of entity extraction against the CSVs the knowledge graph was built from.

Run:  python -m pytest tests -q
"""
from collections import Counter

import pytest

from nlu.entities import Slots, extract, resolve, resolve_reply
from nlu.gazetteer import ACRONYM_ONLY, CAPITALISED_ONLY, CONSTRUCTOR_AMBIGUOUS, NEVER_ALONE, get_gazetteer
from nlu.text import norm_phrase

G = get_gazetteer()


def slots_for(text, intent, cache=None, followup=False):
    return resolve(extract(text), intent, cache=cache, followup=followup)


# ---------------------------------------------------------------- drivers
def test_every_full_name_resolves_to_that_driver():
    wrong = []
    for did, d in G.drivers.items():
        s, clar = slots_for(f"How many wins did {d['name']} get in total?", "driver_performance")
        if clar is not None or s.driver != did:
            wrong.append(d["name"])
    assert not wrong, f"{len(wrong)} full names did not resolve: {wrong[:15]}"


def test_shared_surnames_always_ask():
    counts = Counter(norm_phrase(d["surname"]) for d in G.drivers.values())
    shared = [s for s, n in counts.items() if n > 1 and s not in NEVER_ALONE]
    assert len(shared) >= 40
    not_asked = []
    for surname in shared:
        written = next(d["surname"] for d in G.drivers.values() if norm_phrase(d["surname"]) == surname)
        _s, clar = slots_for(f"How many points did {written} score?", "driver_performance")
        if clar is None or clar.kind != "ambiguous_driver" or len(clar.candidates) != counts[surname]:
            not_asked.append(written)
    assert not not_asked, f"shared surnames that did not trigger a question: {not_asked}"


def test_unique_surnames_resolve():
    counts = Counter(norm_phrase(d["surname"]) for d in G.drivers.values())
    wrong = []
    for did, d in G.drivers.items():
        key = norm_phrase(d["surname"])
        if counts[key] > 1 or key in NEVER_ALONE or key in G.constructor_by_name:
            continue
        s, clar = slots_for(f"How many points did {d['surname']} score?", "driver_performance")
        if clar is not None or s.driver != did:
            wrong.append(d["name"])
    assert not wrong, f"unique surnames that did not resolve: {wrong[:15]}"


@pytest.mark.parametrize("text,expected", [
    ("how many points did hulkenberg score", "Nico Hülkenberg"),
    ("raikkonen podiums", "Kimi Räikkönen"),
    ("Pérez wins", "Sergio Pérez"),
    ("perez wins", "Sergio Pérez"),
    ("checo podiums", "Sergio Pérez"),
    ("Leclerc's average finish", "Charles Leclerc"),
])
def test_driver_forms(text, expected):
    s, clar = slots_for(text, "driver_performance")
    assert clar is None and G.drivers[s.driver]["name"] == expected


@pytest.mark.parametrize("text", [
    "Who was the fastest driver in May 2019?",
    "Which driver had the best speed in 2010?",
    "What was said about the race in 2015?",
    "Which era was the most competitive?",
])
def test_everyday_words_are_not_drivers(text):
    assert not extract(text).of_kind("driver", "dual")


# ---------------------------------------------------------------- constructors
def test_every_constructor_name_resolves():
    wrong = []
    for cid, c in G.constructors.items():
        key = norm_phrase(c["name"])
        if key in CONSTRUCTOR_AMBIGUOUS:
            continue
        written = c["name"].upper() if key in ACRONYM_ONLY else (c["name"].title() if key in CAPITALISED_ONLY else c["name"])
        s, clar = slots_for(f"How many points did {written} score in total?", "constructor_season_stats")
        if clar is not None or s.constructor != cid:
            wrong.append(c["name"])
    assert not wrong, f"constructor names that did not resolve: {wrong}"


@pytest.mark.parametrize("text,expected", [
    ("Number of race wins for redbull in 2023", "Red Bull"),
    ("How many one-two finishes did mercedes amg have in 2015?", "Mercedes"),
    ("haas points 2018", "Haas F1 Team"),
    ("alpha tauri points 2021", "AlphaTauri"),
    ("vcarb points 2024", "RB F1 Team"),
])
def test_constructor_aliases(text, expected):
    s, clar = slots_for(text, "constructor_season_stats")
    assert clar is None and G.constructors[s.constructor]["name"] == expected


def test_lotus_is_ambiguous():
    _s, clar = slots_for("How many wins did Lotus get in 2013?", "constructor_season_stats")
    assert clar.kind == "ambiguous_constructor" and clar.candidates[0]["label"].startswith("Lotus F1")


def test_renamed_team_uses_milestone1_lineage():
    _s, clar = slots_for("How reliable was Alpine in 2015?", "constructor_reliability")
    assert clar.kind == "renamed_team" and clar.suggestion["label"] == "Lotus F1"
    assert resolve_reply("yes", clar) == {"constructor": clar.suggestion["id"]}


def test_team_and_driver_with_same_name_use_the_season():
    s, _ = slots_for("How many podiums did Prost get in 1988?", "driver_performance")
    assert G.drivers[s.driver]["name"] == "Alain Prost"
    s, _ = slots_for("How many points did Williams score in 2019?", "constructor_season_stats")
    assert G.constructors[s.constructor]["name"] == "Williams"


# ---------------------------------------------------------------- circuits and countries
def test_every_circuit_name_resolves():
    wrong = []
    for cid, c in G.circuits.items():
        s, clar = slots_for(f"Where is {c['name']}?", "circuit_facts")
        if clar is not None or s.circuit != cid:
            wrong.append(c["name"])
    assert not wrong, f"circuit names that did not resolve: {wrong}"


def test_every_circuit_location_resolves_or_asks():
    wrong = []
    for cid, c in G.circuits.items():
        s, clar = slots_for(f"How many races were held in {c['location']}?", "circuit_facts")
        ok = (s.circuit == cid) or (clar is not None and cid in [x["id"] for x in clar.candidates])
        if not ok:
            wrong.append((c["name"], c["location"]))
    assert not wrong, f"circuit locations that did not resolve: {wrong}"


@pytest.mark.parametrize("text,ref", [("Where is COTA?", "americas"), ("Interlagos races", "interlagos"),
                                      ("How many races at Spa?", "spa"), ("Where is Monaco?", "monaco"),
                                      ("Who won the most at Yas Marina?", "yas_marina")])
def test_circuit_aliases(text, ref):
    s, clar = slots_for(text, "circuit_facts")
    assert clar is None and G.circuits[s.circuit]["ref"] == ref


def test_country():
    s, clar = slots_for("Which circuits in Italy have hosted Formula 1?", "circuit_facts")
    assert clar is None and s.country == "Italy"
    s, _ = slots_for("Which circuits in the United States hosted a race?", "circuit_facts")
    assert s.country == "USA"            # Milestone 1 COUNTRY_FIX


# ---------------------------------------------------------------- races
def test_every_race_resolves_by_name_and_year():
    wrong = []
    for r in G.races.itertuples():
        s, clar = slots_for(f"Who won the {r.year} {r.name}?", "race_result")
        if clar is not None or s.race != r.raceId:
            wrong.append(f"{r.year} {r.name}")
    assert not wrong, f"{len(wrong)} races did not resolve: {wrong[:10]}"


@pytest.mark.parametrize("text,expected", [
    ("Who won the 2019 German GP?", "2019 German Grand Prix"),
    ("Who won the 2019 Germany Grand Prix?", "2019 German Grand Prix"),
    ("Who stood on the podium at Monaco in 2021?", "2021 Monaco Grand Prix"),
    ("Results of the 2021 US GP", "2021 United States Grand Prix"),
    ("Who won the 2022 Brazilian Grand Prix?", "2022 São Paulo Grand Prix"),
])
def test_race_forms(text, expected):
    s, clar = slots_for(text, "race_result")
    assert clar is None and G.race_label(s.race) == expected


def test_race_without_year_asks_for_the_year():
    _s, clar = slots_for("Who won the German GP?", "race_result")
    assert clar.kind == "missing" and "Which year" in clar.question


def test_two_races_at_one_circuit_asks():
    _s, clar = slots_for("Who won at Silverstone in 2020?", "race_result")
    assert clar.kind == "ambiguous_race" and len(clar.candidates) == 2


# ---------------------------------------------------------------- seasons
@pytest.mark.parametrize("text,start,end,kind", [
    ("points in 2019", 2019, 2019, "single"),
    ("between 2014 and 2021", 2014, 2021, "range"),
    ("from 2016 to 2020", 2016, 2020, "range"),
    ("2014-2021", 2014, 2021, "range"),
    ("2014–2021", 2014, 2021, "range"),
    ("before 2020", 1950, 2019, "before"),
    ("since 2010", 2010, 2024, "since"),
    ("in the 1990s", 1990, 1999, "decade"),
    ("between 2020 and 2021", 2020, 2021, "range"),
])
def test_seasons(text, start, end, kind):
    season = extract(text).season
    assert (season.start, season.end, season.kind) == (start, end, kind)


# ---------------------------------------------------------------- ambiguity and missing values
def test_schumacher_asks_and_lists_years():
    _s, clar = slots_for("How many wins did Schumacher get in 2004?", "driver_performance")
    assert clar.kind == "ambiguous_driver" and len(clar.candidates) == 3
    assert clar.candidates[0]["label"].startswith("Michael Schumacher")          # raced in 2004: listed first
    assert resolve_reply("Michael", clar) == {"driver": clar.candidates[0]["id"]}
    assert resolve_reply("the second one", clar) == {"driver": clar.candidates[1]["id"]}


def test_missing_driver_asks():
    _s, clar = slots_for("How many wins in 2010?", "driver_performance")
    assert clar.kind == "missing" and clar.slot == "driver"


# ---------------------------------------------------------------- entity cache (brief 1.b examples)
def _cache(text, intent):
    s, clar = slots_for(text, intent)
    assert clar is None
    return s


def test_and_in_2020_keeps_driver_replaces_season():
    cache = _cache("How many points did Fernando Alonso score in 2019?", "driver_performance")
    s, clar = slots_for("And in 2020?", "driver_performance", cache=cache, followup=True)
    assert clar is None and s.driver == cache.driver and s.season.start == 2020


def test_what_about_norris_keeps_season_replaces_driver():
    cache = _cache("How many points did Fernando Alonso score in 2019?", "driver_performance")
    s, clar = slots_for("What about Norris?", "driver_performance", cache=cache, followup=True)
    assert clar is None and G.drivers[s.driver]["name"] == "Lando Norris" and s.season.start == 2019


def test_bare_year_and_pronoun_reuse_driver():
    cache = _cache("How many points did Fernando Alonso score in 2019?", "driver_performance")
    s, _ = slots_for("2021?", "driver_performance", cache=cache, followup=True)
    assert s.driver == cache.driver and s.season.start == 2021
    s, clar = slots_for("How many points did he score in 2019?", "driver_performance", cache=cache)
    assert clar is None and s.driver == cache.driver


def test_followup_same_race_new_year():
    cache = _cache("Who won the 2019 German Grand Prix?", "race_result")
    s, clar = slots_for("And the 2018 edition?", "race_result", cache=cache, followup=True)
    assert clar is None and G.race_label(s.race) == "2018 German Grand Prix"


def test_new_question_does_not_inherit_optional_slots():
    cache = _cache("How many points did Fernando Alonso score in 2019?", "driver_performance")
    s, clar = slots_for("Who won the 2021 Monaco Grand Prix?", "race_result", cache=cache)
    assert clar is None and s.driver is None
