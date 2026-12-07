"""Choose the Cypher template(s) for a classified question and build their parameters.

The intent decides the family of templates; the entities that were extracted (Part A) decide which
member of the family runs. A question type may need more than one template (brief section 2.b): for
example a race's pit stops are answered by a summary row and by the list of the fastest stops.

Only one choice reads the wording of the question: season_history runs the team-changes template when
the question talks about changing or switching teams. Everything else is decided by the slots.
"""

import re
from dataclasses import dataclass, field

from nlu.gazetteer import RACE_RENAMES, get_gazetteer
from retrieval.definitions import MECHANICAL_STATUSES
from retrieval.templates import TEMPLATES

TEAM_CHANGE = re.compile(r"\b(chang\w*|switch\w*|mov(e|ed|es|ing)|swap\w*|transfer\w*|join\w*|left|leave)\b",
                         re.IGNORECASE)

# Default row limits when the question does not ask for a top-N.
DEFAULT_TOP_N = {
    "race_classification": 30,
    "constructor_ranking": 10,
    "pole_ranking": 10,
    "season_standings": 10,
    "circuit_winners": 5,
    "pit_race_stops": 10,
    "pit_season_fastest": 5,
}

# Milestone 1 ranked teams only with at least 40 starts in a period (section 3.3). For a single season
# that would hide most part-season teams, so one season needs 10 starts. A named team is always shown.
MIN_STARTS_PERIOD = 40
MIN_STARTS_ONE_SEASON = 10


@dataclass
class TemplateCall:
    name: str
    params: dict = field(default_factory=dict)

    @property
    def template(self):
        return TEMPLATES[self.name]


def _season_params(slots):
    season = slots.season
    if season is None:
        return {"season_start": None, "season_end": None, "years": None}
    return {"season_start": season.start, "season_end": season.end,
            "years": list(season.years) if season.kind == "list" and season.years else None}


def _race_names(name):
    for group in RACE_RENAMES:
        if name in group:
            return sorted(group)
    return [name]


def _lineage_pairs(gaz, year):
    pairs = []
    for cid, c in gaz.constructors.items():
        if year in c["seasons"]:
            lin = gaz.lineage(cid, year)
            if lin is not None:
                pairs.append([cid, lin])
    return pairs


def base_params(slots, gaz=None):
    """Every value a template may use, taken from the resolved slots (ids and numbers only)."""
    gaz = gaz or get_gazetteer()
    p = {
        "driver": slots.driver,
        "driver2": slots.driver2,
        "constructor": slots.constructor,
        "circuit": slots.circuit,
        "race": slots.race,
        "top_n": slots.top_n,
        "grid_position": slots.grid_position,
        "circuit_ids": None,
        "race_names": None,
        "mechanical": MECHANICAL_STATUSES,
    }
    p.update(_season_params(slots))
    if slots.country is not None and slots.circuit is None:
        p["circuit_ids"] = sorted(cid for cid, c in gaz.circuits.items() if c["country"] == slots.country)
    if slots.race_name is not None and slots.race is None:
        p["race_names"] = _race_names(slots.race_name)
    return p


def plan(intent, slots, text="", gaz=None):
    """The template calls for one question. Returns [] for intents that do not query the graph."""
    gaz = gaz or get_gazetteer()
    p = base_params(slots, gaz)
    names = []

    if intent == "driver_performance":
        names = ["driver_race"] if slots.race is not None else ["driver_stats"]

    elif intent == "constructor_season_stats":
        names = ["constructor_stats"] if slots.constructor is not None else ["constructor_ranking"]

    elif intent == "constructor_reliability":
        if slots.constructor is not None:
            names, p["min_starts"] = ["reliability_team"], 1
        else:
            one_season = p["season_start"] is not None and p["season_start"] == p["season_end"]
            names = ["reliability_ranking"]
            p["min_starts"] = MIN_STARTS_ONE_SEASON if one_season else MIN_STARTS_PERIOD

    elif intent == "head_to_head":
        names = ["head_to_head"]

    elif intent == "race_result":
        names = ["driver_race"] if slots.driver is not None else ["race_classification"]

    elif intent == "circuit_facts":
        if slots.circuit is not None:
            names = ["circuit_info", "circuit_winners"]
        else:
            names = ["circuits_in_country"]

    elif intent == "qualifying_grid":
        if slots.race is not None:
            names = ["race_grid"]
        elif slots.driver is not None:
            names = ["driver_qualifying"]
        else:
            names = ["pole_ranking"]

    elif intent == "pit_stops":
        if slots.race is not None:
            names = ["pit_race_summary", "pit_race_stops"]
        elif slots.driver is not None or slots.constructor is not None:
            names = ["pit_season_drivers", "pit_season_fastest"]
        else:
            names = ["pit_season_overview", "pit_season_fastest"]

    elif intent == "season_history":
        if TEAM_CHANGE.search(text or ""):
            names = ["team_changes"]
            start, end = p["season_start"], p["season_end"]
            a, b = (start - 1, start) if start == end else (start, end)
            p.update(season_a=a, season_b=b, lineage_a=_lineage_pairs(gaz, a), lineage_b=_lineage_pairs(gaz, b))
        else:
            names = ["season_overview", "season_standings"]

    calls = []
    for name in names:
        t = TEMPLATES[name]
        params = {k: p.get(k) for k in t.params}
        if "top_n" in params and params["top_n"] is None:
            params["top_n"] = DEFAULT_TOP_N.get(name, 10)
        calls.append(TemplateCall(name, params))
    return calls


def pre_race_calls(driver, constructor, circuit, season, before_date):
    """Template calls for the pre-race graph facts of a podium explanation (brief section 4.c).

    before_date is the scored race's date (ISO text); every template keeps only earlier races.
    """
    p = {"driver": driver, "constructor": constructor, "circuit": circuit, "season": season,
         "before_date": before_date, "mechanical": MECHANICAL_STATUSES}
    names = ["pre_driver_circuit", "pre_driver_season", "pre_team_season"]
    return [TemplateCall(n, {k: p[k] for k in TEMPLATES[n].params}) for n in names]
