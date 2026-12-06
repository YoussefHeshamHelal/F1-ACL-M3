"""The intent label set: 9 knowledge-graph question types + podium prediction + out of scope.

Each intent is a *family* of questions (e.g. "wins for a driver at a circuit" covers every driver
and every circuit). The descriptions below are the single source of truth for what belongs where;
they are used by both classifiers, the labelled test set and the LLM prompt.

Brief table row -> intents:
  Driver performance       -> driver_performance
  Constructor performance  -> constructor_season_stats, constructor_reliability
  Head-to-head             -> head_to_head
  Race and circuit facts   -> race_result, circuit_facts
  Qualifying and grid      -> qualifying_grid
  Pit stops and strategy   -> pit_stops
  Season and history       -> season_history
  (required extras)        -> podium_prediction, out_of_scope
"""

INTENTS = {
    "driver_performance": {
        "description": "One driver's race results: points, wins, podiums, races started, finishes, "
                       "retirements (DNFs), average or best finishing position - in a season, a range "
                       "of seasons, a whole career, or at one circuit.",
        "required": ["driver"],
        "optional": ["season_range", "circuit"],
        "m2_overlap": "Query 1 (season points and wins), Query 4 (record at a circuit)",
    },
    "constructor_season_stats": {
        "description": "One team's race results (points, wins, podiums, one-two finishes, best "
                       "finish) in a season or range of seasons, or which team scored the most of "
                       "these in a season.",
        "required": [],
        "optional": ["constructor", "season_range"],
        "m2_overlap": None,
    },
    "constructor_reliability": {
        "description": "How reliable a team was over a period: share of classified finishes, "
                       "retirements, mechanical failures - for one team or a ranking of teams.",
        "required": ["season_range"],
        "optional": ["constructor"],
        "m2_overlap": "Query 2 (reliability 2014-2021)",
    },
    "head_to_head": {
        "description": "Two drivers compared directly, usually as team-mates in shared races: "
                       "who finished ahead more often, shared races, results against each other.",
        "required": ["driver", "driver2"],
        "optional": ["constructor", "season_range"],
        "m2_overlap": "Query 3 (Hamilton vs Bottas)",
    },
    "race_result": {
        "description": "What happened in one specific race: winner, podium, top finishers, a "
                       "driver's finishing position, who retired, fastest lap.",
        "required": ["race"],
        "optional": ["driver"],
        "m2_overlap": None,
    },
    "circuit_facts": {
        "description": "Facts about a circuit: where it is, how many races it has held, its first "
                       "or last race, circuits in a country, who has won most there.",
        "required": ["circuit_or_country"],
        "optional": ["season_range"],
        "m2_overlap": None,
    },
    "qualifying_grid": {
        "description": "Qualifying and the starting grid: pole positions, qualifying positions, Q3 "
                       "appearances, grid slots, places gained or lost from grid to finish.",
        "required": ["race_or_driver_season"],
        "optional": ["driver", "season_range", "race"],
        "m2_overlap": None,
    },
    "pit_stops": {
        "description": "Pit stops: fastest or slowest stop, number of stops, average stops per "
                       "driver, pit-stop times of a driver or team (data from 2011).",
        "required": ["race_or_season"],
        "optional": ["driver", "constructor"],
        "m2_overlap": None,
    },
    "season_history": {
        "description": "Season-level facts: championship points leader or standings (Grand Prix "
                       "points), number of races or drivers in a season, most wins in a season, "
                       "drivers who changed teams between seasons.",
        "required": ["season_range"],
        "optional": [],
        "m2_overlap": "Query 5 (team changes) is one of its templates",
    },
    "podium_prediction": {
        "description": "A request to predict whether a driver will finish on the podium (top "
                       "three) in a race, or their chances of doing so - routed to the Milestone 1 "
                       "podium model.",
        "required": ["driver"],
        "optional": ["race"],
        "m2_overlap": None,
    },
    "out_of_scope": {
        "description": "Anything the knowledge graph cannot answer: questions outside Formula 1, "
                       "and F1 topics not in the graph (tyres, weather, lap-by-lap times, sprint "
                       "races, salaries, team staff, car specifications, rules explanations).",
        "required": [],
        "optional": [],
        "m2_overlap": None,
    },
}

LABELS = list(INTENTS)
KG_INTENTS = [label for label in LABELS if label not in ("podium_prediction", "out_of_scope")]

# Extra outcome a classifier may return instead of a label: it is not confident enough and asks the
# user to rephrase. In the evaluation it always counts as a wrong prediction.
REPHRASE = "ask_rephrase"
