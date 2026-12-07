"""How each of the 38 Milestone 1 features is shown and checked in the manual prediction form.

The definitions are the Milestone 1 ones (notebook section 4, `build_features`). The valid range of each
feature is not typed here: it is the smallest to largest value of that feature over every modelling row
1950-2024 (models/podium/meta.json `data_min` / `data_max`), so it is justified by the data. A value
outside the training seasons' range (1950-2019) is accepted with a warning, as Milestone 1's
`predict_podium` did.

`kind`:  int    - whole number
         float  - decimal number (`step` is the input step)
         bool   - yes / no (stored as 1 / 0)
`derived`: computed from other fields by the Milestone 1 formula and shown read-only, so the record can
           never contradict itself (for example grid_penalty_d = grid_f - quali_pos_d).
`no_history`: the 18 features that Milestone 1 leaves empty when there is no history (a season opener, a
              debut, a first visit). The form offers a "no history" box for them instead of a number; the
              model then uses the missing-value branch it learned in training. Any other empty field is
              refused.
"""

# Milestone 1 era starts (section 4.1, REG_CHANGES): years_since_reg_change = season - last era start.
REG_CHANGES = [1950, 1958, 1966, 1977, 1989, 1995, 2009, 2014, 2022]

FORM_NOTE = ("exponentially weighted over all earlier races, recent races count most (half-life 5 races; "
             "Milestone 1 chose this window in section 4.2)")

FEATURES = {
    # ---------------------------------------------------------------- grid
    "grid_f": dict(group="grid", label="Starting grid slot", kind="int", unit="slot",
                   help="Grid slot after penalties (1 = pole). A pit-lane start is the slot behind the last car."),
    "pit_lane_start": dict(group="grid", label="Starts from the pit lane", kind="bool",
                           help="Yes if the car starts from the pit lane (grid 0 in the official results)."),
    # ---------------------------------------------------------------- qualifying
    "quali_pos_d": dict(group="qualifying", label="Qualifying position", kind="int", unit="position",
                        help="Position in qualifying. Before 1994 (no qualifying records) Milestone 1 takes it "
                             "from the grid."),
    "grid_penalty_d": dict(group="qualifying", label="Places lost or gained from qualifying to grid", kind="int",
                           unit="places", derived="grid_f - quali_pos_d",
                           help="Grid slot minus qualifying position: positive = penalty, negative = promoted."),
    "quali_source": dict(group="qualifying", label="Qualifying position taken from the grid", kind="bool",
                         help="Yes when there is no qualifying record (most races before 1994)."),
    # ---------------------------------------------------------------- standings (after the previous race)
    "drv_champ_pos": dict(group="standings", label="Driver's championship position before the race", kind="int",
                          unit="position", no_history="season opener (no standings yet)",
                          help="Official drivers' standings after the previous race of the season."),
    "drv_points_share": dict(group="standings", label="Driver's points as a share of the leader's", kind="float",
                             step=0.01, unit="0-1", no_history="season opener (no standings yet)",
                             help="Driver's points divided by the championship leader's points (1 = leader)."),
    "drv_wins": dict(group="standings", label="Driver's wins so far this season", kind="int", unit="wins",
                     no_history="season opener (no standings yet)", help="Wins before this race in the season."),
    "con_champ_pos": dict(group="standings", label="Team's championship position before the race", kind="int",
                          unit="position", no_history="season opener or no constructors' championship (before 1958)",
                          help="Constructors' standings after the previous race (team lineage)."),
    "con_points_share": dict(group="standings", label="Team's points as a share of the leading team's",
                             kind="float", step=0.01, unit="0-1",
                             no_history="season opener or no constructors' championship (before 1958)",
                             help="Team's points divided by the leading team's points (1 = leader)."),
    "season_opener": dict(group="standings", label="First race of the season", kind="bool",
                          help="Yes for the first race of a season (standings are then empty)."),
    # ---------------------------------------------------------------- driver form
    "drv_form_podium": dict(group="driver_form", label="Driver's recent podium rate", kind="float", step=0.01,
                            unit="0-1", no_history="debut (no earlier race)",
                            help="Share of recent races finished on the podium, " + FORM_NOTE + "."),
    "drv_form_finish": dict(group="driver_form", label="Driver's recent average finish", kind="float", step=0.1,
                            unit="position", no_history="debut (no earlier race)",
                            help="Average finishing position in recent races, " + FORM_NOTE + "."),
    "drv_form_dnf": dict(group="driver_form", label="Driver's recent retirement rate", kind="float", step=0.01,
                         unit="0-1", no_history="debut (no earlier race)",
                         help="Share of recent races not finished, " + FORM_NOTE + "."),
    "drv_form_n": dict(group="driver_form", label="Earlier races behind the form values", kind="int",
                       unit="races (max 10)", help="How many earlier races the form is based on, capped at 10."),
    # ---------------------------------------------------------------- constructor form
    "con_form_podium": dict(group="constructor_form", label="Team's recent podium rate", kind="float", step=0.01,
                            unit="0-1", no_history="team's first race",
                            help="Share of the team's cars on the podium in recent races, " + FORM_NOTE + "."),
    "con_form_best": dict(group="constructor_form", label="Team's recent best finish", kind="float", step=0.1,
                          unit="position", no_history="team's first race",
                          help="Average best-placed car of the team in recent races, " + FORM_NOTE + "."),
    "con_form_mech": dict(group="constructor_form", label="Team's recent mechanical failure rate", kind="float",
                          step=0.01, unit="0-1", no_history="team's first race",
                          help="Share of the team's cars retiring with a mechanical failure, " + FORM_NOTE + "."),
    # ---------------------------------------------------------------- experience
    "drv_starts": dict(group="experience", label="Driver's earlier Grand Prix starts", kind="int", unit="starts",
                       help="Number of earlier races the driver started."),
    "drv_age": dict(group="experience", label="Driver's age on race day", kind="float", step=0.1, unit="years",
                    help="Age in years on the race date."),
    "rookie_season": dict(group="experience", label="Driver's first season", kind="bool",
                          help="Yes if this is the driver's first Formula 1 season."),
    "team_starts": dict(group="experience", label="Team's earlier races", kind="int", unit="races",
                        help="Number of earlier races of the team (lineage, so renames count as one team)."),
    # ---------------------------------------------------------------- circuit history
    "drv_circuit_starts": dict(group="circuit_history", label="Driver's earlier starts at this circuit",
                               kind="int", unit="starts", help="Earlier races of the driver at this circuit."),
    "drv_circuit_podium": dict(group="circuit_history", label="Driver's podium rate at this circuit", kind="float",
                               step=0.01, unit="0-1", no_history="first visit to this circuit",
                               help="Share of the driver's earlier races here finished on the podium."),
    "team_circuit_podium": dict(group="circuit_history", label="Team's podium rate at this circuit", kind="float",
                                step=0.01, unit="0-1", no_history="team's first visit to this circuit",
                                help="Share of the team's earlier races here with a car on the podium."),
    # ---------------------------------------------------------------- ratings
    "drv_elo": dict(group="ratings", label="Driver Elo rating", kind="float", step=1, unit="points (start 1500)",
                    help="Rating from head-to-head finishing order in all earlier races (mechanical "
                         "retirements ignored); 1500 = average newcomer."),
    "team_elo": dict(group="ratings", label="Team Elo rating", kind="float", step=1, unit="points (start 1500)",
                     help="Rating of the team's best car from all earlier races; 1500 = average newcomer."),
    # ---------------------------------------------------------------- race context
    "drv_form_podium_rank": dict(group="race_context", label="Rank of the driver's podium form in this field",
                                 kind="float", step=0.5, unit="rank (1 = best)", no_history="debut (no earlier race)",
                                 help="Rank of 'recent podium rate' among today's starters (ties share a rank)."),
    "drv_form_finish_rank": dict(group="race_context", label="Rank of the driver's average finish in this field",
                                 kind="float", step=0.5, unit="rank (1 = best)", no_history="debut (no earlier race)",
                                 help="Rank of 'recent average finish' among today's starters."),
    "con_form_podium_rank": dict(group="race_context", label="Rank of the team's podium form in this field",
                                 kind="float", step=0.5, unit="rank (1 = best)", no_history="team's first race",
                                 help="Rank of the team's recent podium rate among today's starters."),
    "drv_elo_rank": dict(group="race_context", label="Rank of the driver's Elo in this field", kind="float",
                         step=0.5, unit="rank (1 = best)", help="Rank of the driver Elo among today's starters."),
    "team_elo_rank": dict(group="race_context", label="Rank of the team's Elo in this field", kind="float",
                          step=0.5, unit="rank (1 = best)", help="Rank of the team Elo among today's starters."),
    "strong_cars_ahead": dict(group="race_context", label="Top-3-rated drivers starting ahead", kind="int",
                              unit="drivers (0-3)",
                              help="How many of the three best-rated drivers (Elo) in the field start in front."),
    "circuit_grid_prior": dict(group="race_context", label="Past podium rate from this grid slot at this circuit",
                               kind="float", step=0.01, unit="0-1", no_history="no earlier race from this slot",
                               help="Earlier podium rate of cars starting from this slot here, shrunk towards "
                                    "the all-circuit rate for that slot."),
    "circuit_overtaking": dict(group="race_context", label="Typical places changed at this circuit", kind="float",
                               step=0.1, unit="places", no_history="first race at this circuit",
                               help="Average |grid - finish| of classified finishers in earlier races here."),
    # ---------------------------------------------------------------- era
    "field_size": dict(group="era", label="Number of starters", kind="int", unit="cars",
                       help="Cars that start the race (entries that did not qualify are not counted)."),
    "season": dict(group="era", label="Season", kind="int", unit="year", help="The championship year."),
    "years_since_reg_change": dict(group="era", label="Years since the last big rule change", kind="int",
                                   unit="years", derived="season - last era start",
                                   help="Season minus the start of its rules era (1950, 1958, 1966, 1977, 1989, "
                                        "1995, 2009, 2014, 2022)."),
}

GROUP_LABELS = {
    "grid": "Grid", "qualifying": "Qualifying", "standings": "Championship standings",
    "driver_form": "Driver form", "constructor_form": "Team form", "experience": "Experience",
    "circuit_history": "Circuit history", "ratings": "Ratings", "race_context": "Race context", "era": "Era",
}

# Milestone 1 global SHAP findings (notebook section 7.3, random forest, test seasons 2022-24):
# share of the total mean |SHAP| per feature group, and the strongest single features.
GLOBAL_SHAP_GROUP_SHARE = {
    "race context": 0.294, "standings": 0.188, "grid": 0.131, "driver form": 0.129, "qualifying": 0.124,
    "constructor form": 0.080, "ratings": 0.037, "experience": 0.007, "circuit history": 0.007, "era": 0.003,
}
GLOBAL_SHAP_NOTES = [
    "The past podium rate from the grid slot at the circuit (circuit_grid_prior) moves predictions most "
    "(up to about +0.13 probability points).",
    "Grid slot and qualifying position act like a step: P1 adds about +0.11, P2 +0.09, P3 +0.08, P4 +0.035, "
    "and P5 or lower subtracts 0.02-0.05.",
    "The team Elo rating only helps above about 1,600 (top teams).",
    "The average prediction (SHAP base value) is 0.141, close to the podium rate.",
]


def years_since_reg_change(season):
    return int(season) - max(y for y in REG_CHANGES if y <= int(season))


def apply_derived(record):
    """Fill the read-only fields from the fields they are computed from (Milestone 1 formulas)."""
    out = dict(record)
    if out.get("grid_f") is not None and out.get("quali_pos_d") is not None:
        out["grid_penalty_d"] = out["grid_f"] - out["quali_pos_d"]
    if out.get("season") is not None:
        out["years_since_reg_change"] = years_since_reg_change(out["season"])
    return out
