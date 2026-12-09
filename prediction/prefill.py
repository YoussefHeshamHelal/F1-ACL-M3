"""Pre-fill the prediction form from a chat message (brief section 4.a, input mode 1).

The chat gives a driver and usually a race (and sometimes a grid slot or a qualifying position).
* Values the user wrote in the message (grid slot, qualifying position, season) are filled in as the
  user's own values (shown in normal colour).
* Every other feature gets a default, shown in gray:
    - if the driver took part in that race in the data (1950-2024), the default is the real pre-race
      value computed by the Milestone 1 pipeline (leakage-safe: only earlier races are used);
    - otherwise (a race after 2024, or a race the driver did not start) the default is the training
      median of the feature.
The user can change any field before pressing Predict.
"""

import os
from dataclasses import dataclass, field

import pandas as pd

from prediction.feature_info import FEATURES as INFO, apply_derived

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


@dataclass
class RaceContext:
    race_id: int = None
    race_label: str = None
    date: str = None
    year: int = None
    circuit_id: int = None
    circuit: str = None
    driver_id: int = None
    driver: str = None
    constructor_id: int = None
    constructor: str = None
    actual_finish: str = None          # e.g. "P1" or "Retired (Engine), ranked P17"; None if no result
    actual_podium: bool = None


@dataclass
class Prefill:
    record: dict
    source: dict                       # feature -> "message" | "data" | "default"
    no_history: set = field(default_factory=set)
    context: RaceContext = None
    note: str = ""


# Milestone 1 (section 1.4): a driver is classified when positionText is a number; a letter means not classified.
NOT_CLASSIFIED = {"R": "Retired", "D": "Disqualified", "E": "Excluded", "W": "Withdrawn", "F": "Did not qualify",
                  "N": "Not classified"}
SAME_AS_LABEL = {"Retired", "Disqualified", "Excluded", "Withdrew", "Did not qualify", "Not classified"}


def finish_text(position_text, status, position_order):
    """"P3" for a classified driver; otherwise the official outcome, its reason and the order used by the podium
    target, e.g. "Retired (Engine), ranked P17". positionOrder is the Milestone 1 target column."""
    if position_text.isdigit():
        return f"P{position_order}"
    label = NOT_CLASSIFIED.get(position_text, "Not classified")
    reason = "" if not status or status in SAME_AS_LABEL else f" ({status})"
    return f"{label}{reason}, ranked P{position_order}"


class RaceInfo:
    """Race, result and status lookups from the CSV files (for the form header and the actual result)."""

    def __init__(self):
        na = ["\\N"]
        self.races = pd.read_csv(os.path.join(DATA, "races.csv"), na_values=na, keep_default_na=False)
        self.results = pd.read_csv(os.path.join(DATA, "results.csv"), na_values=na, keep_default_na=False)
        self.status = pd.read_csv(os.path.join(DATA, "status.csv")).set_index("statusId")["status"]
        self.circuits = pd.read_csv(os.path.join(DATA, "circuits.csv")).set_index("circuitId")["name"]
        d = pd.read_csv(os.path.join(DATA, "drivers.csv"), na_values=na, keep_default_na=False)
        self.drivers = (d["forename"] + " " + d["surname"]).set_axis(d["driverId"])
        self.constructors = pd.read_csv(os.path.join(DATA, "constructors.csv")).set_index("constructorId")["name"]

    def context(self, race_id, driver_id):
        ctx = RaceContext(driver_id=driver_id, driver=self.drivers.get(driver_id))
        if race_id is None:
            return ctx
        race = self.races[self.races["raceId"] == race_id].iloc[0]
        ctx.race_id, ctx.year, ctx.date = int(race_id), int(race["year"]), str(race["date"])
        ctx.race_label = f"{int(race['year'])} {race['name']}"
        ctx.circuit_id = int(race["circuitId"])
        ctx.circuit = self.circuits.get(ctx.circuit_id)
        res = self.results[(self.results["raceId"] == race_id) & (self.results["driverId"] == driver_id)]
        if len(res):
            r = res.sort_values("positionOrder").iloc[0]
            ctx.constructor_id = int(r["constructorId"])
            ctx.constructor = self.constructors.get(ctx.constructor_id)
            ctx.actual_finish = finish_text(str(r["positionText"]), self.status.get(int(r["statusId"]), ""),
                                            int(r["positionOrder"]))
            ctx.actual_podium = int(r["positionOrder"]) <= 3
        return ctx


def prefill(model, info, driver_id, race_id=None, grid_position=None, quali_position=None, season=None):
    ctx = info.context(race_id, driver_id)
    row = model.row_for(race_id, driver_id) if race_id is not None else None
    if row is not None:
        record = dict(row)
        source = {f: "data" for f in model.features}
        note = (f"Gray values are {ctx.driver}'s real pre-race values for the {ctx.race_label}, computed by the "
                "Milestone 1 pipeline from earlier races only.")
    else:
        record = model.defaults()
        source = {f: "default" for f in model.features}
        if race_id is None:
            note = "No race was named: gray values are typical values (training medians)."
        else:
            note = (f"{ctx.driver} has no start in the {ctx.race_label} in the data, so gray values are typical "
                    "values (training medians).")
    no_history = {f for f, v in record.items() if v is None}
    for f in no_history:
        record[f] = None

    if grid_position is not None:
        record["grid_f"], source["grid_f"] = float(grid_position), "message"
        record["pit_lane_start"], source["pit_lane_start"] = 0.0, "message"
    if quali_position is not None:
        record["quali_pos_d"], source["quali_pos_d"] = float(quali_position), "message"
        record["quali_source"], source["quali_source"] = 0.0, "message"
    year = season or ctx.year
    if year is not None and source.get("season") != "data":
        record["season"], source["season"] = float(year), "message"
    record = apply_derived(record)
    if grid_position is not None and row is not None:
        for f in sync_grid_features(model, race_id, driver_id, record):
            source[f] = "derived"
    for f, info_f in INFO.items():
        if info_f.get("derived"):
            source[f] = "derived"
    return Prefill(record=record, source=source, no_history=no_history, context=ctx, note=note)


def sync_grid_features(model, race_id, driver_id, record):
    """Keep the grid-dependent race-context features consistent after the grid slot is changed.

    Milestone 1 computed two features from the grid slot: circuit_grid_prior (the earlier podium rate from
    that slot at that circuit, slots 21+ pooled) and strong_cars_ahead (how many of the three best-rated
    drivers in the field start in front). For a race in the data both can be read off the same race's
    other rows, so changing the slot gives exactly the Milestone 1 values. Returns the features changed.
    """
    rows = model.table[model.table["raceId"] == race_id]
    if rows.empty or record.get("grid_f") is None:
        return []
    slot = min(record["grid_f"], 21)
    changed = []
    same = rows[rows["grid_f"].clip(upper=21) == slot]
    if len(same) and not same["circuit_grid_prior"].isna().all():
        record["circuit_grid_prior"] = float(same["circuit_grid_prior"].dropna().iloc[0])
        changed.append("circuit_grid_prior")
    strong = rows[(rows["drv_elo_rank"] <= 3) & (rows["driverId"] != driver_id)]
    record["strong_cars_ahead"] = float((strong["grid_f"] < record["grid_f"]).sum())
    changed.append("strong_cars_ahead")
    return changed
