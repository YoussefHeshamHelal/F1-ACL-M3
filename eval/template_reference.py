"""Independent pandas versions of every Cypher template, computed from the CSV files.

They exist only to check the templates: eval/check_templates.py runs each template in Neo4j and the
matching function here on the same parameters, and compares the rows. The two are written separately
(Cypher on the graph, pandas on the raw CSVs), so a wrong join or filter in a template shows up as a
mismatch. The definitions are the Milestone 1 ones (retrieval/definitions.py).
"""

import os

import numpy as np
import pandas as pd

from retrieval.definitions import MECHANICAL_STATUSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def _csv(name):
    return pd.read_csv(os.path.join(DATA, name), na_values=["\\N"], keep_default_na=False)


class Reference:
    def __init__(self):
        races = _csv("races.csv")[["raceId", "year", "name", "date", "circuitId"]]
        drivers = _csv("drivers.csv")
        drivers["Driver"] = drivers["forename"] + " " + drivers["surname"]
        cons = _csv("constructors.csv").rename(columns={"name": "Constructor"})
        status = _csv("status.csv")
        circuits = _csv("circuits.csv")
        res = (_csv("results.csv")
               .merge(races, on="raceId")
               .merge(drivers[["driverId", "Driver"]], on="driverId")
               .merge(cons[["constructorId", "Constructor"]], on="constructorId")
               .merge(status, on="statusId"))
        st = res["status"]
        res["starter"] = ~(st.eq("Did not prequalify") | st.isin(["Did not qualify", "107% Rule"])
                           | (res["grid"].eq(0) & st.isin(["Withdrew", "Excluded"])))
        res["classified"] = st.eq("Finished") | st.str.startswith("+")
        res["mechanical"] = st.isin(MECHANICAL_STATUSES)
        self.res = res
        self.races = races
        self.drivers = drivers
        self.circuits = circuits
        q = _csv("qualifying.csv")
        self.quali = q
        pits = _csv("pit_stops.csv").merge(races, on="raceId").merge(drivers[["driverId", "Driver"]], on="driverId")
        team = res.sort_values("resultId").drop_duplicates(["raceId", "driverId"])[
            ["raceId", "driverId", "constructorId", "Constructor"]]
        self.pits = pits.merge(team, on=["raceId", "driverId"], how="left")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _season(df, p):
        m = pd.Series(True, index=df.index)
        if p.get("season_start") is not None:
            m &= df["year"] >= p["season_start"]
        if p.get("season_end") is not None:
            m &= df["year"] <= p["season_end"]
        if p.get("years") is not None:
            m &= df["year"].isin(p["years"])
        return df[m]

    @staticmethod
    def _out(df, cols):
        return [dict(zip(cols, row)) for row in df[cols].itertuples(index=False, name=None)]

    # ------------------------------------------------------------------ templates
    def driver_stats(self, p):
        d = self._season(self.res[self.res["driverId"].eq(p["driver"]) & self.res["starter"]], p)
        if p.get("circuit") is not None:
            d = d[d["circuitId"].eq(p["circuit"])]
        if p.get("circuit_ids") is not None:
            d = d[d["circuitId"].isin(p["circuit_ids"])]
        if p.get("race_names") is not None:
            d = d[d["name"].isin(p["race_names"])]
        if d.empty:
            return []
        return [{"Driver": d["Driver"].iat[0], "Races_Started": d["raceId"].nunique(), "Points": d["points"].sum(),
                 "Wins": int(d["positionOrder"].eq(1).sum()), "Podiums": int(d["positionOrder"].le(3).sum()),
                 "Poles": int(d["grid"].eq(1).sum()), "Not_Classified": int((~d["classified"]).sum()),
                 "Avg_Finish": d["positionOrder"].mean(), "Best_Finish": int(d["positionOrder"].min()),
                 "First_Season": int(d["year"].min()), "Last_Season": int(d["year"].max())}]

    def driver_race(self, p):
        d = self.res[self.res["driverId"].eq(p["driver"]) & self.res["raceId"].eq(p["race"])]
        d = d.merge(self.quali[["raceId", "driverId", "position"]].rename(columns={"position": "Qualifying_Position"}),
                    on=["raceId", "driverId"], how="left")
        d = d.assign(Grid=d["grid"], Finish=d["positionText"], Finish_Order=d["positionOrder"], Points=d["points"],
                     Status=d["status"], Laps=d["laps"]).sort_values("Finish_Order").head(3)
        return self._out(d, ["Driver", "Constructor", "Grid", "Qualifying_Position", "Finish", "Finish_Order",
                             "Points", "Status", "Laps"])

    def _team_races(self, p):
        d = self._season(self.res[self.res["starter"]], p)
        if p.get("constructor") is not None:
            d = d[d["constructorId"].eq(p["constructor"])]
        rows = []
        for (cid, name), g in d.groupby(["constructorId", "Constructor"]):
            per_race = g.groupby("raceId")["positionOrder"].agg(list)
            rows.append({"Constructor": name, "Races": len(per_race), "Points": g["points"].sum(),
                         "Wins": int(g["positionOrder"].eq(1).sum()), "Podiums": int(g["positionOrder"].le(3).sum()),
                         "One_Two_Finishes": int(sum(1 in x and 2 in x for x in per_race)),
                         "Best_Finish": int(g["positionOrder"].min()),
                         "First_Season": int(g["year"].min()), "Last_Season": int(g["year"].max())})
        return pd.DataFrame(rows)

    def constructor_stats(self, p):
        t = self._team_races(p)
        return [] if t.empty else t.to_dict("records")[:1]

    def constructor_ranking(self, p):
        t = self._team_races(p)
        if t.empty:
            return []
        t = t.sort_values(["Points", "Wins", "Constructor"], ascending=[False, False, True]).head(p["top_n"])
        return t.to_dict("records")

    def _reliability(self, p):
        d = self._season(self.res[self.res["starter"]], p)
        if p.get("constructor") is not None:
            d = d[d["constructorId"].eq(p["constructor"])]
        g = d.groupby(["constructorId", "Constructor"]).agg(
            Starts=("resultId", "size"), Classified=("classified", "sum"), Mechanical_Failures=("mechanical", "sum"),
            First_Season=("year", "min"), Last_Season=("year", "max")).reset_index()
        g = g[g["Starts"] >= p["min_starts"]]
        g["Not_Classified"] = g["Starts"] - g["Classified"]
        g["Classified_Rate"] = g["Classified"] / g["Starts"]
        g["Mechanical_Failure_Rate"] = g["Mechanical_Failures"] / g["Starts"]
        return g.sort_values(["Classified_Rate", "Constructor"], ascending=[False, True])

    def reliability_team(self, p):
        return self._reliability(p).drop(columns="constructorId").to_dict("records")[:1]

    def reliability_ranking(self, p):
        return self._reliability(p).drop(columns="constructorId").head(25).to_dict("records")

    def head_to_head(self, p):
        base = self._season(self.res[self.res["starter"]], p)
        a = base[base["driverId"].eq(p["driver"])]
        b = base[base["driverId"].eq(p["driver2"])]
        m = a.merge(b, on="raceId", suffixes=("_a", "_b"))
        if p.get("constructor") is not None:
            m = m[m["constructorId_a"].eq(p["constructor"]) & m["constructorId_b"].eq(p["constructor"])]
        if m.empty:
            return []
        m["Teams"] = np.where(m["constructorId_a"].eq(m["constructorId_b"]), m["Constructor_a"], "Different teams")
        rows = []
        for teams, g in m.groupby("Teams"):
            rows.append({"Driver_A": g["Driver_a"].iat[0], "Driver_B": g["Driver_b"].iat[0], "Teams": teams,
                         "Shared_Races": g["raceId"].nunique(),
                         "Driver_A_Ahead": int((g["positionOrder_a"] < g["positionOrder_b"]).sum()),
                         "Driver_B_Ahead": int((g["positionOrder_b"] < g["positionOrder_a"]).sum()),
                         "Driver_A_Points": g["points_a"].sum(), "Driver_B_Points": g["points_b"].sum(),
                         "Driver_A_Podiums": int(g["positionOrder_a"].le(3).sum()),
                         "Driver_B_Podiums": int(g["positionOrder_b"].le(3).sum()),
                         "First_Season": int(g["year_a"].min()), "Last_Season": int(g["year_a"].max())})
        out = pd.DataFrame(rows)
        out["_diff"] = out["Teams"].eq("Different teams")
        return out.sort_values(["_diff", "Shared_Races"], ascending=[True, False]).drop(columns="_diff").head(10).to_dict("records")

    def race_classification(self, p):
        d = self.res[self.res["raceId"].eq(p["race"])].sort_values("positionOrder").head(p["top_n"])
        d = d.assign(Finish_Order=d["positionOrder"], Finish=d["positionText"], Grid=d["grid"], Points=d["points"],
                     Status=d["status"], Fastest_Lap=np.where(d["rank"].eq(1), d["fastestLapTime"], None))
        return self._out(d, ["Finish_Order", "Finish", "Driver", "Constructor", "Grid", "Points", "Status", "Fastest_Lap"])

    def circuit_info(self, p):
        r = self._season(self.races[self.races["circuitId"].eq(p["circuit"])], p)
        if r.empty:
            return []
        c = self.circuits[self.circuits["circuitId"].eq(p["circuit"])].iloc[0]
        return [{"Circuit": c["name"], "Location": c["location"], "Country": c["country"], "Races_Held": len(r),
                 "First_Year": int(r["year"].min()), "Last_Year": int(r["year"].max()),
                 "Race_Names": sorted(r["name"].unique())}]

    def circuit_winners(self, p):
        d = self._season(self.res[self.res["circuitId"].eq(p["circuit"]) & self.res["positionOrder"].eq(1)], p)
        if d.empty:
            return []
        g = d.groupby("Driver")["raceId"].nunique().rename("Wins").reset_index()
        g = g.sort_values(["Wins", "Driver"], ascending=[False, True]).head(p["top_n"])
        return g.to_dict("records")

    def circuits_in_country(self, p):
        r = self._season(self.races[self.races["circuitId"].isin(p["circuit_ids"])], p)
        if r.empty:
            return []
        g = r.groupby("circuitId").agg(Races_Held=("raceId", "size"), First_Year=("year", "min"),
                                       Last_Year=("year", "max")).reset_index()
        g = g.merge(self.circuits.rename(columns={"name": "Circuit", "location": "Location", "country": "Country"}),
                    on="circuitId")
        g = g.sort_values(["Races_Held", "Circuit"], ascending=[False, True]).head(25)
        return self._out(g, ["Circuit", "Location", "Country", "Races_Held", "First_Year", "Last_Year"])

    def race_grid(self, p):
        d = self.res[self.res["raceId"].eq(p["race"]) & self.res["starter"]]
        if p.get("driver") is not None:
            d = d[d["driverId"].eq(p["driver"])]
        if p.get("grid_position") is not None:
            d = d[d["grid"].eq(p["grid_position"])]
        d = d.merge(self.quali[["raceId", "driverId", "position", "q3"]].rename(columns={"position": "qpos"}),
                    on=["raceId", "driverId"], how="left")
        has_q = d["qpos"].notna()
        d = d.assign(Grid=np.where(d["grid"].eq(0), "pit lane", d["grid"].astype(str)),
                     Qualifying_Position=d["qpos"],
                     Reached_Q3=[None if (not hq or y < 2006) else bool(pd.notna(q3) and str(q3).strip() != "")
                                 for hq, y, q3 in zip(has_q, d["year"], d["q3"])],
                     Finish=d["positionText"],
                     Places_Gained=np.where(d["grid"].gt(0) & d["classified"], d["grid"] - d["positionOrder"], np.nan),
                     Status=d["status"], _o=np.where(d["grid"].eq(0), 999, d["grid"]))
        d = d.sort_values(["_o", "Driver"]).head(30)
        return self._out(d, ["Driver", "Constructor", "Grid", "Qualifying_Position", "Reached_Q3", "Finish",
                             "Places_Gained", "Status"])

    def driver_qualifying(self, p):
        d = self._season(self.res[self.res["driverId"].eq(p["driver"]) & self.res["starter"]], p)
        if p.get("circuit") is not None:
            d = d[d["circuitId"].eq(p["circuit"])]
        if d.empty:
            return []
        d = d.merge(self.quali[["raceId", "driverId", "position", "q3"]].rename(columns={"position": "qpos"}),
                    on=["raceId", "driverId"], how="left")
        since = d["year"] >= 2006
        q3 = d["q3"].notna() & d["q3"].astype(str).str.strip().ne("")
        g = d[d["grid"] > 0]
        gain = d[(d["grid"] > 0) & d["classified"]]
        return [{"Driver": d["Driver"].iat[0], "Races_Started": d["raceId"].nunique(),
                 "Poles": int(d["grid"].eq(1).sum()), "Front_Row_Starts": int(d["grid"].isin([1, 2]).sum()),
                 "Avg_Grid": g["grid"].mean() if len(g) else None, "Best_Grid": int(g["grid"].min()) if len(g) else None,
                 "Qualified_First": int(d["qpos"].eq(1).sum()), "Q3_Appearances": int((since & q3).sum()),
                 "Qualifying_Sessions_Since_2006": int((since & d["qpos"].notna()).sum()),
                 "Avg_Places_Gained": (gain["grid"] - gain["positionOrder"]).mean() if len(gain) else None,
                 "First_Season": int(d["year"].min()), "Last_Season": int(d["year"].max())}]

    def pole_ranking(self, p):
        d = self._season(self.res[self.res["grid"].isin([1, 2])], p)
        if p.get("constructor") is not None:
            d = d[d["constructorId"].eq(p["constructor"])]
        g = d.groupby(["driverId", "Driver"]).agg(Poles=("grid", lambda s: int(s.eq(1).sum())),
                                                  Front_Row_Starts=("grid", "size")).reset_index()
        g = g[g["Poles"] > 0].sort_values(["Poles", "Front_Row_Starts", "Driver"], ascending=[False, False, True])
        return self._out(g.head(p["top_n"]), ["Driver", "Poles", "Front_Row_Starts"])

    def _pits(self, p, race=False):
        d = self.pits[self.pits["raceId"].eq(p["race"])] if race else self._season(self.pits, p)
        if p.get("driver") is not None:
            d = d[d["driverId"].eq(p["driver"])]
        if p.get("constructor") is not None:
            d = d[d["constructorId"].eq(p["constructor"])]
        return d

    def pit_race_summary(self, p):
        d = self.pits[self.pits["raceId"].eq(p["race"])]
        if d.empty:
            return []
        per = d.groupby("driverId")["stop"].size()
        return [{"Total_Stops": int(per.sum()), "Drivers_Who_Stopped": len(per), "Avg_Stops_Per_Driver": per.mean(),
                 "Most_Stops_By_One_Driver": int(per.max()), "Fastest_Stop_s": d["milliseconds"].min() / 1000}]

    def pit_race_stops(self, p):
        d = self._pits(p, race=True).sort_values(["milliseconds", "Driver", "lap"]).head(p["top_n"])
        d = d.assign(Stop=d["stop"], Lap=d["lap"], Duration_s=d["milliseconds"] / 1000)
        return self._out(d, ["Driver", "Constructor", "Stop", "Lap", "Duration_s"])

    def pit_season_drivers(self, p):
        d = self._pits(p)
        if d.empty:
            return []
        per = d.groupby(["driverId", "Driver", "raceId"]).agg(stops=("stop", "size"), best=("milliseconds", "min")).reset_index()
        g = per.groupby(["driverId", "Driver"]).agg(Races_With_Stops=("raceId", "size"), Total_Stops=("stops", "sum"),
                                                    Avg_Stops_Per_Race=("stops", "mean"), best=("best", "min")).reset_index()
        g["Fastest_Stop_s"] = g["best"] / 1000
        g = g.sort_values(["Total_Stops", "Driver"], ascending=[False, True]).head(25)
        return self._out(g, ["Driver", "Races_With_Stops", "Total_Stops", "Avg_Stops_Per_Race", "Fastest_Stop_s"])

    def pit_season_overview(self, p):
        d = self._season(self.pits, p)
        if d.empty:
            return []
        per = d.groupby(["raceId", "driverId"]).size()
        return [{"Races": d["raceId"].nunique(), "Drivers": d["driverId"].nunique(), "Total_Stops": len(d),
                 "Avg_Stops_Per_Driver_Per_Race": per.mean(), "First_Season": int(d["year"].min()),
                 "Last_Season": int(d["year"].max())}]

    def pit_season_fastest(self, p):
        d = self._pits(p).sort_values(["milliseconds", "Driver", "lap"]).head(p["top_n"])
        d = d.assign(Race=d["year"].astype(str) + " " + d["name"], Lap=d["lap"], Duration_s=d["milliseconds"] / 1000)
        return self._out(d, ["Driver", "Constructor", "Race", "Lap", "Duration_s"])

    def season_overview(self, p):
        d = self._season(self.res[self.res["starter"]], p)
        if d.empty:
            return []
        g = d.groupby("year").agg(Races=("raceId", "nunique"), Drivers=("driverId", "nunique"),
                                  Constructors=("constructorId", "nunique"), First_Race_Date=("date", "min"),
                                  Last_Race_Date=("date", "max")).reset_index().rename(columns={"year": "Season"})
        return g.sort_values("Season").head(80).to_dict("records")

    def season_standings(self, p):
        d = self._season(self.res, p)
        g = d.groupby(["driverId", "Driver"]).agg(Points=("points", "sum"),
                                                  Wins=("positionOrder", lambda s: int(s.eq(1).sum())),
                                                  Podiums=("positionOrder", lambda s: int(s.le(3).sum()))).reset_index()
        g = g[(g["Points"] > 0) | (g["Wins"] > 0)]
        g = g.sort_values(["Points", "Wins", "Driver"], ascending=[False, False, True]).head(p["top_n"])
        return self._out(g, ["Driver", "Points", "Wins", "Podiums"])

    def team_changes(self, p):
        a, b = p["season_a"], p["season_b"]
        d = self.res[self.res["year"].isin([a, b])]
        e = d.groupby(["driverId", "Driver", "year", "constructorId", "Constructor"]).size().rename("n").reset_index()
        e = e.sort_values(["n", "constructorId"], ascending=[False, True]).drop_duplicates(["driverId", "year"])
        w = e.pivot_table(index=["driverId", "Driver"], columns="year", values=["constructorId"], aggfunc="first")
        names = e.set_index(["driverId", "year"])["Constructor"]
        lin_a, lin_b = dict(map(tuple, p["lineage_a"])), dict(map(tuple, p["lineage_b"]))
        rows = []
        for (did, drv), r in w.iterrows():
            ca, cb = r.get(("constructorId", a)), r.get(("constructorId", b))
            if pd.isna(ca) or pd.isna(cb) or ca == cb:
                continue
            la, lb = lin_a.get(int(ca), f"id{int(ca)}"), lin_b.get(int(cb), f"id{int(cb)}")
            if la == lb:
                continue
            rows.append(f"{drv}: {names[(did, a)]} -> {names[(did, b)]}")
        if not (self.races["year"].eq(a).any() and self.races["year"].eq(b).any()):
            return []
        return [{"First_Season": a, "Second_Season": b, "Drivers_Changed": len(rows), "Changes": sorted(rows)}]

    # ------------------------------------------------------------------ pre-race facts (section 4.c)
    def _before(self, p):
        return self.res[self.res["starter"] & (pd.to_datetime(self.res["date"]) < pd.Timestamp(p["before_date"]))]

    def pre_driver_circuit(self, p):
        d = self._before(p)
        d = d[d["driverId"].eq(p["driver"]) & d["circuitId"].eq(p["circuit"])]
        if d.empty:
            return []
        return [{"Driver": d["Driver"].iat[0], "Earlier_Starts_Here": d["raceId"].nunique(),
                 "Wins_Here": int(d["positionOrder"].eq(1).sum()), "Podiums_Here": int(d["positionOrder"].le(3).sum()),
                 "Best_Finish_Here": int(d["positionOrder"].min()), "Avg_Finish_Here": d["positionOrder"].mean(),
                 "Last_Season_Here": int(d["year"].max())}]

    def pre_driver_season(self, p):
        d = self._before(p)
        d = d[d["driverId"].eq(p["driver"]) & d["year"].eq(p["season"])]
        if d.empty:
            return []
        return [{"Driver": d["Driver"].iat[0], "Season": p["season"], "Earlier_Races_This_Season": d["raceId"].nunique(),
                 "Points_So_Far": d["points"].sum(), "Wins_So_Far": int(d["positionOrder"].eq(1).sum()),
                 "Podiums_So_Far": int(d["positionOrder"].le(3).sum()), "Avg_Finish_So_Far": d["positionOrder"].mean()}]

    def pre_team_season(self, p):
        d = self._before(p)
        d = d[d["constructorId"].eq(p["constructor"]) & d["year"].eq(p["season"])]
        if d.empty:
            return []
        return [{"Constructor": d["Constructor"].iat[0], "Season": p["season"],
                 "Earlier_Races_This_Season": d["raceId"].nunique(), "Car_Starts": len(d),
                 "Classified": int(d["classified"].sum()), "Mechanical_Failures": int(d["mechanical"].sum()),
                 "Classified_Rate": d["classified"].mean(), "Team_Podiums_So_Far": int(d["positionOrder"].le(3).sum())}]
