"""The library of parameterised Cypher templates (brief section 2.b).

Rules every template follows:
* Only $parameters carry values from the user; user text is never put into the Cypher string.
* The Milestone 2 schema and relationship directions are used unchanged:
    (Race)-[:AT_CIRCUIT]->(Circuit), (Race)-[:IN_SEASON]->(Season),
    (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race), (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver),
    (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor), (Result)-[:HAS_STATUS]->(Status)
* Columns are named, and every template ends with an aggregation or a LIMIT.
* An aggregation always keeps a grouping key, so "nothing matched" returns no rows (and the app then
  says the knowledge graph has no data) instead of a row of zeros.

A "graphical" template returns individual graph records (one Result or PitStop per row). For those the
app also runs the template's `subgraph` query, which returns the matching nodes and relationships so
the interface can draw them. Aggregates (counts, averages, rankings) are shown as values only.
"""

from dataclasses import dataclass, field
from typing import Optional

from retrieval.definitions import classified, name, season_filter, starter

SEASON = season_filter("s")
STARTER = starter("r", "st")
CLASSIFIED = classified("st")


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    answers: str                      # the family of questions this template answers
    cypher: str
    params: tuple                     # every $parameter the Cypher uses (missing ones are sent as null)
    scope: tuple = ()                 # keys of definitions.SCOPE
    hops: str = ""                    # the longest path the template walks, for the report
    graphical: bool = False
    subgraph: Optional[str] = None    # returns `nodes` and `rels` lists for drawing


SEASON_PARAMS = ("season_start", "season_end", "years")

T = {}


def add(t):
    assert t.name not in T, t.name
    T[t.name] = t


# ==================================================================================================
# 1. Driver performance
# ==================================================================================================
add(Template(
    name="driver_stats",
    intent="driver_performance",
    answers="A driver's points, wins, podiums, poles, starts, DNFs, average and best finish - in a "
            "season, a range of seasons, a career, at one circuit, in one country or at one Grand Prix.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON}
  AND ($circuit IS NULL OR ci.circuitId = $circuit)
  AND ($circuit_ids IS NULL OR ci.circuitId IN $circuit_ids)
  AND ($race_names IS NULL OR ra.name IN $race_names)
  AND {STARTER}
RETURN {name('d')} AS Driver,
       count(DISTINCT ra) AS Races_Started,
       sum(r.points) AS Points,
       count(CASE WHEN r.positionOrder = 1 THEN 1 END) AS Wins,
       count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Podiums,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS Poles,
       count(CASE WHEN NOT {CLASSIFIED} THEN 1 END) AS Not_Classified,
       round(avg(toFloat(r.positionOrder)), 2) AS Avg_Finish,
       min(r.positionOrder) AS Best_Finish,
       min(s.year) AS First_Season,
       max(s.year) AS Last_Season""",
    params=("driver", "circuit", "circuit_ids", "race_names") + SEASON_PARAMS,
    scope=("results", "points", "starts"),
    hops="Result-Race-Season and Result-Race-Circuit (2 hops)",
))

add(Template(
    name="driver_race",
    intent="race_result",
    answers="One driver's result in one race: team, grid slot, qualifying position, finish, points, status.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {{raceId: $race}})
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(ra), (q)-[:BY_DRIVER]->(d)
RETURN {name('d')} AS Driver,
       toString(ra.year) + ' ' + ra.name AS Race,
       c.constructor_name AS Constructor,
       r.grid AS Grid,
       q.position AS Qualifying_Position,
       r.positionText AS Finish,
       r.positionOrder AS Finish_Order,
       r.points AS Points,
       st.status AS Status,
       r.laps AS Laps
ORDER BY Finish_Order
LIMIT 3""",
    params=("driver", "race"),
    scope=("results", "points"),
    hops="Result-Race, Result-Constructor, Result-Status",
    graphical=True,
    subgraph="""
MATCH (d:Driver {driverId: $driver})<-[b:BY_DRIVER]-(r:Result)-[f:FOR_RACE]->(ra:Race {raceId: $race})
MATCH (r)-[fc:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[hs:HAS_STATUS]->(st:Status)
MATCH (ra)-[ac:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[i:IN_SEASON]->(s:Season)
WITH r, d, ra, c, st, ci, s, [b, f, fc, hs, ac, i] AS rels
LIMIT 3
RETURN [r, d, ra, c, st, ci, s] AS nodes, rels""",
))

# ==================================================================================================
# 2. Constructor performance: season results and reliability
# ==================================================================================================
_TEAM_PER_RACE = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ($constructor IS NULL OR c.constructorId = $constructor)
  AND {SEASON}
  AND {STARTER}
WITH c, ra, s, collect(r.positionOrder) AS pos, sum(r.points) AS race_points
WITH c,
     count(ra) AS Races,
     sum(race_points) AS Points,
     sum(size([p IN pos WHERE p = 1])) AS Wins,
     sum(size([p IN pos WHERE p <= 3])) AS Podiums,
     count(CASE WHEN 1 IN pos AND 2 IN pos THEN 1 END) AS One_Two_Finishes,
     min(reduce(m = 999, p IN pos | CASE WHEN p < m THEN p ELSE m END)) AS Best_Finish,
     min(s.year) AS First_Season,
     max(s.year) AS Last_Season
RETURN c.constructor_name AS Constructor, Races, Points, Wins, Podiums, One_Two_Finishes, Best_Finish,
       First_Season, Last_Season"""

add(Template(
    name="constructor_stats",
    intent="constructor_season_stats",
    answers="One team's races, points, wins, podiums, one-two finishes and best finish over a season, a "
            "range of seasons or its whole history.",
    cypher=_TEAM_PER_RACE + "\nLIMIT 1",
    params=("constructor",) + SEASON_PARAMS,
    scope=("results", "team_points", "starts"),
    hops="Result-Race-Season (2 hops)",
))

add(Template(
    name="constructor_ranking",
    intent="constructor_season_stats",
    answers="Teams ranked by Grand Prix points (with wins, podiums, one-twos) in a season or range.",
    cypher=_TEAM_PER_RACE + "\nORDER BY Points DESC, Wins DESC, Constructor ASC\nLIMIT $top_n",
    params=("constructor", "top_n") + SEASON_PARAMS,
    scope=("results", "team_points", "starts"),
    hops="Result-Race-Season (2 hops)",
))

_RELIABILITY = f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ($constructor IS NULL OR c.constructorId = $constructor)
  AND {SEASON}
  AND {STARTER}
WITH c,
     count(r) AS Starts,
     count(CASE WHEN {CLASSIFIED} THEN 1 END) AS Classified,
     count(CASE WHEN st.status IN $mechanical THEN 1 END) AS Mechanical_Failures,
     min(s.year) AS First_Season,
     max(s.year) AS Last_Season
WHERE Starts >= $min_starts
RETURN c.constructor_name AS Constructor, Starts, Classified, Starts - Classified AS Not_Classified,
       Mechanical_Failures,
       round(toFloat(Classified) / Starts, 3) AS Classified_Rate,
       round(toFloat(Mechanical_Failures) / Starts, 3) AS Mechanical_Failure_Rate,
       First_Season, Last_Season"""

add(Template(
    name="reliability_team",
    intent="constructor_reliability",
    answers="How reliable one team was over a period: car starts, classified finishes, retirements, "
            "mechanical failures and their rates.",
    cypher=_RELIABILITY + "\nLIMIT 1",
    params=("constructor", "mechanical", "min_starts") + SEASON_PARAMS,
    scope=("results", "starts", "reliability"),
    hops="Result-Race-Season (2 hops), Result-Status",
))

add(Template(
    name="reliability_ranking",
    intent="constructor_reliability",
    answers="Teams ranked by classified-finish rate (with mechanical-failure rate) over a period.",
    cypher=_RELIABILITY + "\nORDER BY toFloat(Classified) / Starts DESC, Constructor ASC\nLIMIT 25",
    params=("constructor", "mechanical", "min_starts") + SEASON_PARAMS,
    scope=("results", "starts", "reliability"),
    hops="Result-Race-Season (2 hops), Result-Status",
))

# ==================================================================================================
# 3. Head-to-head
# ==================================================================================================
add(Template(
    name="head_to_head",
    intent="head_to_head",
    answers="Two drivers in the races they both started: who finished ahead more often, points, wins and "
            "podiums - as team-mates (per team) and when in different teams.",
    cypher=f"""
MATCH (a:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(b:Driver {{driverId: $driver2}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:FOR_CONSTRUCTOR]->(ca:Constructor)
MATCH (r2)-[:FOR_CONSTRUCTOR]->(cb:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
MATCH (r2)-[:HAS_STATUS]->(st2:Status)
WHERE {SEASON}
  AND {STARTER} AND {starter('r2', 'st2')}
  AND ($constructor IS NULL OR (ca.constructorId = $constructor AND cb.constructorId = $constructor))
WITH a, b, ra, s, r, r2,
     CASE WHEN ca = cb THEN ca.constructor_name ELSE 'Different teams' END AS Teams
WITH a, b, Teams,
     count(DISTINCT ra) AS Shared_Races,
     count(CASE WHEN r.positionOrder < r2.positionOrder THEN 1 END) AS Driver_A_Ahead,
     count(CASE WHEN r2.positionOrder < r.positionOrder THEN 1 END) AS Driver_B_Ahead,
     sum(r.points) AS Driver_A_Points,
     sum(r2.points) AS Driver_B_Points,
     count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Driver_A_Podiums,
     count(CASE WHEN r2.positionOrder <= 3 THEN 1 END) AS Driver_B_Podiums,
     min(s.year) AS First_Season,
     max(s.year) AS Last_Season
RETURN {name('a')} AS Driver_A, {name('b')} AS Driver_B, Teams, Shared_Races,
       Driver_A_Ahead, Driver_B_Ahead, Driver_A_Points, Driver_B_Points, Driver_A_Podiums, Driver_B_Podiums,
       First_Season, Last_Season
ORDER BY Teams = 'Different teams', Shared_Races DESC
LIMIT 10""",
    params=("driver", "driver2", "constructor") + SEASON_PARAMS,
    scope=("results", "points", "starts"),
    hops="Driver-Result-Race-Result-Driver (4 hops), Race-Season",
))

# ==================================================================================================
# 4. Race and circuit facts
# ==================================================================================================
add(Template(
    name="race_classification",
    intent="race_result",
    answers="The result of one race: winner, podium, top-N, every finisher with team, grid, points, status "
            "and the fastest lap.",
    cypher="""
MATCH (ra:Race {raceId: $race})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
RETURN r.positionOrder AS Finish_Order,
       r.positionText AS Finish,
       d.forename + ' ' + d.surname AS Driver,
       c.constructor_name AS Constructor,
       r.grid AS Grid,
       r.points AS Points,
       st.status AS Status,
       CASE WHEN r.rank = 1 THEN r.fastestLapTime END AS Fastest_Lap
ORDER BY Finish_Order
LIMIT $top_n""",
    params=("race", "top_n"),
    scope=("results", "points"),
    hops="Result-Race, Result-Driver, Result-Constructor",
    graphical=True,
    subgraph="""
MATCH (ra:Race {raceId: $race})<-[f:FOR_RACE]-(r:Result)-[b:BY_DRIVER]->(d:Driver)
MATCH (r)-[fc:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (ra)-[ac:AT_CIRCUIT]->(ci:Circuit)
WITH ra, r, d, c, ci, f, b, fc, ac
ORDER BY r.positionOrder
LIMIT 3
RETURN [ra, r, d, c, ci] AS nodes, [f, b, fc, ac] AS rels""",
))

add(Template(
    name="circuit_info",
    intent="circuit_facts",
    answers="Where a circuit is, how many Grands Prix it held, the first and last year, the race names.",
    cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuit}})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON}
WITH ci, ra, s
ORDER BY s.year
WITH ci, count(ra) AS Races_Held, min(s.year) AS First_Year, max(s.year) AS Last_Year,
     collect(DISTINCT ra.name) AS Race_Names
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       ci.lat AS Latitude, ci.lng AS Longitude, Races_Held, First_Year, Last_Year, Race_Names
LIMIT 1""",
    params=("circuit",) + SEASON_PARAMS,
    scope=("circuits",),
    hops="Circuit-Race-Season (2 hops)",
))

add(Template(
    name="circuit_winners",
    intent="circuit_facts",
    answers="Who has won most often at a circuit (optionally in a period).",
    cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuit}})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE {SEASON} AND r.positionOrder = 1
WITH ci, d, ra, s
ORDER BY s.year
WITH ci, d, count(DISTINCT ra) AS Wins, collect(s.year) AS years
RETURN ci.circuit_name AS Circuit, {name('d')} AS Driver, Wins,
       reduce(t = '', y IN years | t + CASE WHEN t = '' THEN '' ELSE ', ' END + toString(y)) AS Winning_Years
ORDER BY Wins DESC, Driver ASC
LIMIT $top_n""",
    params=("circuit", "top_n") + SEASON_PARAMS,
    scope=("circuits", "results"),
    hops="Driver-Result-Race-Circuit (3 hops), Race-Season",
))

add(Template(
    name="circuits_in_country",
    intent="circuit_facts",
    answers="The circuits of a country with the number of Grands Prix each held and when.",
    cypher=f"""
MATCH (ci:Circuit)<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE ci.circuitId IN $circuit_ids AND {SEASON}
WITH ci, count(ra) AS Races_Held, min(s.year) AS First_Year, max(s.year) AS Last_Year
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       Races_Held, First_Year, Last_Year
ORDER BY Races_Held DESC, Circuit ASC
LIMIT 25""",
    params=("circuit_ids",) + SEASON_PARAMS,
    scope=("circuits",),
    hops="Circuit-Race-Season (2 hops)",
))

# ==================================================================================================
# 5. Qualifying and grid
# ==================================================================================================
add(Template(
    name="race_grid",
    intent="qualifying_grid",
    answers="The starting grid of one race: grid slot, qualifying position, Q3, finish and places gained "
            "for every starter (or one driver, or one grid slot such as pole).",
    cypher=f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ($driver IS NULL OR d.driverId = $driver) AND ($grid_position IS NULL OR r.grid = $grid_position)
  AND {STARTER}
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(ra), (q)-[:BY_DRIVER]->(d)
RETURN {name('d')} AS Driver,
       c.constructor_name AS Constructor,
       CASE WHEN r.grid = 0 THEN 'pit lane' ELSE toString(r.grid) END AS Grid,
       q.position AS Qualifying_Position,
       CASE WHEN q IS NULL OR ra.year < 2006 THEN null ELSE q.q3 IS NOT NULL END AS Reached_Q3,
       r.positionText AS Finish,
       CASE WHEN r.grid > 0 AND {CLASSIFIED} THEN r.grid - r.positionOrder END AS Places_Gained,
       st.status AS Status
ORDER BY CASE WHEN r.grid = 0 THEN 999 ELSE r.grid END, Driver
LIMIT 30""",
    params=("race", "driver", "grid_position"),
    scope=("qualifying",),
    hops="Result-Race-Qualifying (Result and Qualifying share the Race and the Driver)",
    graphical=True,
    subgraph="""
MATCH (ra:Race {raceId: $race})<-[f:FOR_RACE]-(r:Result)-[b:BY_DRIVER]->(d:Driver)
WHERE ($driver IS NULL OR d.driverId = $driver) AND ($grid_position IS NULL OR r.grid = $grid_position)
  AND r.grid > 0
OPTIONAL MATCH (q:Qualifying)-[fq:FOR_RACE]->(ra), (q)-[bq:BY_DRIVER]->(d)
WITH ra, r, d, f, b, q, fq, bq
ORDER BY r.grid
LIMIT 3
RETURN [x IN [ra, r, d, q] WHERE x IS NOT NULL] AS nodes,
       [x IN [f, b, fq, bq] WHERE x IS NOT NULL] AS rels""",
))

add(Template(
    name="driver_qualifying",
    intent="qualifying_grid",
    answers="A driver's qualifying record in a season, range or career: poles, front rows, average and "
            "best grid slot, qualifying P1s, Q3 appearances, average places gained.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:HAS_STATUS]->(st:Status)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {SEASON} AND {STARTER}
  AND ($circuit IS NULL OR ci.circuitId = $circuit)
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(ra), (q)-[:BY_DRIVER]->(d)
RETURN {name('d')} AS Driver,
       count(DISTINCT ra) AS Races_Started,
       count(CASE WHEN r.grid = 1 THEN 1 END) AS Poles,
       count(CASE WHEN r.grid IN [1, 2] THEN 1 END) AS Front_Row_Starts,
       round(avg(CASE WHEN r.grid > 0 THEN toFloat(r.grid) END), 2) AS Avg_Grid,
       min(CASE WHEN r.grid > 0 THEN r.grid END) AS Best_Grid,
       count(CASE WHEN q.position = 1 THEN 1 END) AS Qualified_First,
       count(CASE WHEN ra.year >= 2006 AND q.q3 IS NOT NULL THEN 1 END) AS Q3_Appearances,
       count(CASE WHEN ra.year >= 2006 AND q IS NOT NULL THEN 1 END) AS Qualifying_Sessions_Since_2006,
       round(avg(CASE WHEN r.grid > 0 AND {CLASSIFIED} THEN toFloat(r.grid - r.positionOrder) END), 2)
           AS Avg_Places_Gained,
       min(s.year) AS First_Season,
       max(s.year) AS Last_Season""",
    params=("driver", "circuit") + SEASON_PARAMS,
    scope=("qualifying", "starts"),
    hops="Result-Race-Season (2 hops), Qualifying-Race",
))

add(Template(
    name="pole_ranking",
    intent="qualifying_grid",
    answers="Which drivers started from pole most often in a season or range (with front rows).",
    cypher=f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON} AND r.grid IN [1, 2]
  AND ($constructor IS NULL OR c.constructorId = $constructor)
WITH d, count(CASE WHEN r.grid = 1 THEN 1 END) AS Poles, count(r) AS Front_Row_Starts
WHERE Poles > 0
RETURN {name('d')} AS Driver, Poles, Front_Row_Starts
ORDER BY Poles DESC, Front_Row_Starts DESC, Driver ASC
LIMIT $top_n""",
    params=("constructor", "top_n") + SEASON_PARAMS,
    scope=("qualifying",),
    hops="Result-Race-Season (2 hops)",
))

# ==================================================================================================
# 6. Pit stops (data from 2011)
# ==================================================================================================
_PIT_TEAM = """
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(rr:Result)-[:FOR_RACE]->(ra)
OPTIONAL MATCH (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH p, d, ra, s, head(collect(c)) AS c
WHERE ($constructor IS NULL OR c.constructorId = $constructor)"""

add(Template(
    name="pit_race_summary",
    intent="pit_stops",
    answers="Pit stops in one race: total stops, drivers who stopped, average stops per driver, most stops, "
            "fastest stop.",
    cypher="""
MATCH (ra:Race {raceId: $race})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS stops, min(p.milliseconds) AS best
WITH ra, count(d) AS Drivers_Who_Stopped, sum(stops) AS Total_Stops,
     round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Driver, max(stops) AS Most_Stops_By_One_Driver,
     min(best) AS fastest_ms
RETURN toString(ra.year) + ' ' + ra.name AS Race, Total_Stops, Drivers_Who_Stopped, Avg_Stops_Per_Driver,
       Most_Stops_By_One_Driver, round(fastest_ms / 1000.0, 3) AS Fastest_Stop_s
LIMIT 1""",
    params=("race",),
    scope=("pit_stops",),
    hops="PitStop-Race, PitStop-Driver",
))

add(Template(
    name="pit_race_stops",
    intent="pit_stops",
    answers="The individual stops of one race, fastest first (optionally one driver or team): driver, "
            "team, lap, stop number, duration.",
    cypher="""
MATCH (ra:Race {raceId: $race})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE ($driver IS NULL OR d.driverId = $driver)""" + _PIT_TEAM + """
RETURN d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor, p.stop AS Stop,
       p.lap AS Lap, round(p.milliseconds / 1000.0, 3) AS Duration_s
ORDER BY p.milliseconds ASC, Driver ASC, Lap ASC
LIMIT $top_n""",
    params=("race", "driver", "constructor", "top_n"),
    scope=("pit_stops",),
    hops="PitStop-Race, PitStop-Driver-Result-Constructor",
    graphical=True,
    subgraph="""
MATCH (ra:Race {raceId: $race})<-[f:FOR_RACE]-(p:PitStop)-[b:BY_DRIVER]->(d:Driver)
WHERE ($driver IS NULL OR d.driverId = $driver)
WITH ra, p, d, f, b
ORDER BY p.milliseconds ASC
LIMIT 3
RETURN [ra, p, d] AS nodes, [f, b] AS rels""",
))

add(Template(
    name="pit_season_drivers",
    intent="pit_stops",
    answers="Pit stops per driver over a season or range (optionally one driver or team): races, stops, "
            "average stops per race, fastest stop.",
    cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE {SEASON} AND ($driver IS NULL OR d.driverId = $driver)""" + _PIT_TEAM + f"""
WITH d, ra, count(p) AS stops, min(p.milliseconds) AS best
WITH d, count(ra) AS Races_With_Stops, sum(stops) AS Total_Stops,
     round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Race, min(best) AS best
RETURN {name('d')} AS Driver, Races_With_Stops, Total_Stops, Avg_Stops_Per_Race,
       round(best / 1000.0, 3) AS Fastest_Stop_s
ORDER BY Total_Stops DESC, Driver ASC
LIMIT 25""",
    params=("driver", "constructor") + SEASON_PARAMS,
    scope=("pit_stops",),
    hops="PitStop-Race-Season (2 hops)",
))

add(Template(
    name="pit_season_overview",
    intent="pit_stops",
    answers="Pit stops over a whole season or range: races, drivers, total stops, average stops per driver "
            "per race.",
    cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE {SEASON}
WITH s, ra, d, count(p) AS stops
WITH count(DISTINCT ra) AS Races, count(DISTINCT d) AS Drivers, sum(stops) AS Total_Stops,
     round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Driver_Per_Race,
     min(s.year) AS First_Season, max(s.year) AS Last_Season
WHERE Races > 0
RETURN Races, Drivers, Total_Stops, Avg_Stops_Per_Driver_Per_Race, First_Season, Last_Season""",
    params=SEASON_PARAMS,
    scope=("pit_stops",),
    hops="PitStop-Race-Season (2 hops)",
))

add(Template(
    name="pit_season_fastest",
    intent="pit_stops",
    answers="The fastest pit stops of a season or range (optionally one driver or team).",
    cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE {SEASON} AND ($driver IS NULL OR d.driverId = $driver)""" + _PIT_TEAM + f"""
RETURN {name('d')} AS Driver, c.constructor_name AS Constructor, toString(ra.year) + ' ' + ra.name AS Race,
       p.lap AS Lap, round(p.milliseconds / 1000.0, 3) AS Duration_s
ORDER BY p.milliseconds ASC, Driver ASC, Lap ASC
LIMIT $top_n""",
    params=("driver", "constructor", "top_n") + SEASON_PARAMS,
    scope=("pit_stops",),
    hops="PitStop-Race-Season (2 hops), PitStop-Driver-Result-Constructor",
))

# ==================================================================================================
# 7. Season and history
# ==================================================================================================
add(Template(
    name="season_overview",
    intent="season_history",
    answers="Per season: number of Grands Prix, drivers who started and teams, with the first and last "
            "race date.",
    cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:HAS_STATUS]->(st:Status)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON} AND {STARTER}
WITH s, count(DISTINCT ra) AS Races, count(DISTINCT d) AS Drivers, count(DISTINCT c) AS Constructors,
     min(ra.date) AS First_Race_Date, max(ra.date) AS Last_Race_Date
RETURN s.year AS Season, Races, Drivers, Constructors, First_Race_Date, Last_Race_Date
ORDER BY Season
LIMIT 80""",
    params=SEASON_PARAMS,
    scope=("results", "starts"),
    hops="Driver-Result-Race-Season (3 hops)",
))

add(Template(
    name="season_standings",
    intent="season_history",
    answers="Drivers ranked by Grand Prix points in a season or range (the points leader), with wins and "
            "podiums.",
    cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE {SEASON}
WITH d, sum(r.points) AS Points,
     count(CASE WHEN r.positionOrder = 1 THEN 1 END) AS Wins,
     count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Podiums
WHERE Points > 0 OR Wins > 0
RETURN {name('d')} AS Driver, Points, Wins, Podiums
ORDER BY Points DESC, Wins DESC, Driver ASC
LIMIT $top_n""",
    params=("top_n",) + SEASON_PARAMS,
    scope=("results", "points"),
    hops="Driver-Result-Race-Season (3 hops)",
))

add(Template(
    name="team_changes",
    intent="season_history",
    answers="Which drivers drove for a different team in one season than in another (the generalised "
            "Milestone 2 query 5). One row: the number of drivers and the list; zero is a valid answer.",
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$season_a, $season_b]
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS season, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, season, collect(c)[0] AS team
WITH d, collect({season: season, team: team}) AS teams
WITH d, [t IN teams WHERE t.season = $season_a | t.team][0] AS ta,
        [t IN teams WHERE t.season = $season_b | t.team][0] AS tb
WHERE ta IS NOT NULL AND tb IS NOT NULL AND ta <> tb
WITH d, ta, tb,
     coalesce([x IN $lineage_a WHERE x[0] = ta.constructorId | x[1]][0], 'id' + toString(ta.constructorId)) AS la,
     coalesce([x IN $lineage_b WHERE x[0] = tb.constructorId | x[1]][0], 'id' + toString(tb.constructorId)) AS lb
WHERE la <> lb
WITH d.forename + ' ' + d.surname AS driver, ta.constructor_name AS from_team, tb.constructor_name AS to_team
ORDER BY driver
WITH collect(driver + ': ' + from_team + ' -> ' + to_team) AS changes
MATCH (sa:Season {year: $season_a}) WHERE EXISTS { (sa)<-[:IN_SEASON]-(:Race) }
MATCH (sb:Season {year: $season_b}) WHERE EXISTS { (sb)<-[:IN_SEASON]-(:Race) }
RETURN sa.year AS First_Season, sb.year AS Second_Season, size(changes) AS Drivers_Changed,
       changes AS Changes
LIMIT 1""",
    params=("season_a", "season_b", "lineage_a", "lineage_b"),
    scope=("team_changes",),
    hops="Driver-Result-Race-Season (3 hops), Result-Constructor",
))

# ==================================================================================================
# 8. Pre-race graph facts for the podium explanation (brief section 4.c)
#    Every template keeps only races whose date is strictly before the scored race ($before_date).
# ==================================================================================================
add(Template(
    name="pre_driver_circuit",
    intent="podium_prediction",
    answers="Before a race: the driver's earlier record at this circuit (starts, wins, podiums, best and "
            "average finish, last visit).",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {{circuitId: $circuit}})
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before_date) AND {STARTER}
RETURN {name('d')} AS Driver, ci.circuit_name AS Circuit,
       count(DISTINCT ra) AS Earlier_Starts_Here,
       count(CASE WHEN r.positionOrder = 1 THEN 1 END) AS Wins_Here,
       count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Podiums_Here,
       min(r.positionOrder) AS Best_Finish_Here,
       round(avg(toFloat(r.positionOrder)), 2) AS Avg_Finish_Here,
       max(ra.year) AS Last_Season_Here""",
    params=("driver", "circuit", "before_date"),
    scope=("results", "starts"),
    hops="Driver-Result-Race-Circuit (3 hops)",
))

add(Template(
    name="pre_driver_season",
    intent="podium_prediction",
    answers="Before a race: the driver's results earlier in the same season (races, points, wins, podiums, "
            "average finish).",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before_date) AND {STARTER}
RETURN {name('d')} AS Driver, s.year AS Season,
       count(DISTINCT ra) AS Earlier_Races_This_Season,
       sum(r.points) AS Points_So_Far,
       count(CASE WHEN r.positionOrder = 1 THEN 1 END) AS Wins_So_Far,
       count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Podiums_So_Far,
       round(avg(toFloat(r.positionOrder)), 2) AS Avg_Finish_So_Far""",
    params=("driver", "season", "before_date"),
    scope=("results", "points", "starts"),
    hops="Driver-Result-Race-Season (3 hops)",
))

add(Template(
    name="pre_team_season",
    intent="podium_prediction",
    answers="Before a race: the team's reliability and podiums earlier in the same season.",
    cypher=f"""
MATCH (c:Constructor {{constructorId: $constructor}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before_date) AND {STARTER}
WITH c, s, count(r) AS Starts, count(CASE WHEN {CLASSIFIED} THEN 1 END) AS Classified,
     count(CASE WHEN st.status IN $mechanical THEN 1 END) AS Mechanical_Failures,
     count(CASE WHEN r.positionOrder <= 3 THEN 1 END) AS Podiums, count(DISTINCT ra) AS Races
RETURN c.constructor_name AS Constructor, s.year AS Season, Races AS Earlier_Races_This_Season,
       Starts AS Car_Starts, Classified, Mechanical_Failures,
       round(toFloat(Classified) / Starts, 3) AS Classified_Rate, Podiums AS Team_Podiums_So_Far""",
    params=("constructor", "season", "before_date", "mechanical"),
    scope=("results", "reliability"),
    hops="Constructor-Result-Race-Season (3 hops), Result-Status",
))

TEMPLATES = T
