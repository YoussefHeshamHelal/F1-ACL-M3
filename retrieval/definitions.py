"""Shared definitions for the Cypher templates, taken from the Milestone 1 notebook.

Nothing here is new: each rule below is the one the Milestone 1 notebook used, so the chat answers and
the podium model agree on what a "start", a "finish" or a "mechanical failure" is.

* Starter (M1 section 2.6): every Result row except the non-starters. A non-starter has the status
  "Did not prequalify", "Did not qualify" or "107% Rule", or started from grid 0 with the status
  "Withdrew" or "Excluded". A grid-0 row with any other status is a pit-lane start and counts as a start.
* Classified finish (M1 section 2.5, Milestone 2 query 2): status "Finished" or "+N Lap(s)".
* Mechanical failure (M1 section 2.5): the "mechanical" group of STATUS_GROUPS.
* Podium (M1): positionOrder <= 3. Win: positionOrder = 1. Pole: grid = 1 (M1 section 3.1 and 8.1).
* Points are the Grand Prix points stored on the Result nodes. Sprint results are not in the graph.
"""

# M1 STATUS_GROUPS['mechanical'] (section 2.5), unchanged.
MECHANICAL_STATUSES = [
    'Engine', 'Gearbox', 'Transmission', 'Clutch', 'Hydraulics', 'Electrical', 'Radiator', 'Suspension',
    'Brakes', 'Differential', 'Overheating', 'Mechanical', 'Tyre', 'Driver Seat', 'Driveshaft',
    'Fuel pressure', 'Front wing', 'Water pressure', 'Wheel', 'Throttle', 'Steering', 'Technical',
    'Electronics', 'Broken wing', 'Heat shield fire', 'Exhaust', 'Oil leak', 'Wheel rim', 'Water leak',
    'Fuel pump', 'Track rod', 'Oil pressure', 'Engine fire', 'Engine misfire', 'Wheel nut', 'Pneumatics',
    'Handling', 'Rear wing', 'Fire', 'Wheel bearing', 'Fuel system', 'Oil line', 'Launch control', 'Fuel',
    'Power loss', 'Vibrations', 'Drivetrain', 'Ignition', 'Chassis', 'Battery', 'Halfshaft', 'Crankshaft',
    'Alternator', 'Safety belt', 'Oil pump', 'Fuel leak', 'Injection', 'Distributor', 'Turbo', 'CV joint',
    'Water pump', 'Spark plugs', 'Fuel pipe', 'Oil pipe', 'Axle', 'Water pipe', 'Magneto', 'Supercharger',
    'Power Unit', 'ERS', 'Brake duct', 'Seat', 'Undertray', 'Cooling system']


def starter(result="r", status="st"):
    """Cypher condition: the Result row is a start (M1 section 2.6)."""
    return (f"NOT ({status}.status = 'Did not prequalify' "
            f"OR {status}.status IN ['Did not qualify', '107% Rule'] "
            f"OR ({result}.grid = 0 AND {status}.status IN ['Withdrew', 'Excluded']))")


def classified(status="st"):
    """Cypher condition: a classified finish (M1 section 2.5, Milestone 2 query 2)."""
    return f"({status}.status = 'Finished' OR {status}.status STARTS WITH '+')"


def season_filter(season="s"):
    """Cypher condition on a Season node; every bound is optional ($null means no limit)."""
    return (f"($season_start IS NULL OR {season}.year >= $season_start) "
            f"AND ($season_end IS NULL OR {season}.year <= $season_end) "
            f"AND ($years IS NULL OR {season}.year IN $years)")


def name(node):
    return f"{node}.forename + ' ' + {node}.surname"


# Scope notes. The language model must state the scope of the figures (brief section 3.a), so every
# template carries the note that applies to it.
SCOPE = {
    "results": "Grand Prix results 1950-2024 from the knowledge graph; sprint races are not included. "
               "Seasons 1950-1960 include the Indianapolis 500, which counted for the championship.",
    "points": "Points are Grand Prix points only (no sprint points), so totals from 2021 on can be lower "
              "than the official championship totals; before 1991 not every result counted officially.",
    "team_points": "Team points are the sum of its drivers' Grand Prix points; this can differ from the "
                   "official constructors' championship (sprint points, early scoring rules, exclusions).",
    "starts": "Starts exclude entries that did not qualify, did not pre-qualify or withdrew before the start.",
    "reliability": "Classified = finished or classified laps down. Mechanical failures use the Milestone 1 "
                   "status groups (engine, gearbox, hydraulics, ...). Accidents are not mechanical.",
    "qualifying": "Pole means starting from grid slot 1 (as in Milestone 1). Qualifying positions exist from "
                  "1994 and Q3 from 2006. Places gained = grid slot minus finishing position, for classified "
                  "finishers that started from a grid slot.",
    "pit_stops": "Pit-stop data exists from the 2011 season. Durations are pit-lane times as recorded; a stop "
                 "during a red flag can be very long.",
    "team_changes": "A driver's team in a season is the team he drove for most often that season. Team "
                    "renames (for example Renault to Alpine) are not counted as changes (Milestone 1 team "
                    "lineage).",
    "circuits": "Races counted are the Grand Prix races at the circuit in the data (1950-2024).",
}
