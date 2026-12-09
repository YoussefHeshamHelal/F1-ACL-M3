"""
Create_kg.py
Milestone 2 - Formula 1 Knowledge Graph

Reads the Formula 1 CSV files that sit in the same directory as this script
and builds the Knowledge Graph in Neo4j following the milestone schema.

Connection settings are read from config.txt (same directory), by key:
    URI=neo4j://localhost:7687
    USERNAME=neo4j
    PASSWORD=your_password
An optional DATABASE=<name> line is used when present. No database name is
hardcoded: without a DATABASE line the server's default database is used.

The script is safe to re-run: every node and relationship is written with
MERGE on its unique identifier, so nothing is ever duplicated.

Requires:  pip install neo4j
Run with:  python Create_kg.py
"""

import csv
import os
import sys
import time
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = "config.txt"
BATCH_SIZE = 5000
MISSING = "\\N"  # the literal \N used by the dataset for missing values


# --------------------------------------------------------------------------
# Files and configuration
# --------------------------------------------------------------------------

def find_file(name):
    """Locate a file next to this script (falls back to the working directory)."""
    for folder in (BASE_DIR, os.getcwd()):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Could not find '%s' in %s (or in the current working directory)." % (name, BASE_DIR)
    )


def read_config(path):
    """Read KEY=VALUE lines. Values are looked up by key, never by line number."""
    config = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)  # split once: a password may contain '='
            config[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not config.get(key):
            raise ValueError("config.txt is missing a value for %s" % key)
    return config


def read_csv(name):
    """Read a CSV file into a list of dicts, keeping every value as raw text."""
    with open(find_file(name), "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------
# Value conversion
# --------------------------------------------------------------------------

def is_missing(value):
    """True for the \\N sentinel and for empty cells (e.g. empty q2 / q3)."""
    if value is None:
        return True
    text = value.strip()
    return text == "" or text == MISSING


def to_int(value):
    text = value.strip()
    try:
        return int(text)
    except ValueError:
        number = float(text)
        if number != int(number):
            raise
        return int(number)


def to_float(value):
    return float(value.strip())


def to_date(value):
    # A Python date is stored by the Neo4j driver as a native Neo4j Date.
    return date.fromisoformat(value.strip())


def to_str(value):
    return value


def build_props(row, spec):
    """Build the property map for one node; missing values are omitted entirely."""
    props = {}
    for column, prop_name, convert in spec:
        value = row.get(column)
        if is_missing(value):
            continue
        props[prop_name] = convert(value)
    return props


# --------------------------------------------------------------------------
# Schema: (CSV column, property name, type) for every node label
# --------------------------------------------------------------------------

DRIVER_SPEC = [
    ("driverId", "driverId", to_int),
    ("driverRef", "driverRef", to_str),
    ("number", "number", to_int),
    ("code", "code", to_str),
    ("forename", "forename", to_str),
    ("surname", "surname", to_str),
    ("dob", "dob", to_date),
    ("nationality", "nationality", to_str),
]

CONSTRUCTOR_SPEC = [
    ("constructorId", "constructorId", to_int),
    ("constructorRef", "constructorRef", to_str),
    ("name", "constructor_name", to_str),
    ("nationality", "constructor_nationality", to_str),
]

CIRCUIT_SPEC = [
    ("circuitId", "circuitId", to_int),
    ("circuitRef", "circuitRef", to_str),
    ("name", "circuit_name", to_str),
    ("location", "circuit_loc", to_str),
    ("country", "circuit_country", to_str),
    ("lat", "lat", to_float),
    ("lng", "lng", to_float),
    ("alt", "alt", to_int),
]

SEASON_SPEC = [
    ("year", "year", to_int),
]

STATUS_SPEC = [
    ("statusId", "statusId", to_int),
    ("status", "status", to_str),
]

RACE_SPEC = [
    ("raceId", "raceId", to_int),
    ("year", "year", to_int),
    ("round", "round", to_int),
    ("name", "name", to_str),
    ("date", "date", to_date),
    ("time", "time", to_str),
]

RESULT_SPEC = [
    ("resultId", "resultId", to_int),
    ("number", "number", to_int),
    ("grid", "grid", to_int),
    ("position", "position", to_int),
    ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int),
    ("points", "points", to_float),
    ("laps", "laps", to_int),
    ("time", "time", to_str),
    ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int),
    ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str),
    ("fastestLapSpeed", "fastestLapSpeed", to_float),
]

QUALIFYING_SPEC = [
    ("qualifyId", "qualifyId", to_int),
    ("number", "number", to_int),
    ("position", "position", to_int),
    ("q1", "q1", to_str),
    ("q2", "q2", to_str),
    ("q3", "q3", to_str),
]

PITSTOP_SPEC = [
    ("stop", "stop", to_int),
    ("lap", "lap", to_int),
    ("time", "time", to_str),
    ("duration", "duration", to_str),
    ("milliseconds", "milliseconds", to_int),
]

# label -> unique identifier property
UNIQUE_KEYS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


# --------------------------------------------------------------------------
# Preparing the data (pure Python, no database needed)
# --------------------------------------------------------------------------

def prepare_data():
    """Read the nine CSV files and turn them into typed node rows and link rows."""
    data = {}

    # Entity nodes
    data["drivers"] = [build_props(r, DRIVER_SPEC) for r in read_csv("drivers.csv")]
    data["constructors"] = [build_props(r, CONSTRUCTOR_SPEC) for r in read_csv("constructors.csv")]
    data["circuits"] = [build_props(r, CIRCUIT_SPEC) for r in read_csv("circuits.csv")]
    data["seasons"] = [build_props(r, SEASON_SPEC) for r in read_csv("seasons.csv")]
    data["statuses"] = [build_props(r, STATUS_SPEC) for r in read_csv("status.csv")]

    # Race nodes and their links to Circuit and Season
    data["races"] = []
    data["race_links"] = []
    for r in read_csv("races.csv"):
        props = build_props(r, RACE_SPEC)
        data["races"].append(props)
        data["race_links"].append({
            "id": props["raceId"],
            "circuitId": to_int(r["circuitId"]),
            "year": props["year"],
        })

    # Result fact nodes and their links
    data["results"] = []
    data["result_links"] = []
    for r in read_csv("results.csv"):
        props = build_props(r, RESULT_SPEC)
        data["results"].append(props)
        data["result_links"].append({
            "id": props["resultId"],
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "statusId": to_int(r["statusId"]),
        })

    # Qualifying fact nodes and their links
    data["qualifying"] = []
    data["qualifying_links"] = []
    for r in read_csv("qualifying.csv"):
        props = build_props(r, QUALIFYING_SPEC)
        data["qualifying"].append(props)
        data["qualifying_links"].append({
            "id": props["qualifyId"],
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
        })

    # PitStop fact nodes (eventId = raceId:driverId:stop) and their links
    data["pitstops"] = []
    data["pitstop_links"] = []
    for r in read_csv("pit_stops.csv"):
        race_id = to_int(r["raceId"])
        driver_id = to_int(r["driverId"])
        props = build_props(r, PITSTOP_SPEC)
        event_id = "%d:%d:%d" % (race_id, driver_id, props["stop"])
        props["eventId"] = event_id
        data["pitstops"].append(props)
        data["pitstop_links"].append({
            "id": event_id,
            "raceId": race_id,
            "driverId": driver_id,
        })

    return data


# --------------------------------------------------------------------------
# Writing to Neo4j
# --------------------------------------------------------------------------

def run_write(session, query, **params):
    """Run one write query in a managed (auto-retrying) transaction."""
    def work(tx):
        tx.run(query, **params).consume()

    runner = getattr(session, "execute_write", None)
    if runner is None:  # older driver versions
        runner = session.write_transaction
    runner(work)


def write_batches(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        run_write(session, query, rows=rows[start:start + BATCH_SIZE])


def create_constraints(session):
    """One uniqueness constraint per label: blocks duplicates and indexes the key."""
    for label, key in UNIQUE_KEYS:
        name = "%s_%s_unique" % (label.lower(), key.lower())
        statements = [
            "CREATE CONSTRAINT %s IF NOT EXISTS FOR (n:%s) REQUIRE n.%s IS UNIQUE" % (name, label, key),
            "CREATE CONSTRAINT %s IF NOT EXISTS ON (n:%s) ASSERT n.%s IS UNIQUE" % (name, label, key),
        ]
        created = False
        first_error = None
        for statement in statements:
            try:
                session.run(statement).consume()
                created = True
                break
            except Exception as error:  # the older syntax is tried next
                if first_error is None:
                    first_error = error
        if not created:
            # MERGE below still prevents duplicates; the load is only slower.
            print("  Warning: could not create constraint on %s.%s (%s)" % (label, key, first_error))


def merge_nodes(session, label, key, rows):
    """MERGE each node on its unique identifier, then set exactly its properties."""
    query = (
        "UNWIND $rows AS row "
        "MERGE (n:%s {%s: row.%s}) "
        "SET n = row" % (label, key, key)
    )
    write_batches(session, query, rows)
    print("  %-11s nodes: %6d rows" % (label, len(rows)))


def merge_links(session, child_label, child_key, rel_type, parent_label, parent_key, row_key, rows):
    """MERGE (child)-[:REL]->(parent). Parents are only matched, never created."""
    query = (
        "UNWIND $rows AS row "
        "MATCH (child:%s {%s: row.id}) "
        "MATCH (parent:%s {%s: row.%s}) "
        "MERGE (child)-[:%s]->(parent)" % (child_label, child_key, parent_label, parent_key, row_key, rel_type)
    )
    write_batches(session, query, rows)
    print("  (%s)-[:%s]->(%s): %d rows" % (child_label, rel_type, parent_label, len(rows)))


def build_graph(session, data):
    print("Creating uniqueness constraints...")
    create_constraints(session)

    # 1) Parent entity nodes first
    print("Loading entity nodes...")
    merge_nodes(session, "Driver", "driverId", data["drivers"])
    merge_nodes(session, "Constructor", "constructorId", data["constructors"])
    merge_nodes(session, "Circuit", "circuitId", data["circuits"])
    merge_nodes(session, "Season", "year", data["seasons"])
    merge_nodes(session, "Status", "statusId", data["statuses"])

    # 2) Races (need Circuit and Season)
    print("Loading races...")
    merge_nodes(session, "Race", "raceId", data["races"])
    merge_links(session, "Race", "raceId", "AT_CIRCUIT", "Circuit", "circuitId", "circuitId", data["race_links"])
    merge_links(session, "Race", "raceId", "IN_SEASON", "Season", "year", "year", data["race_links"])

    # 3) Fact nodes last (all their parents exist by now)
    print("Loading results...")
    merge_nodes(session, "Result", "resultId", data["results"])
    merge_links(session, "Result", "resultId", "FOR_RACE", "Race", "raceId", "raceId", data["result_links"])
    merge_links(session, "Result", "resultId", "BY_DRIVER", "Driver", "driverId", "driverId", data["result_links"])
    merge_links(session, "Result", "resultId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId", data["result_links"])
    merge_links(session, "Result", "resultId", "HAS_STATUS", "Status", "statusId", "statusId", data["result_links"])

    print("Loading qualifying...")
    merge_nodes(session, "Qualifying", "qualifyId", data["qualifying"])
    merge_links(session, "Qualifying", "qualifyId", "FOR_RACE", "Race", "raceId", "raceId", data["qualifying_links"])
    merge_links(session, "Qualifying", "qualifyId", "BY_DRIVER", "Driver", "driverId", "driverId", data["qualifying_links"])
    merge_links(session, "Qualifying", "qualifyId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId", data["qualifying_links"])

    print("Loading pit stops...")
    merge_nodes(session, "PitStop", "eventId", data["pitstops"])
    merge_links(session, "PitStop", "eventId", "FOR_RACE", "Race", "raceId", "raceId", data["pitstop_links"])
    merge_links(session, "PitStop", "eventId", "BY_DRIVER", "Driver", "driverId", "driverId", data["pitstop_links"])


def print_summary(session, data):
    expected_nodes = sum(len(data[k]) for k in (
        "drivers", "constructors", "circuits", "seasons", "statuses",
        "races", "results", "qualifying", "pitstops"))
    expected_rels = (2 * len(data["race_links"]) + 4 * len(data["result_links"])
                     + 3 * len(data["qualifying_links"]) + 2 * len(data["pitstop_links"]))

    total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

    print("Graph summary:")
    for label, _key in UNIQUE_KEYS:
        count = session.run("MATCH (n:%s) RETURN count(n) AS c" % label).single()["c"]
        print("  %-11s %6d" % (label, count))
    print("  Total nodes:         %d (expected from the CSV files: %d)" % (total_nodes, expected_nodes))
    print("  Total relationships: %d (expected from the CSV files: %d)" % (total_rels, expected_rels))


def main():
    started = time.time()

    config = read_config(find_file(CONFIG_FILE))
    database = config.get("DATABASE") or None  # None -> server default database

    print("Reading CSV files...")
    data = prepare_data()

    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    try:
        if database:
            session = driver.session(database=database)
        else:
            session = driver.session()
        try:
            # Fail fast with a clear error if the server, credentials or database are wrong.
            session.run("RETURN 1 AS ok").consume()
            build_graph(session, data)
            print_summary(session, data)
        finally:
            session.close()
    finally:
        driver.close()

    print("Done in %.1f seconds." % (time.time() - started))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR: %s: %s" % (type(error).__name__, error), file=sys.stderr)
        sys.exit(1)
