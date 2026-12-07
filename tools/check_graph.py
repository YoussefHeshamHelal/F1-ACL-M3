"""
Check whether the Milestone 2 knowledge graph is loaded in Neo4j.

Reads the connection settings from config.txt (same keys as Create_kg.py:
URI, USERNAME, PASSWORD, optional DATABASE), counts every node label and
relationship type, and compares them with the counts Create_kg.py would
produce from the CSV files in data/. Two known facts are spot-checked.

The password is never printed.

Run from the project root:  python tools/check_graph.py
The last line is one of:
    GRAPH_OK            the full Milestone 2 graph is loaded
    GRAPH_EMPTY         the database is empty (run the loader)
    GRAPH_PARTIAL       some of the graph is missing (re-run the loader, it is safe)
    GRAPH_OTHER_DATA    the database holds data that is not the Milestone 2 graph
    CANNOT_CONNECT      Neo4j is not running or config.txt is wrong
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

LABEL_FILES = {
    "Driver": "drivers.csv",
    "Constructor": "constructors.csv",
    "Circuit": "circuits.csv",
    "Season": "seasons.csv",
    "Status": "status.csv",
    "Race": "races.csv",
    "Result": "results.csv",
    "Qualifying": "qualifying.csv",
    "PitStop": "pit_stops.csv",
}

# (relationship type, start label, end label, labels whose rows create it)
REL_SPEC = [
    ("AT_CIRCUIT", "Race", "Circuit", ["Race"]),
    ("IN_SEASON", "Race", "Season", ["Race"]),
    ("FOR_RACE", None, "Race", ["Result", "Qualifying", "PitStop"]),
    ("BY_DRIVER", None, "Driver", ["Result", "Qualifying", "PitStop"]),
    ("FOR_CONSTRUCTOR", None, "Constructor", ["Result", "Qualifying"]),
    ("HAS_STATUS", "Result", "Status", ["Result"]),
]


def read_config():
    path = os.path.join(ROOT, "config.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError("config.txt not found in %s" % ROOT)
    config = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not config.get(key):
            raise ValueError("config.txt is missing a value for %s" % key)
    return config


def csv_rows(name):
    with open(os.path.join(DATA, name), "r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main():
    expected_nodes = {label: csv_rows(f) for label, f in LABEL_FILES.items()}
    expected_rels = {rel: sum(expected_nodes[l] for l in sources) for rel, _s, _e, sources in REL_SPEC}

    try:
        from neo4j import GraphDatabase
        config = read_config()
        print("Connecting to %s as %s (database: %s)" % (
            config["URI"], config["USERNAME"], config.get("DATABASE") or "server default"))
        driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
        session = driver.session(database=config["DATABASE"]) if config.get("DATABASE") else driver.session()
        session.run("RETURN 1").consume()
    except Exception as error:
        print("Could not connect: %s: %s" % (type(error).__name__, error))
        print("Is the database started in Neo4j Desktop, and are URI/USERNAME/PASSWORD in config.txt right?")
        print("CANNOT_CONNECT")
        return 1

    try:
        total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        labels = [r["label"] for r in session.run("CALL db.labels() YIELD label RETURN label")]

        print("\nNodes (in Neo4j / expected from the CSV files):")
        node_ok = True
        for label, exp in expected_nodes.items():
            got = session.run("MATCH (n:`%s`) RETURN count(n) AS c" % label).single()["c"]
            node_ok &= got == exp
            print("  %-12s %7d / %7d  %s" % (label, got, exp, "ok" if got == exp else "DIFFERENT"))
        extra_labels = sorted(set(labels) - set(expected_nodes))
        if extra_labels:
            print("  other labels in this database: %s" % ", ".join(extra_labels))

        print("\nRelationships (in Neo4j / expected), with Milestone 2 directions:")
        rel_ok = True
        for rel, start, end, _sources in REL_SPEC:
            pattern = "(%s)-[r:%s]->(:%s)" % (":" + start if start else "", rel, end)
            got = session.run("MATCH %s RETURN count(r) AS c" % pattern).single()["c"]
            exp = expected_rels[rel]
            rel_ok &= got == exp
            print("  %-16s %7d / %7d  %s" % (rel, got, exp, "ok" if got == exp else "DIFFERENT"))

        print("\nTotals: %d nodes (expected %d), %d relationships (expected %d)" % (
            total_nodes, sum(expected_nodes.values()), total_rels, sum(expected_rels.values())))

        facts_ok = True
        if node_ok and rel_ok:
            print("\nSpot checks:")
            row = session.run(
                "MATCH (res:Result)-[:FOR_RACE]->(r:Race {year: 2024, name: 'Abu Dhabi Grand Prix'}), "
                "(res)-[:BY_DRIVER]->(d:Driver) WHERE res.grid = 1 "
                "RETURN d.forename + ' ' + d.surname AS driver").single()
            got = row["driver"] if row else None
            print("  2024 Abu Dhabi GP, grid 1: %s (expected Lando Norris)" % got)
            facts_ok &= got == "Lando Norris"
            row = session.run(
                "MATCH (res:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season {year: 2021}), "
                "(res)-[:BY_DRIVER]->(:Driver {driverRef: 'max_verstappen'}) "
                "RETURN sum(res.points) AS pts").single()
            got = row["pts"] if row else None
            print("  2021 Verstappen Grand Prix points: %s (expected 388.5)" % got)
            facts_ok &= got == 388.5
    finally:
        session.close()
        driver.close()

    if total_nodes == 0:
        verdict = "GRAPH_EMPTY"
    elif node_ok and rel_ok and facts_ok and total_nodes == sum(expected_nodes.values()) \
            and total_rels == sum(expected_rels.values()):
        verdict = "GRAPH_OK"
    elif not any(l in labels for l in expected_nodes):
        verdict = "GRAPH_OTHER_DATA"
    elif extra_labels or total_nodes > sum(expected_nodes.values()):
        verdict = "GRAPH_OTHER_DATA"
    else:
        verdict = "GRAPH_PARTIAL"
    print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
