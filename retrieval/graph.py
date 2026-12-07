"""Run the Cypher templates on the Milestone 2 graph in Neo4j and package the results.

The connection settings come from config.txt in the project root (the same keys as the Milestone 2
Create_kg.py: URI, USERNAME, PASSWORD and an optional DATABASE). config.txt is not committed.
"""

import os
import time
from dataclasses import dataclass, field

from retrieval.definitions import SCOPE
from retrieval.router import TemplateCall, plan
from retrieval.templates import TEMPLATES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NO_DATA_MESSAGE = "The knowledge graph has no data for that question."


def read_config(path=None):
    path = path or os.path.join(ROOT, "config.txt")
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


def to_plain(value):
    """Neo4j values -> JSON-friendly Python values (dates become ISO strings)."""
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if hasattr(value, "iso_format"):
        return value.iso_format()
    return value


@dataclass
class TemplateResult:
    name: str
    intent: str
    cypher: str
    params: dict
    columns: list
    rows: list
    scope: list
    graphical: bool
    subgraph: dict = None             # {"nodes": [...], "rels": [...]} for graphical templates
    ms: float = 0.0

    def to_dict(self):
        return {"template": self.name, "intent": self.intent, "cypher": self.cypher.strip(),
                "params": self.params, "columns": self.columns, "rows": self.rows, "scope": self.scope,
                "graphical": self.graphical, "subgraph": self.subgraph, "ms": round(self.ms, 1)}


@dataclass
class Retrieval:
    intent: str
    results: list = field(default_factory=list)

    @property
    def has_data(self):
        return any(r.rows for r in self.results)

    @property
    def message(self):
        return None if self.has_data else NO_DATA_MESSAGE

    @property
    def scope_notes(self):
        keys = []
        for r in self.results:
            keys.extend(k for k in TEMPLATES[r.name].scope if k not in keys)
        return [SCOPE[k] for k in keys]

    def to_dict(self):
        return {"intent": self.intent, "has_data": self.has_data, "message": self.message,
                "scope": self.scope_notes, "results": [r.to_dict() for r in self.results]}


def _subgraph(records):
    nodes, rels = {}, {}
    for record in records:
        for n in record["nodes"]:
            if n is None:
                continue
            nodes[n.element_id] = {"id": n.element_id, "labels": sorted(n.labels),
                                   "properties": to_plain(dict(n))}
        for r in record["rels"]:
            if r is None:
                continue
            rels[r.element_id] = {"id": r.element_id, "type": r.type,
                                  "start": r.start_node.element_id, "end": r.end_node.element_id}
    label = {nid: n["labels"][0] for nid, n in nodes.items()}
    statements = sorted({f"({label.get(r['start'], '?')})-[:{r['type']}]->({label.get(r['end'], '?')})"
                         for r in rels.values()})
    return {"nodes": list(nodes.values()), "rels": list(rels.values()), "statements": statements}


class Graph:
    """A small wrapper around the Neo4j driver; every query runs in a read transaction."""

    def __init__(self, uri, user, password, database=None):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database or None

    @classmethod
    def from_config(cls, path=None):
        c = read_config(path)
        return cls(c["URI"], c["USERNAME"], c["PASSWORD"], c.get("DATABASE"))

    def close(self):
        self.driver.close()

    def query(self, cypher, params):
        def work(tx):
            result = tx.run(cypher, **params)
            return list(result.keys()), list(result)
        with self.driver.session(database=self.database) as session:
            return session.execute_read(work)

    def run_call(self, call: TemplateCall, intent=None):
        t = call.template
        start = time.perf_counter()
        columns, records = self.query(t.cypher, call.params)
        rows = [{k: to_plain(rec[k]) for k in columns} for rec in records]
        sub = None
        if t.graphical and rows and t.subgraph:
            _cols, sub_records = self.query(t.subgraph, call.params)
            sub = _subgraph(sub_records)
        return TemplateResult(name=t.name, intent=intent or t.intent, cypher=t.cypher, params=call.params,
                              columns=columns, rows=rows, scope=[SCOPE[k] for k in t.scope],
                              graphical=t.graphical, subgraph=sub,
                              ms=(time.perf_counter() - start) * 1000)

    def retrieve(self, intent, slots, text=""):
        calls = plan(intent, slots, text)
        return Retrieval(intent, [self.run_call(c, intent) for c in calls])
