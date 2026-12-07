"""Evaluate the question-answering path up to retrieval on eval/qa_test_set.csv.

Each conversation (column `conv`) runs in its own session, turn by turn, so follow-ups and answers to
clarifying questions use the session cache exactly as in the app. For every turn the script checks,
in pipeline order:
    intent    - the turn status (ready / clarify / out_of_scope) and the detected intent
    entity    - the resolved entities (as shown in the interface)
    query     - the template(s) chosen for the question
    retrieval - whether the graph returned rows (empty results are expected for some items)
The first stage that fails is the item's error stage. The language-model stages (misread rows,
hallucination) are added by the answer evaluation in Part C, which reuses the rows saved here.

Gold facts are the rows the correct template returns at evaluation time (brief section 6), so the
retrieved rows of every ready turn are saved to eval/results/qa_results.json.

Run from the project root:
    python -m eval.eval_qa               (Neo4j must be running)
    python -m eval.eval_qa --reference   (no Neo4j: the pandas versions of the templates)
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

from nlu.pipeline import NLUSession
from retrieval.router import plan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_SET = os.path.join(ROOT, "eval", "qa_test_set.csv")
OUT_DIR = os.path.join(ROOT, "eval", "results")
STAGES = ["intent", "entity", "query", "retrieval"]


class ReferenceBackend:
    """The pandas versions of the templates (eval/template_reference.py), for runs without Neo4j."""

    def __init__(self):
        from eval.template_reference import Reference
        self.ref = Reference()

    def run(self, intent, calls):
        return [{"template": c.name, "params": c.params, "cypher": c.template.cypher.strip(),
                 "rows": getattr(self.ref, c.name)(c.params)} for c in calls]

    def close(self):
        pass


class Neo4jBackend:
    def __init__(self):
        from retrieval.graph import Graph
        self.graph = Graph.from_config()

    def run(self, intent, calls):
        out = []
        for c in calls:
            r = self.graph.run_call(c, intent)
            out.append({"template": r.name, "params": r.params, "cypher": r.cypher.strip(), "rows": r.rows,
                        "subgraph_statements": (r.subgraph or {}).get("statements"), "ms": round(r.ms, 1)})
        return out

    def close(self):
        self.graph.close()


def load_items(path=TEST_SET):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check(item, turn, templates, has_data):
    """(stage that failed or None, details)."""
    if turn.status != item["expected_status"] or (turn.intent or "") != item["expected_intent"]:
        return "intent", f"got {turn.status}/{turn.intent}, expected {item['expected_status']}/{item['expected_intent']}"
    if item["expected_entities"]:
        want = json.loads(item["expected_entities"])
        got = turn.slots.display() if turn.slots else {}
        if got != want:
            return "entity", f"got {got}, expected {want}"
    want_t = [t for t in item["expected_templates"].split(";") if t]
    if want_t and templates != want_t:
        return "query", f"got {templates}, expected {want_t}"
    if item["expected_has_data"] in ("yes", "no") and has_data != (item["expected_has_data"] == "yes"):
        return "retrieval", f"has_data={has_data}, expected {item['expected_has_data']}"
    return None, ""


def to_jsonable(v):
    if hasattr(v, "item"):
        return v.item()
    if isinstance(v, float) and v != v:
        return None
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true", help="use the pandas templates instead of Neo4j")
    args = ap.parse_args(argv)
    backend = ReferenceBackend() if args.reference else Neo4jBackend()
    items = load_items()
    by_conv = defaultdict(list)
    for it in items:
        by_conv[it["conv"]].append(it)

    records = []
    try:
        for conv, turns in by_conv.items():
            session = NLUSession()
            for item in turns:
                turn = session.process(item["question"])
                calls = plan(turn.intent, turn.slots, item["question"]) if turn.status == "ready" else []
                results = backend.run(turn.intent, calls) if calls else []
                has_data = any(r["rows"] for r in results) if calls else None
                stage, detail = check(item, turn, [c.name for c in calls], has_data)
                records.append({
                    "id": item["id"], "conv": conv, "question": item["question"], "category": item["category"],
                    "status": turn.status, "intent": turn.intent, "message": turn.message,
                    "entities": turn.slots.display() if turn.slots else {},
                    "cache": session.cache_display(),
                    "templates": [c.name for c in calls], "has_data": has_data,
                    "ok": stage is None, "error_stage": stage, "detail": detail,
                    "results": [{**r, "rows": [{k: to_jsonable(v) for k, v in row.items()} for row in r["rows"]],
                                 "params": {k: v for k, v in r["params"].items()
                                            if k not in ("mechanical", "lineage_a", "lineage_b")}}
                                for r in results],
                })
    finally:
        backend.close()

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "_reference" if args.reference else ""
    with open(os.path.join(OUT_DIR, f"qa_results{suffix}.json"), "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=1, ensure_ascii=False, default=str)
    with open(os.path.join(OUT_DIR, f"qa_results{suffix}.csv"), "w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["id", "category", "question", "status", "intent", "entities", "templates", "has_data", "ok",
                    "error_stage", "detail"])
        for r in records:
            w.writerow([r["id"], r["category"], r["question"], r["status"], r["intent"],
                        json.dumps(r["entities"], ensure_ascii=False), ";".join(r["templates"]), r["has_data"],
                        r["ok"], r["error_stage"] or "", r["detail"]])

    n_ok = sum(r["ok"] for r in records)
    print(f"QA items: {len(records)}   passed: {n_ok}   failed: {len(records) - n_ok}")
    cats = Counter(r["category"] for r in records)
    for cat in sorted(cats):
        ok = sum(r["ok"] for r in records if r["category"] == cat)
        print(f"  {cat:<13} {ok}/{cats[cat]}")
    stages = Counter(r["error_stage"] for r in records if r["error_stage"])
    print("failures by stage: " + (", ".join(f"{s}={stages[s]}" for s in STAGES if stages[s]) or "none"))
    for r in records:
        if not r["ok"]:
            print(f"  {r['id']} [{r['error_stage']}] {r['question']!r}: {r['detail']}")
    print("QA_EVAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
