"""
Fetch the retrieved rows of the few-shot examples (llm/fewshot.py) and save them to llm/fewshot_rows.json.

Each example is a real question run through the same pipeline as the app (Part A session, Part B router
and templates), so the worked examples show real context. The example questions are checked against the
evaluated questions (QA test set, intent test and development sets): after masking, none may be identical
or one word apart (token Jaccard >= 0.75, the Part A phrasing rule).

Run from the project root:
    python tools/build_fewshot_rows.py               (Neo4j must be running)
    python tools/build_fewshot_rows.py --reference   (no Neo4j: the pandas versions of the templates)
The last line is FEWSHOT_ROWS_OK or FEWSHOT_OVERLAP_TOO_HIGH.
"""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.eval_intents import MAX_EXAMPLE_OVERLAP           # noqa: E402
from eval.eval_qa import to_jsonable                         # noqa: E402
from llm.fewshot import EXAMPLES, ROWS_FILE                   # noqa: E402
from nlu.entities import extract                              # noqa: E402
from nlu.pipeline import NLUSession                           # noqa: E402
from retrieval.router import plan                             # noqa: E402

EVALUATED = [("eval/qa_test_set.csv", "question"), ("eval/intent_test_set.csv", "question"),
             ("eval/intent_dev_set.csv", "question")]


def overlap_report():
    evaluated = []
    for path, col in EVALUATED:
        with open(os.path.join(ROOT, path), encoding="utf-8") as handle:
            evaluated += [(path, r["id"], r[col]) for r in csv.DictReader(handle)]
    masked = [(p, i, set(extract(q).masked.split()), q) for p, i, q in evaluated]
    worst = []
    for ex in EXAMPLES:
        for text in {ex["question"], ex["source_question"]}:
            words = set(extract(text).masked.split())
            score, where = max(((len(words & m) / len(words | m)), f"{p}:{i} {q!r}") for p, i, m, q in masked)
            worst.append((round(score, 3), ex["id"], text, where))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args(argv)

    report = overlap_report()
    for score, ex_id, text, where in report:
        print(f"{ex_id}: {text!r}  highest overlap {score} with {where}")
    if max(r[0] for r in report) >= MAX_EXAMPLE_OVERLAP:
        print("FEWSHOT_OVERLAP_TOO_HIGH")
        return 1

    if args.reference:
        from eval.eval_qa import ReferenceBackend as Backend
    else:
        from eval.eval_qa import Neo4jBackend as Backend
    backend = Backend()
    out = []
    try:
        for ex in EXAMPLES:
            session = NLUSession()
            turn = session.process(ex["source_question"])
            if turn.status != "ready":
                raise SystemExit(f"{ex['id']}: the source question did not resolve ({turn.status}: {turn.message})")
            calls = plan(turn.intent, turn.slots, ex["source_question"])
            results = backend.run(turn.intent, calls)
            out.append({"id": ex["id"], "source_question": ex["source_question"], "intent": turn.intent,
                        "entities": turn.slots.display(),
                        "results": [{"template": r["template"],
                                         "rows": [{k: to_jsonable(v) for k, v in row.items()} for row in r["rows"]]}
                                        for r in results]})
            print(f"{ex['id']}: {turn.intent} {turn.slots.display()} -> "
                  + ", ".join(f"{r['template']} ({len(r['rows'])} rows)" for r in results))
    finally:
        backend.close()
    with open(ROWS_FILE, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1, ensure_ascii=False, default=str)
    print("FEWSHOT_ROWS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
