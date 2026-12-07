"""Worked examples for the few-shot grounded-answer prompt (brief section 3.a: "with and without worked
example answers in the prompt").

Three examples, one for each behaviour the task asks for:
  F1  a ranked list from two templates, with the scope of the points;
  F2  a single result row, numbers quoted exactly;
  F3  rows that do NOT answer the question: the answer says so and gives only the related facts.
Their rows come from the real graph (tools/build_fewshot_rows.py -> llm/fewshot_rows.json). F3's rows are
those of "What was Kimi Räikkönen's result at the 2012 Abu Dhabi Grand Prix?" shown under a question about
his fastest lap, which those rows cannot answer. None of the questions is in the QA test set or the intent
sets (the build script checks the phrasing overlap). Every number and name in an answer is in its rows
(tests/test_llm.py checks this with the same faithfulness scorer as the evaluation).
"""

import json
import os
from functools import lru_cache

from llm.answer import build_context

ROWS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fewshot_rows.json")

EXAMPLES = [
    {
        "id": "F1",
        "question": "Who were the top three drivers in the 2016 standings?",
        "source_question": "Who were the top three drivers in the 2016 standings?",
        "answer": ("Nico Rosberg topped the 2016 standings with 385 points and 9 wins, just ahead of Lewis "
                   "Hamilton on 380 points with 10 wins, while Daniel Ricciardo was third on 256 points with 1 "
                   "win. The season had 21 Grands Prix. These totals count Grand Prix points only, without "
                   "sprint points."),
    },
    {
        "id": "F2",
        "question": "What was Fernando Alonso's result at the 2012 European Grand Prix?",
        "source_question": "What was Fernando Alonso's result at the 2012 European Grand Prix?",
        "answer": ("Fernando Alonso won the 2012 European Grand Prix for Ferrari: he started from grid slot 11, "
                   "finished first and scored 25 points. This comes from the Grand Prix results in the knowledge "
                   "graph, which leave out sprint races."),
    },
    {
        "id": "F3",
        "question": "What was Kimi Räikkönen's fastest lap at the 2012 Abu Dhabi Grand Prix?",
        "source_question": "What was Kimi Räikkönen's result at the 2012 Abu Dhabi Grand Prix?",
        "answer": ("The knowledge graph results don't include Kimi Räikkönen's lap times for the 2012 Abu Dhabi "
                   "Grand Prix, so I can't tell you his fastest lap. They do show that he won the race for "
                   "Lotus F1 from grid slot 4 and scored 25 points. These are Grand Prix results only."),
    },
]


def load_rows(path=ROWS_FILE):
    with open(path, encoding="utf-8") as handle:
        return {r["id"]: r for r in json.load(handle)}


@lru_cache(maxsize=2)
def examples(path=ROWS_FILE):
    """[{"id", "context", "answer"}] for the few-shot prompt (built once)."""
    rows = load_rows(path)
    out = []
    for ex in EXAMPLES:
        r = rows[ex["id"]]
        ctx = build_context(ex["question"], r["intent"], r["entities"], r["results"])
        out.append({"id": ex["id"], "context": ctx, "answer": ex["answer"]})
    return out
