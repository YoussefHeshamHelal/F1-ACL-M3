"""Neural intent classifier (brief 1.a): embedding similarity with all-MiniLM-L6-v2.

The example phrasings of every intent (nlu/intent_examples.py) are embedded once. A message is
embedded the same way (its masked form) and each intent's score is its nearest example's cosine
similarity. Decision rules, in order:

  1. Follow-up: a short message made only of entities, years and filler words ("And in 2020?",
     "What about Norris?") keeps the cached intent.
  2. Confident: best score >= MIN_SCORE and (best - second best) >= MARGIN.
       - best intent is a question type -> that intent;
       - best intent is out_of_scope    -> accepted only if the domain check agrees (the message has
         nothing about F1, or asks about an F1 topic the graph does not contain); otherwise the user
         is asked to rephrase. Out of scope is never decided by similarity alone.
  3. Not confident: a short message opening with a follow-up cue keeps the cached intent; a message
     with nothing about F1 at all is out of scope (low similarity *and* no F1 content); anything
     else -> ask the user to rephrase instead of guessing.

MIN_SCORE and MARGIN are chosen on the development set only (eval/eval_intents.py --tune) and
stored in eval/results/embedding_thresholds.json.
"""
import json
from pathlib import Path

import numpy as np

from nlu.common import IntentResult, domain_says_out_of_scope, is_followup
from nlu.embedder import MiniLMEmbedder
from nlu.intent_examples import EXAMPLES
from nlu.intents import REPHRASE

THRESHOLDS_FILE = Path(__file__).resolve().parent.parent / "eval" / "results" / "embedding_thresholds.json"
DEFAULT_MIN_SCORE, DEFAULT_MARGIN = 0.5, 0.03


def load_thresholds():
    if THRESHOLDS_FILE.exists():
        data = json.loads(THRESHOLDS_FILE.read_text())
        return data["min_score"], data["margin"]
    return DEFAULT_MIN_SCORE, DEFAULT_MARGIN


class EmbeddingClassifier:
    name = "embedding similarity (all-MiniLM-L6-v2)"

    def __init__(self, embedder=None, min_score=None, margin=None):
        self.embedder = embedder or MiniLMEmbedder()
        saved_min, saved_margin = load_thresholds()
        self.min_score = saved_min if min_score is None else min_score
        self.margin = saved_margin if margin is None else margin
        self.labels = [label for label, texts in EXAMPLES.items() for _ in texts]
        self.texts = [t for texts in EXAMPLES.values() for t in texts]
        self.example_vectors = self.embedder.encode(self.texts)
        self.intents = list(EXAMPLES)

    def intent_scores(self, masked_text):
        """{intent: cosine similarity of its nearest example} and the nearest example per intent."""
        v = self.embedder.encode([masked_text])[0]
        sims = self.example_vectors @ v
        scores, nearest = {}, {}
        for intent in self.intents:
            idx = [i for i, label in enumerate(self.labels) if label == intent]
            j = idx[int(np.argmax(sims[idx]))]
            scores[intent], nearest[intent] = float(sims[j]), self.texts[j]
        return scores, nearest

    def classify(self, ext, cached_intent=None, scores=None):
        if is_followup(ext, cached_intent, strict=True):
            return IntentResult(cached_intent, followup=True, method=self.name,
                                reason="only entities / years: follow-up keeps the cached intent")
        if scores is None:
            scores, _ = self.intent_scores(ext.masked)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        (best, top), (_second, runner) = ranked[0], ranked[1]
        margin = top - runner
        common = dict(method=self.name, best=best, score=round(top, 4), margin=round(margin, 4),
                      scores={k: round(v, 4) for k, v in ranked[:4]})
        if top >= self.min_score and margin >= self.margin:
            if best != "out_of_scope":
                return IntentResult(best, reason="nearest examples", **common)
            if domain_says_out_of_scope(ext):
                return IntentResult("out_of_scope", reason="similar to out-of-scope examples and the domain "
                                                           "check agrees", **common)
            return IntentResult(REPHRASE, reason="similar to out-of-scope examples, but the message is about "
                                                 "F1 topics the graph covers", **common)
        if is_followup(ext, cached_intent):
            return IntentResult(cached_intent, followup=True, reason="follow-up cue, no confident new intent",
                                **common)
        if not ext.has_f1_signal:
            return IntentResult("out_of_scope", reason="low similarity to every intent and nothing about F1",
                                **common)
        return IntentResult(REPHRASE, reason=f"not confident (score {top:.2f}, margin {margin:.2f})", **common)
