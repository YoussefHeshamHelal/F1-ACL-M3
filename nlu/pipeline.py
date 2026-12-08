"""Input preprocessing for one chat turn: intent -> entities -> clarification or ready-to-query slots.

    session = NLUSession()                     # one per chat; keeps the entity cache
    turn = session.process("How many wins did Schumacher get in 2004?")
    turn.status   -> "clarify"   turn.message -> 'Did you mean Michael Schumacher (1991-2012), ...'
    turn = session.process("Michael")
    turn.status   -> "ready"     turn.intent -> "driver_performance"   turn.slots.params() -> {...}

Statuses:
  ready         intent and every required slot known: run the Cypher template / the prediction
  clarify       ask the user (ambiguous or missing value); the next message is read as the answer
  out_of_scope  the graph cannot answer; the entity cache is left unchanged
  rephrase      the classifier is not confident; ask the user to rephrase
"""
from dataclasses import dataclass, field
from typing import Optional

from nlu.common import IntentResult
from nlu.entities import Clarification, Slots, extract, resolve, resolve_reply
from nlu.intents import REPHRASE
from nlu.rule_classifier import RuleClassifier

OUT_OF_SCOPE_MESSAGE = ("I don't have the knowledge to answer that. I can answer questions about Formula 1 "
                        "results, drivers, teams, circuits, qualifying, pit stops and seasons from 1950 to 2024, "
                        "and predict podium chances.")
REPHRASE_MESSAGE = ("I'm not sure what you are asking. Could you rephrase it? For example: \"How many wins did "
                    "Max Verstappen get in 2023?\" or \"Who won the 2019 German Grand Prix?\"")
# A follow-up keeps the cached intent (brief 1.a). If it names only a team after a driver question (or only
# a driver after a team question), the cached intent cannot use it, so the user is asked whether to switch.
TYPE_SWITCH = {("driver_performance", "team"): ("constructor_season_stats", "a driver", "team results"),
               ("constructor_season_stats", "driver"): ("driver_performance", "a team", "driver results")}


@dataclass
class Turn:
    status: str
    message: str = ""
    intent: Optional[str] = None
    slots: Optional[Slots] = None
    clarification: Optional[Clarification] = None
    classification: Optional[IntentResult] = None
    followup: bool = False
    masked: str = ""
    notes: list = field(default_factory=list)


@dataclass
class _Pending:
    text: str
    intent: str
    followup: bool
    clarification: Clarification
    forced: dict
    classification: IntentResult


class NLUSession:
    def __init__(self, classifier=None):
        self.classifier = classifier or RuleClassifier()      # deployed classifier (eval/results)
        self.cache = None                                       # Slots of the last answered question
        self.cached_intent = None
        self.pending = None

    def cache_display(self):
        return {"intent": self.cached_intent, **(self.cache.display() if self.cache else {})}

    def process(self, text):
        if self.pending is not None and self.pending.clarification.kind == "switch_intent":
            pending, self.pending = self.pending, None
            words = set(text.lower().replace("?", " ").replace("!", " ").replace(".", " ").split())
            if words & {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "please"}:
                return self._resolve(pending.text, pending.clarification.suggestion["intent"], True, {},
                                     pending.classification)
            if words & {"no", "n", "nope", "nah"}:
                return Turn("rephrase", "OK. What would you like to know instead?", intent=pending.intent,
                            classification=pending.classification)
        if self.pending is not None:
            answer = resolve_reply(text, self.pending.clarification)
            pending, self.pending = self.pending, None
            if answer is not None:
                forced = {**pending.forced, **answer}
                return self._resolve(pending.text, pending.intent, pending.followup, forced, pending.classification)
        ext = extract(text)
        result = self.classifier.classify(ext, self.cached_intent)
        if result.label == "out_of_scope":
            return Turn("out_of_scope", OUT_OF_SCOPE_MESSAGE, intent="out_of_scope", classification=result,
                        masked=ext.masked)
        if result.label == REPHRASE:
            return Turn("rephrase", REPHRASE_MESSAGE, classification=result, masked=ext.masked)
        intent = result.label
        if result.followup:
            kinds = {"team" if m.kind in ("constructor", "dual") else m.kind for m in ext.mentions}
            for (cached, kind), (new_intent, was, what) in TYPE_SWITCH.items():
                if intent == cached and kinds == {kind}:
                    named = ext.mentions[0].text
                    clar = Clarification("switch_intent", "intent",
                                         f"Your last question was about {was}. Do you want the {what} for {named} "
                                         f"instead? (yes / no)", suggestion={"intent": new_intent})
                    self.pending = _Pending(text, intent, True, clar, {}, result)
                    return Turn("clarify", clar.question, intent=intent, clarification=clar,
                                classification=result, followup=True, masked=ext.masked)
        return self._resolve(text, intent, result.followup, {}, result, ext)

    def _resolve(self, text, intent, followup, forced, classification, ext=None):
        ext = ext or extract(text)
        slots, clar = resolve(ext, intent, cache=self.cache, followup=followup, forced=forced)
        if clar is not None:
            self.pending = _Pending(text, intent, followup, clar, forced, classification)
            return Turn("clarify", clar.question, intent=intent, slots=slots, clarification=clar,
                        classification=classification, followup=followup, masked=ext.masked, notes=slots.notes)
        self.cache = self._updated_cache(slots, followup)
        self.cached_intent = intent
        return Turn("ready", intent=intent, slots=slots, classification=classification, followup=followup,
                    masked=ext.masked, notes=slots.notes)

    def _updated_cache(self, slots, followup=True):
        """Store the last identified entities (brief 1.b).

        A new question's slots already hold everything it uses, including the required slots it took from the
        cache, so they become the cache: entities of older, unrelated questions must not reach a later
        follow-up ("2021?" after a points question must not keep a circuit from three questions earlier).
        A follow-up keeps the cached slots it did not name.
        """
        if self.cache is None or not followup:
            return slots
        merged = Slots(**{f: getattr(self.cache, f) for f in Slots.ENTITY_FIELDS})
        for f in Slots.ENTITY_FIELDS:
            if getattr(slots, f) is not None:
                setattr(merged, f, getattr(slots, f))
        if slots.race is None and slots.season is not None:      # a new season makes the cached race stale
            merged.race = None
        return merged
