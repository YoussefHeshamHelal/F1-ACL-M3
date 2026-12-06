"""Pieces shared by both intent classifiers, so the comparison isolates the classification method.

  * follow-up detection - a message that names no new intent keeps the cached intent (brief 1.a);
  * the out-of-scope domain check - whether the message is about Formula 1 at all, and whether it
    asks about an F1 topic the knowledge graph does not contain. Out of scope is therefore never
    decided by similarity alone (brief 1.a).
"""
import re
from dataclasses import dataclass, field
from typing import Optional

# F1 topics the Milestone 2 graph does not contain (no node or property holds them).
UNSUPPORTED_TOPIC = re.compile(
    r"\b(tyres?|tires?|compounds?|weather|rain(ing|y)?|temperature|salar(y|ies)|earns?|earning|paid|wages?|"
    r"contracts?|net worth|lap times? on lap|on lap \d+|lap \d+|sprints?|team principal|team boss|ceo|"
    r"engineers?|engine suppliers?|what engine|which engine|engine (does|do|did) \S+ use|power units? (does|do)|"
    r"horsepower|top speed|sponsors?|livery|liveries|helmets?|tickets?|broadcast|tv|television|"
    r"penalty points|safety cars?|drs|regulations?|rules?|how does \S+ work|explain|girlfriend|wife|"
    r"instagram|social media|merchandise|fans?)\b")

FOLLOWUP_CUE = re.compile(r"^(and|what about|how about|what of|same for|same question for|now for|ok and|"
                          r"then|also|and what about|and for|and in|what if)\b")
FILLER = {"and", "what", "about", "how", "in", "for", "the", "of", "then", "also", "now", "ok", "same",
          "question", "season", "year", "race", "edition", "one", "a", "at", "with", "instead", "please",
          "if", "?"}


@dataclass
class IntentResult:
    label: str                        # an intent label or "ask_rephrase"
    followup: bool = False            # True: the cached intent was kept
    method: str = ""
    best: Optional[str] = None        # the classifier's raw top intent (before the decision rules)
    score: Optional[float] = None
    margin: Optional[float] = None
    scores: dict = field(default_factory=dict)
    reason: str = ""


def is_followup(ext, cached_intent, strict=False):
    """A short message that adds or replaces entities but names no intent of its own.

    strict=True : only entities, years and filler words ("And in 2020?", "What about Norris?").
    strict=False: also a short message opening with a follow-up cue ("and", "what about" ...).
    """
    if not cached_intent or cached_intent == "out_of_scope":
        return False
    words = ext.masked.split()
    if not words or len(words) > 8:
        return False
    content = [w for w in words if not w.startswith("[") and w not in FILLER]
    if not content:
        return True
    return (not strict) and bool(FOLLOWUP_CUE.match(ext.masked))


def unsupported_topic(ext):
    return bool(UNSUPPORTED_TOPIC.search(ext.masked))


def domain_says_out_of_scope(ext):
    """Evidence, independent of any similarity score, that the graph cannot answer the message."""
    return (not ext.has_f1_signal) or unsupported_topic(ext)
