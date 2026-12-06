"""Rule-based intent classifier (brief 1.a): keyword and paraphrase patterns.

It reads the *masked* message (entities replaced by [DRIVER], [TEAM], [CIRCUIT], [COUNTRY], [RACE],
years by [YEAR]) together with which entity types were found. Each intent has groups of
paraphrase patterns ("won|victories|came first|winner" all mean a win); an intent scores when
its patterns match and the entities it needs are present. The highest score wins; ties go to the
more specific intent (order of PRIORITY). If nothing scores, the message is a follow-up (keeps the
cached intent), out of scope (the domain check says the graph cannot answer it) or the user is
asked to rephrase.
"""
import re

from nlu.common import IntentResult, domain_says_out_of_scope, is_followup, unsupported_topic
from nlu.intents import REPHRASE


def _rx(*alternatives):
    return re.compile(r"\b(" + "|".join(alternatives) + r")\b")


# ---- paraphrase groups -------------------------------------------------------------------------------
WIN = _rx(r"won", r"wins?", r"winning", r"victor(y|ies)", r"first place", r"came first", r"winners?",
          r"triumphs?", r"took the chequered flag")
POINTS = _rx(r"points?", r"scored?", r"collect(ed)?", r"tally")
PODIUM = _rx(r"podiums?", r"top (3|three)", r"top-three", r"rostrum")
ONE_TWO = _rx(r"one two", r"1 2", r"one-two", r"double podium", r"one two finishes")
BEST = _rx(r"best (result|finish|position)", r"highest (finish|place)", r"worst (result|finish)")
RETIRE = _rx(r"retire[sd]?", r"retirements?", r"dnfs?", r"did not finish", r"didn't finish", r"failed to finish")
DRIVER_STAT = _rx(r"average (finish|finishing|position)", r"mean (finish|position)", r"finishing position",
                  r"races?", r"starts?", r"entries", r"career", r"all time", r"ever", r"in total", r"total",
                  r"record", r"how often", r"stats?", r"statistics", r"results?", r"count", r"number of",
                  r"how many times")
RELIABLE = _rx(r"reliab(le|ility)", r"dependab(le|ility)", r"classified finish(es)?", r"finish(ed)? races",
               r"finish rate", r"break(s)? down", r"broke down", r"breakdowns?", r"mechanical", r"failures?",
               r"(fewest|most|least) retirements", r"retirement rate", r"often (they|it) finished",
               r"how often .* finished", r"finishing rate", r"share .* finish", r"percentage .* finish")
H2H = _rx(r"vs", r"versus", r"compare[ds]?", r"comparison", r"head to head", r"head-to-head",
          r"ahead more often", r"in front more often", r"beat", r"beaten", r"team ?mates?", r"stronger",
          r"better", r"against", r"came out on top", r"outperform(ed)?", r"outscored", r"shared races")
RACE_EVENT = _rx(r"who won", r"winner", r"won the", r"podium", r"stood on", r"top \d+", r"top (three|five|ten)",
                 r"finishers?", r"results?", r"retired from", r"came first", r"fastest lap", r"classified",
                 r"finish(ed)? in", r"finish(ed)? the", r"end(ed)? the", r"what position", r"where did",
                 r"standing order", r"order", r"win", r"wins")
CIRCUIT_Q = _rx(r"where is", r"located", r"location", r"which country", r"what country", r"in which country",
                r"how many (grands prix|races|times|grand prix)", r"hosted", r"hosts?", r"held", r"first (race|grand prix)",
                r"last (race|grand prix)", r"circuits", r"tracks", r"venues?", r"most (wins|times|victories)",
                r"won the most", r"won most", r"most successful", r"lap record")
QUALI = _rx(r"poles?", r"pole positions?", r"qualif\w*", r"q[123]", r"grid", r"starting (position|slot)",
            r"started from", r"start(ed)? on", r"gained", r"made up", r"positions? (gained|lost)",
            r"places? (gained|lost)", r"lost (places|positions)", r"from the grid", r"front row")
PIT = _rx(r"pit", r"pits", r"pitted", r"pit ?stops?", r"pitstops?", r"stops?", r"pit work", r"pit crew",
          r"tyre change", r"boxed")
SEASON_Q = _rx(r"champions?", r"championship", r"titles?", r"standings?", r"leader", r"led", r"led the",
               r"how many drivers", r"how many (races|rounds|grands prix|grand prix)", r"calendar", r"rounds",
               r"changed teams", r"switched teams", r"moved teams", r"swapped teams", r"switch(ed)? teams?",
               r"change(d)? teams?", r"switched", r"most races", r"most wins", r"won the most races",
               r"most (grand prix )?points", r"most victories", r"season leader", r"drivers? (in|raced)")
PREDICT = re.compile(r"\b(predict\w*|forecast\w*|chances?|likel(y|ihood)|probabilit\w*|odds|expect\w*|"
                     r"estimate\w*|podium model|run the model|model for|projection)\b|"
                     r"\b(will|could|would|can|might)\b.*\b(podium|top (3|three)|finish (on|in) the (podium|top))\b")
TEAM_WORD = _rx(r"teams?", r"constructors?", r"cars?", r"outfit", r"squad", r"manufacturers?")
TEAM_SUBJECT = re.compile(r"\b(which|what) (team|constructor|manufacturer)s?\b|\bteams? (won|scored|took|had|got)\b")

PRIORITY = ["podium_prediction", "pit_stops", "qualifying_grid", "head_to_head", "race_result",
            "constructor_reliability", "constructor_season_stats", "driver_performance", "circuit_facts",
            "season_history"]


class RuleClassifier:
    name = "rule-based"

    def classify(self, ext, cached_intent=None):
        text = ext.masked
        n_drivers = text.count("[DRIVER]")
        n_teams = text.count("[TEAM]")
        has_team = n_teams > 0 or bool(TEAM_WORD.search(text))
        has_place = "[CIRCUIT]" in text or "[COUNTRY]" in text
        single_year = ext.season is not None and ext.season.kind == "single"
        race_ctx = "[RACE]" in text or (has_place and single_year)

        if unsupported_topic(ext):
            return IntentResult("out_of_scope", method=self.name, best="out_of_scope",
                                reason="asks about an F1 topic the knowledge graph does not contain")

        s = dict.fromkeys(PRIORITY, 0)
        if PREDICT.search(text) and (n_drivers or "podium" in text):
            s["podium_prediction"] += 6
        if PIT.search(text):
            s["pit_stops"] += 5
        if QUALI.search(text):
            s["qualifying_grid"] += 5
        if n_drivers >= 2:
            s["head_to_head"] += 3
            if H2H.search(text) or " or " in f" {text} " or " and " in f" {text} ":
                s["head_to_head"] += 3
        elif n_drivers == 1 and H2H.search(text) and re.search(r"\b(team ?mates?|vs|versus|head to head)\b", text):
            s["head_to_head"] += 3
        if race_ctx and RACE_EVENT.search(text):
            s["race_result"] += 4 + (1 if n_drivers else 0)
        if RELIABLE.search(text) and (has_team or not n_drivers):
            s["constructor_reliability"] += 4 + (1 if has_team else 0)
        if has_team and (WIN.search(text) or POINTS.search(text) or PODIUM.search(text) or ONE_TWO.search(text)
                         or BEST.search(text)):
            s["constructor_season_stats"] += 4 + (1 if n_teams else 0)
        if n_drivers and (WIN.search(text) or POINTS.search(text) or PODIUM.search(text) or RETIRE.search(text)
                          or BEST.search(text) or DRIVER_STAT.search(text)):
            s["driver_performance"] += 4 + (1 if has_place else 0)
        if (has_place or re.search(r"\b(circuits?|tracks?|venues?)\b", text)) and CIRCUIT_Q.search(text) and not n_drivers:
            s["circuit_facts"] += 4
        if ext.season is not None and SEASON_Q.search(text) and not n_drivers:
            s["season_history"] += 4 - (3 if (n_teams or TEAM_SUBJECT.search(text)) else 0)
        if n_teams and not n_drivers and not race_ctx:
            s["race_result"] -= 2

        best = max(PRIORITY, key=lambda k: (s[k], -PRIORITY.index(k)))
        if s[best] > 0:
            return IntentResult(best, method=self.name, best=best, score=float(s[best]),
                                scores={k: v for k, v in s.items() if v > 0}, reason="pattern match")
        if is_followup(ext, cached_intent):
            return IntentResult(cached_intent, followup=True, method=self.name, best=None,
                                reason="no new intent named: follow-up keeps the cached intent")
        if domain_says_out_of_scope(ext):
            return IntentResult("out_of_scope", method=self.name, best=None,
                                reason="no question pattern and nothing about Formula 1")
        return IntentResult(REPHRASE, method=self.name, best=None,
                            reason="about F1 but matches no question type")
