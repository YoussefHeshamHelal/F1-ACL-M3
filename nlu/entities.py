"""Entity extraction (brief section 1.b).

Two steps:
  1. extract(message)       - find every driver, constructor, circuit, country, race name and season
                              in the text (no guessing: a name that fits several drivers keeps all
                              of them as candidates);
  2. resolve(...)           - for the chosen intent, turn the candidates into the values passed to
                              the Cypher template, merge them with the session's entity cache, and
                              return a clarifying question when a value is ambiguous or missing.

Entity types required by the brief: drivers, constructors, circuits, races (Grand Prix name + year)
and seasons or year ranges. Accepted forms: full name or surname, constructor short names and
compact aliases ("redbull", "mercedes amg"), circuit name or city.
"""
import re
from dataclasses import dataclass, field, replace
from typing import Optional

from nlu.gazetteer import ACRONYM_ONLY, CAPITALISED_ONLY, NEVER_ALONE, RACE_RENAMES, get_gazetteer
from nlu.text import fold, is_sentence_start, norm_phrase, tokenize

# Words that show a message is about Formula 1 even when it names no driver, team or circuit.
# Used by the out-of-scope decision, which must never rest on similarity alone (brief 1.a).
F1_VOCABULARY = {
    "f1", "formula 1", "formula one", "grand prix", "grands prix", "gp", "pole", "pole position",
    "podium", "podiums", "qualifying", "qualified", "qualify", "q1", "q2", "q3", "pit", "pit stop",
    "pit stops", "pitstop", "pitstops", "constructor", "constructors", "fia", "paddock", "grid", "lap",
    "laps", "drs", "tyre", "tyres", "tire", "tires", "sprint", "safety car", "circuit", "chequered flag",
    "teammate", "teammates", "team mate", "team mates", "championship", "drivers championship",
    "constructors championship",
}
PRONOUN_DRIVER = {"he", "him", "his", "himself"}
PRONOUN_TEAM = {"they", "them", "their", "theirs"}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "twenty": 20}
RACE_CENTRIC = {"race_result", "qualifying_grid", "pit_stops", "podium_prediction"}
DRIVER_CENTRIC = {"driver_performance", "podium_prediction", "race_result", "qualifying_grid"}
TEAM_CENTRIC = {"constructor_season_stats", "constructor_reliability"}

# Required slots per intent. "a|b" means at least one of them.
REQUIRED = {
    "driver_performance": ["driver"],
    "constructor_season_stats": ["constructor|season"],
    "constructor_reliability": ["season"],
    "head_to_head": ["driver", "driver2"],
    "race_result": ["race"],
    "circuit_facts": ["circuit|country"],
    "qualifying_grid": ["race|driver|season"],
    "pit_stops": ["race|season"],
    "season_history": ["season"],
    "podium_prediction": ["driver"],
    "out_of_scope": [],
}


# ==================================================================================================
# Data classes
# ==================================================================================================
@dataclass
class Mention:
    kind: str                 # driver | constructor | dual | circuit | country | race_name
    text: str                 # the words as written
    start: int                # first token index
    end: int                  # one past the last token index
    ids: list                 # candidates: driverIds / constructorIds / circuitIds / countries / race names
    alt_ids: list = field(default_factory=list)   # for 'dual': the driver candidates (ids = constructor)


@dataclass
class Season:
    start: int
    end: int
    kind: str                 # single | range | list | before | after | since | until | decade
    text: str
    years: list = field(default_factory=list)

    def label(self):
        if self.kind == "single":
            return str(self.start)
        if self.kind == "before":
            return f"before {self.end + 1}"
        if self.kind == "list":
            return " and ".join(str(y) for y in self.years)
        return f"{self.start}-{self.end}"

    def to_dict(self):
        return {"start": self.start, "end": self.end, "kind": self.kind, "label": self.label(),
                "years": self.years}


@dataclass
class Extraction:
    text: str
    tokens: list
    mentions: list
    season: Optional[Season]
    top_n: Optional[int]
    grid_position: Optional[int]
    quali_position: Optional[int]
    pronoun_driver: bool
    pronoun_team: bool
    f1_words: list
    masked: str

    def of_kind(self, *kinds):
        return [m for m in self.mentions if m.kind in kinds]

    @property
    def has_f1_entity(self):
        return any(m.kind in ("driver", "constructor", "dual", "circuit", "race_name") for m in self.mentions)

    @property
    def has_f1_signal(self):
        return self.has_f1_entity or bool(self.f1_words)


@dataclass
class Clarification:
    kind: str                 # ambiguous_driver | ambiguous_constructor | ambiguous_circuit | ambiguous_race
                              # | race_not_held | renamed_team | missing
    slot: str                 # the slot the answer fills
    question: str
    candidates: list = field(default_factory=list)   # [{"id": ..., "label": ...}]
    suggestion: Optional[dict] = None                # renamed_team: the suggested constructor


@dataclass
class Slots:
    driver: Optional[int] = None
    driver2: Optional[int] = None
    constructor: Optional[int] = None
    circuit: Optional[int] = None
    country: Optional[str] = None
    race: Optional[int] = None
    race_name: Optional[str] = None
    season: Optional[Season] = None
    top_n: Optional[int] = None
    grid_position: Optional[int] = None
    quali_position: Optional[int] = None
    notes: list = field(default_factory=list)

    ENTITY_FIELDS = ("driver", "driver2", "constructor", "circuit", "country", "race", "race_name", "season")

    def is_set(self, name):
        return getattr(self, name) is not None

    def display(self, gaz=None):
        """Human-readable entities (for the interface and the log)."""
        gaz = gaz or get_gazetteer()
        out = {}
        if self.driver is not None:
            out["driver"] = gaz.drivers[self.driver]["name"]
        if self.driver2 is not None:
            out["driver2"] = gaz.drivers[self.driver2]["name"]
        if self.constructor is not None:
            out["constructor"] = gaz.constructors[self.constructor]["name"]
        if self.circuit is not None:
            out["circuit"] = gaz.circuits[self.circuit]["name"]
        if self.country is not None:
            out["country"] = self.country
        if self.race is not None:
            out["race"] = gaz.race_label(self.race)
        elif self.race_name is not None:
            out["race_name"] = self.race_name
        if self.season is not None:
            out["season"] = self.season.label()
        for extra in ("top_n", "grid_position", "quali_position"):
            if getattr(self, extra) is not None:
                out[extra] = getattr(self, extra)
        return out

    def params(self):
        """Values for the Cypher templates (ids and plain numbers only)."""
        p = {k: getattr(self, k) for k in ("driver", "driver2", "constructor", "circuit", "country",
                                            "race", "race_name", "top_n")}
        if self.season is not None:
            p.update(season_start=self.season.start, season_end=self.season.end,
                     season_kind=self.season.kind)
        return p


# ==================================================================================================
# 1. Extraction
# ==================================================================================================
_YEAR = r"(19[5-9]\d|20[0-4]\d)"
_RANGE_PATTERNS = [
    (re.compile(rf"\b(?:between|from)\s+{_YEAR}\s*(?:and|to|until|till|through|-)\s*{_YEAR}\b"), "range"),
    (re.compile(rf"\b{_YEAR}\s*(?:-|to|until|till|through|thru)\s*{_YEAR}\b"), "range"),
]
_BOUND_PATTERNS = [
    (re.compile(rf"\b(?:before|prior to|earlier than)\s+{_YEAR}\b"), "before"),
    (re.compile(rf"\bafter\s+{_YEAR}\b"), "after"),
    (re.compile(rf"\bsince\s+{_YEAR}\b"), "since"),
    (re.compile(rf"\b(?:until|up to|up until)\s+{_YEAR}\b"), "until"),
]
_DECADE = re.compile(r"\b(19[5-9]|20[0-4])0'?s\b")
_SINGLE = re.compile(rf"\b{_YEAR}\b")
_TOP_N = re.compile(r"\btop\s*(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|twenty)\b")
_GRID_PATTERNS = [
    re.compile(r"\bstart(?:s|ing|ed)?\s+(?:from\s+|in\s+|on\s+)?(?:p|position\s*)?(\d{1,2})(?:st|nd|rd|th)?\b"),
    re.compile(r"\b(?:from|on)\s+(?:p|position\s*)(\d{1,2})\b"),
    re.compile(r"\bgrid\s+(?:slot|position)?\s*(\d{1,2})\b"),
]
_POLE_START = re.compile(r"\b(?:start(?:s|ing|ed)?\s+(?:from\s+|on\s+)?pole|from pole|on pole)\b")
_QUALI_POS = re.compile(r"\bqualif(?:ies|ied|ying|y)\s+(?:in\s+)?(?:p|position\s*)?(\d{1,2})(?:st|nd|rd|th)?\b")


def _parse_season(text, gaz):
    low = fold(text)
    for pattern, kind in _RANGE_PATTERNS:
        m = pattern.search(low)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            return Season(a, b, kind, m.group(0))
    m = _DECADE.search(low)
    if m:
        a = int(m.group(1)) * 10
        return Season(a, a + 9, "decade", m.group(0))
    for pattern, kind in _BOUND_PATTERNS:
        m = pattern.search(low)
        if m:
            y = int(m.group(1))
            bounds = {"before": (gaz.min_year, y - 1), "after": (y + 1, gaz.max_year),
                      "since": (y, gaz.max_year), "until": (gaz.min_year, y)}[kind]
            return Season(bounds[0], bounds[1], kind, m.group(0))
    years = sorted({int(y) for y in _SINGLE.findall(low)})
    if len(years) == 1:
        return Season(years[0], years[0], "single", str(years[0]))
    if len(years) > 1:
        return Season(years[0], years[-1], "list", " / ".join(map(str, years)), years=years)
    return None


def _number(value):
    return NUMBER_WORDS.get(value, None) if not value.isdigit() else int(value)


def _word_allowed(token_idx, tokens, text, phrase_len):
    """Apply the everyday-word rules to a one-word surname / constructor match."""
    if phrase_len != 1:
        return True
    token, raw, offset = tokens[token_idx]
    if token in NEVER_ALONE:
        return False
    if token in ACRONYM_ONLY:
        return raw.isupper()
    if token in CAPITALISED_ONLY:
        return raw[:1].isupper() and not is_sentence_start(text, offset)
    return True


def extract(text, gaz=None):
    gaz = gaz or get_gazetteer()
    tokens = tokenize(text)
    words = [t for t, _r, _o in tokens]
    mentions = []
    i = 0
    while i < len(words):
        matched = False
        for length in range(min(gaz.max_phrase_len, len(words) - i), 0, -1):
            entries = gaz.index.get(tuple(words[i:i + length]))
            if not entries:
                continue
            kinds = {}
            for kind, value in entries:
                kinds.setdefault(kind, []).append(value)
            allowed = _word_allowed(i, tokens, text, length)
            if not allowed:
                kinds.pop("surname", None)
                kinds.pop("constructor", None)
            mention = _make_mention(kinds, " ".join(r for _t, r, _o in tokens[i:i + length]), i, i + length)
            if mention is None:
                continue
            mentions.append(mention)
            i += length
            matched = True
            break
        if not matched:
            i += 1

    low = fold(text)
    season = _parse_season(text, gaz)
    top = _TOP_N.search(low)
    grid = None
    if _POLE_START.search(low):
        grid = 1
    else:
        for pattern in _GRID_PATTERNS:
            m = pattern.search(low)
            if m:
                grid = int(m.group(1))
                break
    quali = _QUALI_POS.search(low)
    norm_text = " " + " ".join(words) + " "
    f1_words = sorted(w for w in F1_VOCABULARY if f" {w} " in norm_text)
    ext = Extraction(
        text=text, tokens=tokens, mentions=mentions, season=season,
        top_n=_number(top.group(1)) if top else None, grid_position=grid,
        quali_position=int(quali.group(1)) if quali else None,
        pronoun_driver=any(w in PRONOUN_DRIVER for w in words),
        pronoun_team=any(w in PRONOUN_TEAM for w in words),
        f1_words=f1_words, masked="")
    ext.masked = mask(ext, gaz)
    return ext


def _make_mention(kinds, raw_text, start, end):
    if "race_name" in kinds:
        return Mention("race_name", raw_text, start, end, kinds["race_name"])
    if "driver" in kinds:                       # a full name (or nickname) always means the driver
        return Mention("driver", raw_text, start, end, kinds["driver"])
    if "constructor" in kinds and "surname" in kinds:
        return Mention("dual", raw_text, start, end, kinds["constructor"], alt_ids=kinds["surname"])
    if "constructor" in kinds:
        return Mention("constructor", raw_text, start, end, kinds["constructor"])
    if "surname" in kinds:
        return Mention("driver", raw_text, start, end, kinds["surname"])
    if "circuit" in kinds:
        return Mention("circuit", raw_text, start, end, kinds["circuit"])
    if "country" in kinds:
        return Mention("country", raw_text, start, end, kinds["country"])
    return None


def _dual_by_season(mention, season, gaz):
    """'team' or 'driver' when the season shows only one of them raced then, else None."""
    if season is None:
        return None
    years = set(range(season.start, season.end + 1))
    team_active = any(gaz.constructors[c]["seasons"] & years for c in mention.ids)
    driver_active = any(gaz.drivers[d]["seasons"] & years for d in mention.alt_ids)
    if team_active and not driver_active:
        return "team"
    if driver_active and not team_active:
        return "driver"
    return None


def mask(ext, gaz):
    """Replace recognised entities by their type ([DRIVER], [TEAM] ...) and years by [YEAR].

    Both classifiers see the masked text, so "podiums for Leclerc" and "podiums for Ferrari" differ
    only in [DRIVER] vs [TEAM] - the type of the entity, which is what decides the intent.
    """
    spans = {}
    for m in ext.mentions:
        if m.kind == "dual":
            label = "[DRIVER]" if _dual_by_season(m, ext.season, gaz) == "driver" else "[TEAM]"
        else:
            label = {"driver": "[DRIVER]", "constructor": "[TEAM]", "circuit": "[CIRCUIT]",
                     "country": "[COUNTRY]", "race_name": "[RACE]"}[m.kind]
        spans[m.start] = (m.end, label)
    out, i = [], 0
    words = [t for t, _r, _o in ext.tokens]
    while i < len(words):
        if i in spans:
            end, label = spans[i]
            out.append(label)
            i = end
            continue
        if _SINGLE.fullmatch(words[i]):
            out.append("[YEAR]")
        elif words[i] in PRONOUN_DRIVER:                  # "he", "his" stand for a driver
            out.append("[DRIVER]")
        else:
            out.append(words[i])
        i += 1
    return " ".join(out)


# ==================================================================================================
# 2. Resolution for an intent (+ entity cache merge + clarifications)
# ==================================================================================================
def _driver_order(ids, season, gaz):
    """Candidates for a clarifying question: drivers who raced in the asked season first, then latest."""
    years = set(range(season.start, season.end + 1)) if season else set()
    return sorted(ids, key=lambda d: (not (gaz.drivers[d]["seasons"] & years), -(gaz.drivers[d]["last"] or 0)))


def _driver_candidates(ids, season, gaz):
    return [{"id": d, "label": f"{gaz.drivers[d]['name']} ({gaz.years_label(gaz.drivers[d]['first'], gaz.drivers[d]['last'])})"}
            for d in _driver_order(ids, season, gaz)]


def _constructor_candidates(ids, season, gaz):
    years = set(range(season.start, season.end + 1)) if season else set()
    ordered = sorted(ids, key=lambda c: (not (gaz.constructors[c]["seasons"] & years), -(gaz.constructors[c]["last"] or 0)))
    return [{"id": c, "label": f"{gaz.constructors[c]['name']} ({gaz.years_label(gaz.constructors[c]['first'], gaz.constructors[c]['last'])})"}
            for c in ordered]


def _join_or(labels):
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " or " + labels[-1]


def _ambiguous(kind, slot, written, candidates):
    labels = [c["label"] for c in candidates]
    return Clarification(kind, slot, f'"{written}" matches more than one {slot.rstrip("2")}. Did you mean {_join_or(labels)}?',
                         candidates)


def resolve(ext, intent, cache=None, followup=False, forced=None, gaz=None):
    """Slots for `intent` from the extraction, the entity cache and any answered clarifications.

    cache    : Slots of the previous turn (the session's entity cache) or None.
    followup : True when the message did not name a new intent (it keeps the cached intent);
               then every cached slot is kept and only the slots the message names are replaced.
               Otherwise only *required* slots the message leaves out are taken from the cache.
    forced   : {slot: value} chosen by the user in answer to a clarifying question.
    Returns (Slots, Clarification or None).
    """
    gaz = gaz or get_gazetteer()
    forced = dict(forced or {})
    s = Slots(top_n=ext.top_n, grid_position=ext.grid_position, quali_position=ext.quali_position)
    s.season = forced.get("season", ext.season)

    # ---- drivers / teams named in the message ------------------------------------------------------
    driver_mentions, team_mentions = [], []
    n_plain_drivers = len(ext.of_kind("driver"))
    for m in ext.mentions:
        if m.kind == "driver":
            driver_mentions.append(m)
        elif m.kind == "constructor":
            team_mentions.append(m)
        elif m.kind == "dual":
            as_ = _dual_by_season(m, s.season, gaz)
            if as_ is None:
                if intent in TEAM_CENTRIC:
                    as_ = "team"
                elif intent in DRIVER_CENTRIC or (intent == "head_to_head" and n_plain_drivers < 2):
                    as_ = "driver"
                else:
                    as_ = "team"
            if as_ == "driver":
                driver_mentions.append(replace(m, kind="driver", ids=m.alt_ids))
                s.notes.append(f'"{m.text}" read as the driver (a team has the same name)')
            else:
                team_mentions.append(replace(m, kind="constructor"))
                s.notes.append(f'"{m.text}" read as the team (a driver has the same surname)')

    for slot, m in zip(("driver", "driver2"), driver_mentions[:2]):
        if slot in forced:
            setattr(s, slot, forced[slot])
        elif len(m.ids) == 1:
            setattr(s, slot, m.ids[0])
        else:
            return s, _ambiguous("ambiguous_driver", slot, m.text, _driver_candidates(m.ids, s.season, gaz))
    if team_mentions:
        m = team_mentions[0]
        if "constructor" in forced:
            s.constructor = forced["constructor"]
        elif len(m.ids) == 1:
            s.constructor = m.ids[0]
        else:
            return s, _ambiguous("ambiguous_constructor", "constructor", m.text,
                                 _constructor_candidates(m.ids, s.season, gaz))
    circuits = ext.of_kind("circuit")
    if circuits:
        m = circuits[0]
        if "circuit" in forced:
            s.circuit = forced["circuit"]
        elif len(m.ids) == 1:
            s.circuit = m.ids[0]
        else:
            cands = sorted(m.ids, key=lambda c: -(gaz.circuits[c]["last"] or 0))
            return s, _ambiguous("ambiguous_circuit", "circuit", m.text,
                                 [{"id": c, "label": f"{gaz.circuits[c]['name']} ({gaz.circuits[c]['location']})"} for c in cands])
    countries = ext.of_kind("country")
    if countries:
        s.country = countries[0].ids[0]
    races = ext.of_kind("race_name")
    race_names = races[0].ids if races else []
    if "race_name" in forced:
        race_names = [forced["race_name"]]
    if len(race_names) == 1:
        s.race_name = race_names[0]
    for key in ("driver", "driver2", "constructor", "circuit", "country"):   # answers to 'missing' questions
        if key in forced and getattr(s, key) is None:
            setattr(s, key, forced[key])

    # ---- pronouns refer to the cached driver / team ------------------------------------------------
    if cache is not None and ext.pronoun_driver and s.driver is None and cache.driver is not None:
        s.driver = cache.driver
        s.notes.append(f'"he/his" = {gaz.drivers[cache.driver]["name"]} (from the entity cache)')

    # ---- entity cache --------------------------------------------------------------------------------
    if cache is not None:
        if followup:
            s = _merge_followup(s, cache, ext, intent, gaz)
        else:
            s = _fill_required_from_cache(s, cache, intent, gaz)

    # ---- the race (Grand Prix + year), when the intent needs one -----------------------------------
    race_clar = _resolve_race(s, race_names, intent, forced, gaz)
    if race_clar is not None:
        return s, race_clar

    # ---- renamed teams (Milestone 1 lineage) --------------------------------------------------------
    if s.constructor is not None and s.season is not None and "constructor" not in forced:
        clar = _renamed_team(s, gaz)
        if clar is not None:
            return s, clar

    # ---- required slots ------------------------------------------------------------------------------
    for req in REQUIRED.get(intent, []):
        options = req.split("|")
        if not any(s.is_set(o) for o in options):
            return s, _missing(req, intent, s, race_names, gaz)
    return s, None


def _merge_followup(s, cache, ext, intent, gaz):
    """Follow-up: keep every cached slot, replace only the ones this message names."""
    merged = Slots(**{f: getattr(cache, f) for f in Slots.ENTITY_FIELDS})
    merged.top_n = s.top_n if s.top_n is not None else cache.top_n
    merged.grid_position, merged.quali_position = s.grid_position, s.quali_position
    merged.notes = list(s.notes)
    named = [f for f in Slots.ENTITY_FIELDS if getattr(s, f) is not None]
    if intent == "head_to_head" and s.driver is not None and s.driver2 is None and cache.driver2 is not None:
        merged.driver2 = s.driver                         # "What about Norris?" swaps the second driver
        named = [f for f in named if f != "driver"]
    for f in named:
        setattr(merged, f, getattr(s, f))
    if s.season is not None and s.race_name is None and cache.race is not None:
        merged.race = None                                # "And in 2020?" -> same Grand Prix, new year
        if merged.race_name is None:
            merged.race_name = gaz.races[gaz.races["raceId"] == cache.race]["name"].iloc[0]
    if s.race_name is not None or s.circuit is not None:
        merged.race = None
    kept = [f for f in Slots.ENTITY_FIELDS if f not in named and getattr(merged, f) is not None]
    if kept:
        merged.notes.append("follow-up: kept " + ", ".join(kept) + " from the entity cache")
    return merged


def _fill_required_from_cache(s, cache, intent, gaz):
    """New question: take only the *missing required* slots from the cache."""
    filled = []
    for req in REQUIRED.get(intent, []):
        options = req.split("|")
        if any(s.is_set(o) for o in options):
            continue
        if "race" in options and (s.race_name is not None or s.circuit is not None):
            continue        # the message names its own race (Grand Prix or circuit); it is resolved below
        for o in options:
            value = getattr(cache, o)
            if o == "race" and value is None and cache.race_name is not None:
                s.race_name = cache.race_name
                if s.season is None:
                    s.season = cache.season
                filled.append("race")
                break
            if value is not None:
                setattr(s, o, value)
                if o == "race":
                    s.race_name = cache.race_name
                filled.append(o)
                break
    if filled:
        s.notes.append("reused " + ", ".join(filled) + " from the entity cache")
    return s


def _resolve_race(s, race_names, intent, forced, gaz):
    if "race" in forced:
        s.race = forced["race"]
        return None
    if s.race is not None:
        return None
    single_year = s.season.start if s.season is not None and s.season.kind == "single" else None
    names = [s.race_name] if s.race_name else race_names
    if names and single_year is not None:
        candidates = gaz.races[gaz.races["name"].isin(names) & (gaz.races["year"] == single_year)]
        note = None
        if candidates.empty:
            for group in (g for g in RACE_RENAMES if set(names) & g):
                candidates = gaz.races[gaz.races["name"].isin(group) & (gaz.races["year"] == single_year)]
                if not candidates.empty:
                    note = (f"in {single_year} this race was called the {candidates.iloc[0]['name']}")
        if len(candidates) == 1:
            s.race = int(candidates.iloc[0]["raceId"])
            s.race_name = candidates.iloc[0]["name"]
            if note:
                s.notes.append(note)
            return None
        if len(candidates) > 1:
            return _race_choice(candidates, gaz, f"{single_year}")
        if intent in RACE_CENTRIC:
            held = sorted(gaz.races[gaz.races["name"].isin(names)]["year"].unique())
            return Clarification("race_not_held", "season",
                                 f"The knowledge graph has no {_join_or(names)} in {single_year}. "
                                 f"It was held in {_years_text(held)}. Which year do you mean?")
        return None
    if intent in RACE_CENTRIC and single_year is not None and (s.circuit is not None or s.country is not None):
        if s.circuit is not None:
            candidates = gaz.races_at_circuit(s.circuit, single_year)
            where = gaz.circuits[s.circuit]["name"]
        else:
            ids = [c for c, v in gaz.circuits.items() if v["country"] == s.country]
            candidates = gaz.races[gaz.races["circuitId"].isin(ids) & (gaz.races["year"] == single_year)]
            where = s.country
        if len(candidates) == 1:
            s.race = int(candidates.iloc[0]["raceId"])
            s.race_name = candidates.iloc[0]["name"]
            s.notes.append(f"race found from {where} + {single_year}")
            return None
        if len(candidates) > 1:
            return _race_choice(candidates, gaz, f"{where} in {single_year}")
        return Clarification("race_not_held", "season",
                             f"The knowledge graph has no race at {where} in {single_year}. Which race do you mean?")
    return None


def _race_choice(candidates, gaz, where):
    cands = [{"id": int(r.raceId), "label": f"{int(r.year)} {r.name}"} for r in candidates.itertuples()]
    return Clarification("ambiguous_race", "race",
                         f"There was more than one race at {where}: {_join_or([c['label'] for c in cands])}. Which one?",
                         cands)


def _years_text(years):
    years = [int(y) for y in years]
    if not years:
        return "no season in the data"
    if len(years) <= 6:
        return ", ".join(map(str, years))
    return f"{len(years)} seasons between {years[0]} and {years[-1]} (most recently {', '.join(map(str, years[-3:]))})"


def _renamed_team(s, gaz):
    years = set(range(s.season.start, s.season.end + 1))
    con = gaz.constructors[s.constructor]
    if con["seasons"] & years:
        return None
    lineages = {gaz.lineage(s.constructor, y) for y in con["seasons"]} - {None}
    for lineage in lineages:
        for cid, _y0, _y1 in gaz.lineage_members(lineage):
            if cid != s.constructor and gaz.constructors[cid]["seasons"] & years:
                other = gaz.constructors[cid]
                return Clarification(
                    "renamed_team", "constructor",
                    f"{con['name']} raced in {gaz.years_label(con['first'], con['last'])}, so the knowledge graph "
                    f"has no {con['name']} results in {s.season.label()}. In {s.season.label()} the same team raced "
                    f"as {other['name']}. Use {other['name']} instead? (yes / no)",
                    candidates=[{"id": cid, "label": other["name"]}, {"id": s.constructor, "label": con["name"]}],
                    suggestion={"id": cid, "label": other["name"]})
    return None


def _missing(req, intent, s, race_names, gaz):
    data = f"The data covers {gaz.min_year}-{gaz.max_year}."
    if req == "driver":
        return Clarification("missing", "driver", "Which driver do you mean?")
    if req == "driver2":
        who = gaz.drivers[s.driver]["name"] if s.driver is not None else "that driver"
        return Clarification("missing", "driver2", f"Which driver should I compare {who} with?")
    if req == "race":
        if race_names:
            held = sorted(gaz.races[gaz.races["name"].isin(race_names)]["year"].unique())
            return Clarification("missing", "season", f"Which year's {_join_or(race_names)}? It was held in {_years_text(held)}.")
        if s.circuit is not None:
            return Clarification("missing", "season", f"Which year at {gaz.circuits[s.circuit]['name']}?")
        return Clarification("missing", "race", "Which race do you mean? Please give the Grand Prix and the year "
                                                "(for example, the 2021 Italian Grand Prix).")
    if req == "season":
        return Clarification("missing", "season", f"Which season or range of seasons? {data}")
    if req == "constructor|season":
        return Clarification("missing", "constructor|season", f"Which team, or which season? {data}")
    if req == "circuit|country":
        return Clarification("missing", "circuit", "Which circuit (or country) do you mean?")
    if req == "race|driver|season":
        return Clarification("missing", "race|driver|season",
                             "Which race (Grand Prix and year), which driver or which season do you mean?")
    if req == "race|season":
        return Clarification("missing", "race|season", "Which race or season? Pit-stop data starts in 2011.")
    return Clarification("missing", req, "Could you give a bit more detail?")


# ==================================================================================================
# 3. Answers to clarifying questions
# ==================================================================================================
_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
             "fifth": 4, "5th": 4, "last": -1, "latter": -1, "former": 0}
_YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "please", "correct", "right"}
_NO = {"no", "n", "nope", "nah"}


def resolve_reply(reply, clarification, gaz=None):
    """{slot: value} chosen by the user's reply to a clarifying question, or None if it is not an answer."""
    gaz = gaz or get_gazetteer()
    words = [t for t, _r, _o in tokenize(reply)]
    ext = extract(reply, gaz)
    if clarification.kind == "renamed_team":
        if set(words) & _YES:
            return {"constructor": clarification.suggestion["id"]}
        if set(words) & _NO:
            return {"constructor": clarification.candidates[-1]["id"]}
    if clarification.candidates:
        slot = clarification.slot
        if len(words) <= 3:
            for w in words:
                if w in _ORDINALS and len(clarification.candidates) >= 2:
                    return {slot: clarification.candidates[_ORDINALS[w]]["id"]}
                if w.isdigit() and 1 <= int(w) <= len(clarification.candidates) and len(w) <= 2:
                    return {slot: clarification.candidates[int(w) - 1]["id"]}
        hits = []
        for c in clarification.candidates:
            label_words = set(norm_phrase(c["label"]).split())
            if words and set(words) <= label_words | {"the", "one", "i", "mean", "meant", "please"}:
                hits.append(c["id"])
        if len(hits) == 1:
            return {slot: hits[0]}
        ids = {c["id"] for c in clarification.candidates}
        for m in ext.mentions:
            pool = m.alt_ids if m.kind == "dual" else m.ids
            common = [i for i in pool if i in ids]
            if len(common) == 1:
                return {slot: common[0]}
        return None
    # a missing value: read it from the reply
    wanted = clarification.slot.split("|")
    out = {}
    if "season" in wanted and ext.season is not None:
        out["season"] = ext.season
    drivers = [m for m in ext.mentions if m.kind in ("driver", "dual")]
    if ("driver" in wanted or "driver2" in wanted) and drivers:
        m = drivers[0]
        pool = m.alt_ids if m.kind == "dual" else m.ids
        if len(pool) == 1:
            out["driver2" if "driver2" in wanted else "driver"] = pool[0]
    if "constructor" in wanted:
        teams = [m for m in ext.mentions if m.kind in ("constructor", "dual") and len(m.ids) == 1]
        if teams:
            out["constructor"] = teams[0].ids[0]
    if "circuit" in wanted:
        circuits = [m for m in ext.mentions if m.kind == "circuit" and len(m.ids) == 1]
        countries = ext.of_kind("country")
        if circuits:
            out["circuit"] = circuits[0].ids[0]
        elif countries:
            out["country"] = countries[0].ids[0]
    if "race" in wanted:
        races = ext.of_kind("race_name")
        if races and len(races[0].ids) == 1:
            out["race_name"] = races[0].ids[0]
        if ext.season is not None:
            out["season"] = ext.season
        circuits = [m for m in ext.mentions if m.kind == "circuit" and len(m.ids) == 1]
        if circuits:
            out["circuit"] = circuits[0].ids[0]
    return out or None
