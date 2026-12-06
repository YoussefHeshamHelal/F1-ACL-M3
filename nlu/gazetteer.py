"""Lookup lists (gazetteers) of drivers, constructors, circuits, countries and race names.

Everything is built from the same CSV files the Milestone 2 knowledge graph was built from
(data/*.csv), so every name the assistant recognises maps to a node id that exists in the graph:
Driver.driverId, Constructor.constructorId, Circuit.circuitId and Race.raceId.

Decisions carried over from Milestone 1 (f1-acl.ipynb):
  * COUNTRY_FIX ("United States" -> "USA") and the nationality -> country map (section 2.11),
    used here to accept "German GP" and "Germany GP" alike;
  * LINEAGE_RULES (section 2.10): which constructor names are the same team under a new name,
    used only to *explain* a renamed team to the user (the graph keeps one node per name).
"""
import functools
import html
from collections import defaultdict
from pathlib import Path

import pandas as pd

from nlu.text import norm_phrase

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MISSING = ["\\N"]

# --------------------------------------------------------------------------------------------------
# Milestone 1 decisions (copied verbatim from f1-acl.ipynb)
# --------------------------------------------------------------------------------------------------
COUNTRY_FIX = {"United States": "USA"}

NAT_TO_COUNTRY = {
    'American': 'USA', 'American-Italian': 'USA', 'Argentine': 'Argentina', 'Argentine-Italian': 'Argentina',
    'Argentinian': 'Argentina', 'Australian': 'Australia', 'Austrian': 'Austria', 'Belgian': 'Belgium',
    'Brazilian': 'Brazil', 'British': 'UK', 'Canadian': 'Canada', 'Chilean': 'Chile', 'Chinese': 'China',
    'Colombian': 'Colombia', 'Czech': 'Czech Republic', 'Danish': 'Denmark', 'Dutch': 'Netherlands',
    'East German': 'Germany', 'Finnish': 'Finland', 'French': 'France', 'German': 'Germany', 'Hungarian': 'Hungary',
    'Indian': 'India', 'Indonesian': 'Indonesia', 'Irish': 'Ireland', 'Italian': 'Italy', 'Japanese': 'Japan',
    'Liechtensteiner': 'Liechtenstein', 'Malaysian': 'Malaysia', 'Mexican': 'Mexico', 'Monegasque': 'Monaco',
    'New Zealander': 'New Zealand', 'Polish': 'Poland', 'Portuguese': 'Portugal', 'Rhodesian': 'Rhodesia',
    'Russian': 'Russia', 'South African': 'South Africa', 'Spanish': 'Spain', 'Swedish': 'Sweden',
    'Swiss': 'Switzerland', 'Thai': 'Thailand', 'Uruguayan': 'Uruguay', 'Venezuelan': 'Venezuela'}

LINEAGE_RULES = [   # (constructorRef, first season, last season, lineage)
    ('toleman', 1981, 1985, 'enstone'), ('benetton', 1986, 2001, 'enstone'), ('renault', 2002, 2011, 'enstone'),
    ('lotus_f1', 2012, 2015, 'enstone'), ('renault', 2016, 2020, 'enstone'), ('alpine', 2021, 2024, 'enstone'),
    ('jordan', 1991, 2005, 'silverstone'), ('mf1', 2006, 2006, 'silverstone'), ('spyker_mf1', 2006, 2006, 'silverstone'),
    ('spyker', 2007, 2007, 'silverstone'), ('force_india', 2008, 2018, 'silverstone'),
    ('racing_point', 2019, 2020, 'silverstone'), ('aston_martin', 2021, 2024, 'silverstone'),
    ('stewart', 1997, 1999, 'milton_keynes'), ('jaguar', 2000, 2004, 'milton_keynes'), ('red_bull', 2005, 2024, 'milton_keynes'),
    ('minardi', 1985, 2005, 'faenza'), ('toro_rosso', 2006, 2019, 'faenza'), ('alphatauri', 2020, 2023, 'faenza'),
    ('rb', 2024, 2024, 'faenza'),
    ('sauber', 1993, 2005, 'hinwil'), ('bmw_sauber', 2006, 2009, 'hinwil'), ('sauber', 2010, 2024, 'hinwil'),
    ('alfa', 2019, 2023, 'hinwil'),
    ('bar', 1999, 2005, 'brackley'), ('honda', 2006, 2008, 'brackley'), ('brawn', 2009, 2009, 'brackley'),
    ('mercedes', 2010, 2024, 'brackley'),
    ('virgin', 2010, 2011, 'banbury'), ('marussia', 2012, 2015, 'banbury'), ('manor', 2015, 2016, 'banbury'),
    ('lotus_racing', 2010, 2011, 'hingham'), ('caterham', 2012, 2014, 'hingham'),
    ('arrows', 1978, 2002, 'arrows'), ('footwork', 1991, 1996, 'arrows'),
    ('ligier', 1976, 1996, 'ligier_prost'), ('prost', 1997, 2001, 'ligier_prost'),
    ('march', 1970, 1992, 'march'), ('leyton', 1990, 1991, 'march'),
]

# --------------------------------------------------------------------------------------------------
# Milestone 3 lookup rules
# --------------------------------------------------------------------------------------------------
# Surnames that are everyday English words or common forenames: a surname alone never names a
# driver ("driver", "speed", "may", "george" ...); the full name does ("Scott Speed").
NEVER_ALONE = {
    "driver", "speed", "said", "may", "pace", "force", "stuck", "south", "mass", "lovely", "grim", "palm",
    "ruby", "cross", "craft", "ball", "gamble", "sharp", "love", "green", "brown", "rose", "ward", "holland",
    "george", "lewis", "james", "jean", "oliver", "owen", "scott", "martin", "gene", "lucas", "duncan",
    "bernard", "gerard", "duke",
}
# Constructor acronyms that are also words ("era", "bar"): they count only when written in capitals.
ACRONYM_ONLY = {"re", "era", "bar", "ags"}
# Names that are also ordinary words: they count only when written with a capital letter in the
# middle of a sentence ("Hunt", "Hill", "March", "Shadow"), never in lower case.
CAPITALISED_ONLY = {
    "abate", "aston", "barber", "bell", "binder", "button", "cannon", "carter", "courage", "crook", "drake",
    "emery", "fisher", "fitch", "fry", "gaze", "hall", "hart", "hill", "hunt", "lees", "lunger", "marsh",
    "monarch", "moss", "pease", "piper", "prophet", "reed", "tingle", "trimmer", "turner", "walker",
    "shelly", "berg", "linden", "quester", "whitehead",
    # constructor names that are ordinary words
    "jordan", "jaguar", "brawn", "pacific", "march", "onyx", "life", "rial", "ram", "spirit",
    "ensign", "shadow", "wolf", "maki", "trojan", "token", "cooper", "eagle", "scarab", "elder", "pawl",
    "veritas", "virgin", "lotus",
}

DRIVER_NICKNAMES = {"checo": "Sergio Pérez", "kimi": "Kimi Räikkönen", "lando": "Lando Norris",
                    "seb": "Sebastian Vettel", "nico hulk": "Nico Hülkenberg"}

CONSTRUCTOR_ALIASES = {
    "redbull": "Red Bull", "red bull racing": "Red Bull", "rbr": "Red Bull", "oracle red bull": "Red Bull",
    "mercedes amg": "Mercedes", "merc": "Mercedes", "mercedes amg petronas": "Mercedes", "amg": "Mercedes",
    "scuderia ferrari": "Ferrari", "alpine": "Alpine F1 Team", "haas": "Haas F1 Team",
    "rb": "RB F1 Team", "vcarb": "RB F1 Team", "visa cash app rb": "RB F1 Team", "racing bulls": "RB F1 Team",
    "alpha tauri": "AlphaTauri", "tororosso": "Toro Rosso", "str": "Toro Rosso",
    "kick sauber": "Sauber", "alfa": "Alfa Romeo", "manor": "Manor Marussia",
    "aston martin aramco": "Aston Martin", "williams racing": "Williams",
}
# Names that fit several constructor nodes: the user is asked which one is meant.
CONSTRUCTOR_AMBIGUOUS = {"lotus": ["Team Lotus", "Lotus", "Lotus F1"]}

COUNTRY_ALIASES = {
    "united states": "USA", "america": "USA", "usa": "USA", "united states of america": "USA",
    "uk": "UK", "united kingdom": "UK", "britain": "UK", "great britain": "UK", "england": "UK",
    "uae": "UAE", "united arab emirates": "UAE", "emirates": "UAE",
    "korea": "Korea", "south korea": "Korea", "the netherlands": "Netherlands",
}
EXTRA_ADJECTIVES = {"Turkish": "Turkey", "Saudi Arabian": "Saudi Arabia", "Moroccan": "Morocco",
                    "Korean": "Korea"}

CIRCUIT_ALIASES = {
    "cota": "americas", "austin": "americas", "interlagos": "interlagos", "jose carlos pace": "interlagos",
    "sao paulo": "interlagos", "yas marina": "yas_marina", "yas island": "yas_marina", "monaco": "monaco",
    "monte carlo": "monaco", "spa": "spa", "spa francorchamps": "spa", "losail": "losail", "lusail": "losail",
    "hermanos rodriguez": "rodriguez", "mexico city": "rodriguez", "catalunya": "catalunya",
    "montmelo": "catalunya", "albert park": "albert_park", "melbourne": "albert_park",
    "gilles villeneuve circuit": "villeneuve", "montreal": "villeneuve", "marina bay": "marina_bay",
    "singapore": "marina_bay", "red bull ring": "red_bull_ring", "spielberg": "red_bull_ring",
    "sakhir": "bahrain", "zandvoort": "zandvoort", "baku": "baku", "jeddah": "jeddah", "imola": "imola",
    "paul ricard": "ricard", "le castellet": "ricard", "portimao": "portimao", "algarve": "portimao",
    "nurburgring": "nurburgring", "hockenheim": "hockenheimring", "suzuka": "suzuka", "sepang": "sepang",
    "shanghai": "shanghai", "istanbul park": "istanbul", "sochi": "sochi", "mugello": "mugello",
    "hungaroring": "hungaroring", "budapest": "hungaroring", "silverstone": "silverstone", "monza": "monza",
    "las vegas strip": "vegas", "miami": "miami",
}
CIRCUIT_GENERIC_WORDS = {"circuit", "circuito", "international", "internazionale", "autodromo", "autodrome",
                         "grand", "prix", "street", "de", "del", "della", "di", "do", "du", "des", "la", "le",
                         "the", "of"}

RACE_NAME_ALIASES = {
    "us grand prix": ["United States Grand Prix"], "usa grand prix": ["United States Grand Prix"],
    "american grand prix": ["United States Grand Prix"], "saudi grand prix": ["Saudi Arabian Grand Prix"],
    "vegas grand prix": ["Las Vegas Grand Prix"], "uk grand prix": ["British Grand Prix"],
    "great britain grand prix": ["British Grand Prix"], "britain grand prix": ["British Grand Prix"],
    "holland grand prix": ["Dutch Grand Prix"], "imola grand prix": ["San Marino Grand Prix", "Emilia Romagna Grand Prix"],
    "indy 500": ["Indianapolis 500"],
}
# Races that changed name but stayed at the same event (only these are mapped across years).
RACE_RENAMES = [{"Brazilian Grand Prix", "São Paulo Grand Prix"}, {"Mexican Grand Prix", "Mexico City Grand Prix"}]


def _clean(value):
    return html.unescape(str(value))


class Gazetteer:
    """All lookup tables plus a phrase index used by the entity extractor."""

    def __init__(self, data_dir=DATA_DIR):
        data_dir = Path(data_dir)
        read = lambda name: pd.read_csv(data_dir / name, na_values=MISSING, keep_default_na=False)
        drivers, constructors = read("drivers.csv"), read("constructors.csv")
        circuits, races, results = read("circuits.csv"), read("races.csv"), read("results.csv")

        races["date"] = pd.to_datetime(races["date"])
        self.min_year, self.max_year = int(races["year"].min()), int(races["year"].max())
        res = results.merge(races[["raceId", "year"]], on="raceId")
        drv_years = res.groupby("driverId")["year"].agg(["min", "max"])
        con_years = res.groupby("constructorId")["year"].agg(["min", "max"])
        con_season_sets = res.groupby("constructorId")["year"].apply(lambda s: set(s.astype(int)))
        drv_season_sets = res.groupby("driverId")["year"].apply(lambda s: set(s.astype(int)))
        cir_years = races.groupby("circuitId")["year"].agg(["min", "max"])

        self.drivers = {}
        for r in drivers.itertuples():
            first, last = (int(drv_years.loc[r.driverId, "min"]), int(drv_years.loc[r.driverId, "max"])) \
                if r.driverId in drv_years.index else (None, None)
            self.drivers[int(r.driverId)] = {
                "id": int(r.driverId), "name": f"{_clean(r.forename)} {_clean(r.surname)}",
                "surname": _clean(r.surname), "first": first, "last": last,
                "seasons": drv_season_sets.get(r.driverId, set())}
        self.constructors = {}
        for r in constructors.itertuples():
            first, last = (int(con_years.loc[r.constructorId, "min"]), int(con_years.loc[r.constructorId, "max"])) \
                if r.constructorId in con_years.index else (None, None)
            self.constructors[int(r.constructorId)] = {
                "id": int(r.constructorId), "name": _clean(r.name), "ref": r.constructorRef,
                "first": first, "last": last, "seasons": con_season_sets.get(r.constructorId, set())}
        self.circuits = {}
        for r in circuits.itertuples():
            first, last = (int(cir_years.loc[r.circuitId, "min"]), int(cir_years.loc[r.circuitId, "max"])) \
                if r.circuitId in cir_years.index else (None, None)
            country = COUNTRY_FIX.get(_clean(r.country), _clean(r.country))
            self.circuits[int(r.circuitId)] = {
                "id": int(r.circuitId), "name": _clean(r.name), "location": _clean(r.location),
                "country": country, "ref": r.circuitRef, "first": first, "last": last}
        self.races = races[["raceId", "year", "round", "name", "date", "circuitId"]].copy()
        self.races["name"] = self.races["name"].map(_clean)
        self.race_names = sorted(self.races["name"].unique())
        self.countries = sorted({c["country"] for c in self.circuits.values()})

        self.driver_by_name = {norm_phrase(d["name"]): i for i, d in self.drivers.items()}
        self.constructor_by_name = {norm_phrase(c["name"]): i for i, c in self.constructors.items()}
        self.circuit_by_ref = {c["ref"]: i for i, c in self.circuits.items()}
        self.index = self._build_index()
        self.max_phrase_len = max(len(p) for p in self.index)

    # ---------------------------------------------------------------- phrase index
    def _build_index(self):
        index = defaultdict(list)

        def add(phrase, kind, value):
            key = tuple(norm_phrase(phrase).split())
            if key and (kind, value) not in index[key]:
                index[key].append((kind, value))

        for i, d in self.drivers.items():
            add(d["name"], "driver", i)
            add(d["surname"], "surname", i)
        for nick, full in DRIVER_NICKNAMES.items():
            add(nick, "driver", self.driver_by_name[norm_phrase(full)])

        for i, c in self.constructors.items():
            if norm_phrase(c["name"]) not in CONSTRUCTOR_AMBIGUOUS:
                add(c["name"], "constructor", i)
        for alias, name in CONSTRUCTOR_ALIASES.items():
            add(alias, "constructor", self.constructor_by_name[norm_phrase(name)])
        for alias, names in CONSTRUCTOR_AMBIGUOUS.items():
            for name in names:
                add(alias, "constructor", self.constructor_by_name[norm_phrase(name)])

        for i, c in self.circuits.items():
            add(c["name"], "circuit", i)
            add(c["location"], "circuit", i)
            add(c["ref"].replace("_", " "), "circuit", i)
            core = [t for t in norm_phrase(c["name"]).split() if t not in CIRCUIT_GENERIC_WORDS]
            if core:
                add(" ".join(core), "circuit", i)
        for alias, ref in CIRCUIT_ALIASES.items():
            add(alias, "circuit", self.circuit_by_ref[ref])

        for country in self.countries:
            add(country, "country", country)
        for alias, country in COUNTRY_ALIASES.items():
            add(alias, "country", country)

        adjectives = {**NAT_TO_COUNTRY, **EXTRA_ADJECTIVES}
        for name in self.race_names:
            stem = name.replace(" Grand Prix", "")
            forms = {name}
            if name.endswith("Grand Prix"):
                forms |= {f"{stem} GP"}
                country = adjectives.get(stem)
                if country:
                    forms |= {f"{country} Grand Prix", f"{country} GP"}
                    for alias, canon in COUNTRY_ALIASES.items():
                        if canon == country:
                            forms |= {f"{alias} Grand Prix", f"{alias} GP"}
            for form in forms:
                add(form, "race_name", name)
        for alias, names in RACE_NAME_ALIASES.items():
            for name in names:
                add(alias, "race_name", name)
                if alias.endswith("grand prix"):
                    add(alias.replace("grand prix", "gp"), "race_name", name)
        return dict(index)

    # ---------------------------------------------------------------- helpers used by the extractor
    def lineage(self, constructor_id, year):
        ref = self.constructors[constructor_id]["ref"]
        for rule_ref, y0, y1, lineage in LINEAGE_RULES:
            if rule_ref == ref and y0 <= year <= y1:
                return lineage
        return None

    def lineage_members(self, lineage):
        """(constructorId, first, last) of every constructor name in a Milestone 1 team lineage."""
        out = []
        for rule_ref, y0, y1, lin in LINEAGE_RULES:
            if lin == lineage:
                ids = [i for i, c in self.constructors.items() if c["ref"] == rule_ref]
                out.extend((i, y0, y1) for i in ids)
        return out

    def races_named(self, name, year=None):
        r = self.races[self.races["name"] == name]
        return r if year is None else r[r["year"] == year]

    def races_at_circuit(self, circuit_id, year=None):
        r = self.races[self.races["circuitId"] == circuit_id]
        return r if year is None else r[r["year"] == year]

    def race_label(self, race_id):
        row = self.races[self.races["raceId"] == race_id].iloc[0]
        return f"{int(row['year'])} {row['name']}"

    def years_label(self, first, last):
        if first is None:
            return "no races in the data"
        return str(first) if first == last else f"{first}-{last}"


@functools.lru_cache(maxsize=2)
def get_gazetteer(data_dir=str(DATA_DIR)):
    return Gazetteer(data_dir)
