# Part A – Intent classification and entity extraction (brief section 1)

Owner: Member 1. Code: `nlu/`. Evaluation: `eval/eval_intents.py`, results in `eval/results/`.
Tests: `tests/test_entities.py`, `tests/test_pipeline.py` (62 checks, `python -m pytest tests -q`).

## 1. How a message is processed

```
message ──► extract()            nlu/entities.py   drivers, teams, circuits, countries, races, seasons
        ──► mask()                                 "How many wins did Leclerc get in 2022?"
                                                   -> "how many wins did [DRIVER] get in [YEAR]"
        ──► classify()           nlu/rule_classifier.py (deployed)  or  nlu/embedding_classifier.py
        ──► resolve()            nlu/entities.py   values for the Cypher template + entity cache,
                                                   or a clarifying question
        ──► NLUSession.process() nlu/pipeline.py   ready | clarify | out_of_scope | rephrase
```

Both classifiers read the same masked text and share two pieces (`nlu/common.py`), so the
comparison isolates the classification method itself:
* **follow-up detection**: a short message that names no new intent ("And in 2020?",
  "What about Norris?", "2021?") keeps the cached intent;
* **the out-of-scope domain check**: does the message contain anything about F1 (a driver, team,
  circuit, race or an F1 word), and does it ask about an F1 topic the graph does not hold
  (tyres, weather, salaries, sprints, lap-by-lap times, team staff ...)?

## 2. The intent set (11 labels)

| Intent | Brief table row | Entities (required / optional) | Example | New vs M2? |
|---|---|---|---|---|
| driver_performance | Driver performance | driver / season or range, circuit | "How many podiums did Leclerc get in 2022?" | overlaps Q1, Q4 |
| constructor_season_stats | Constructor performance | team or season / – | "How many points did Ferrari collect in 2018?" | new |
| constructor_reliability | Constructor performance | season or range / team | "How reliable was Williams between 2014 and 2021?" | overlaps Q2 |
| head_to_head | Head-to-head | two drivers / team, seasons | "Who finished ahead more often, Norris or Ricciardo at McLaren?" | overlaps Q3 |
| race_result | Race and circuit facts | race (GP + year, or circuit + year) / driver | "Who won the 2019 German Grand Prix?" | new |
| circuit_facts | Race and circuit facts | circuit or country / seasons | "Where is the Suzuka circuit located?" | new |
| qualifying_grid | Qualifying and grid | race or driver / season | "Which driver gained the most places from the grid at Monza in 2021?" | new |
| pit_stops | Pit stops and strategy | race or season / driver, team | "What was the fastest pit stop at the 2023 Qatar Grand Prix?" | new |
| season_history | Season and history | season or seasons | "Which drivers changed teams between 2020 and 2021?" | new |
| podium_prediction | (required extra) | driver / race, grid slot | "Predict Norris at the 2024 Miami Grand Prix" | – |
| out_of_scope | (required extra) | – | "What tyres did Hamilton use at the 2021 British GP?" | – |

Six retrieval intents are new relative to the five Milestone 2 queries. The intent definitions are in
`nlu/intents.py` (the single source of truth used by the classifiers, the test set and later the LLM prompt).

## 3. Entity extraction

Lookup lists are built from the same CSVs as the knowledge graph, so every recognised name maps to a node
id in the graph (`nlu/gazetteer.py`).

| Entity | Accepted forms | Rules |
|---|---|---|
| Driver | full name, surname, accents optional ("Hulkenberg"), a few nicknames ("Checo") | A surname shared by several drivers **always asks**, listing the candidates with their years (drivers who raced in the asked season first). |
| Constructor | name, short names and compact aliases ("redbull", "mercedes amg", "haas", "vcarb") | "Lotus" fits three teams, so the assistant asks. |
| Circuit | name, city or location, aliases ("COTA", "Interlagos", "Monza") | A location shared by two circuits ("Barcelona") asks. |
| Country | circuit country, aliases ("United States", "Britain") | Milestone 1's `COUNTRY_FIX` ("United States" → "USA"). |
| Race | "2019 German Grand Prix", "German GP", "Germany GP", or circuit + year ("Monaco in 2021") | Missing year → asks for the year; two races at one circuit in one year (Silverstone 2020) → asks which; Brazilian → São Paulo and Mexican → Mexico City renames are followed. |
| Season | "2019", "between 2014 and 2021", "2014–2021", "from 2016 to 2020", "before 2020", "since 2010", "the 1990s" | |

Edge cases handled on purpose:
* **Everyday words are not drivers**: surnames like "Driver", "Speed", "May" or "Force" never match on
  their own; "Hunt", "Hill" or "Moss" match only when capitalised mid-sentence; forenames that are also
  surnames ("George", "Lewis") never match alone. The word lists were built by checking every surname
  against an English dictionary.
* **A name that is both a team and a driver** ("Prost", "Williams", "McLaren") is decided by the season when
  it shows only one of them raced then ("Prost in 1988" = Alain Prost; "Williams in 2019" = the team);
  otherwise by what the intent needs (a team question takes the team).
* **Renamed teams**: the graph keeps one node per team name (Milestone 2 rule). When a team is asked about
  outside its own years, the assistant uses **Milestone 1's team lineage** to explain and ask:
  "Alpine raced in 2021–2024 ... In 2015 the same team raced as Lotus F1. Use Lotus F1 instead?"

### Entity cache (follow-ups)

The cache keeps the last identified entities. A follow-up keeps every cached slot and replaces only the
ones it names; a new question takes only its *missing required* slots from the cache (so an unrelated new
question never inherits a stale driver). An out-of-scope question leaves the cache untouched.

| Turn | Result |
|---|---|
| "How many points did Fernando Alonso score in 2019?" | driver = Alonso, season = 2019 |
| "And in 2020?" | keeps Alonso, season → 2020 |
| "What about Norris?" | keeps 2020, driver → Norris |
| "What is the capital of France?" | out of scope, cache unchanged |
| "2021?" / "How many points did he score in 2019?" | reuse Norris |
| "Who won the 2019 German Grand Prix?" → "Who was on pole?" → "And the 2018 edition?" | the race carries over to the pole question, then the same Grand Prix one year earlier |

## 4. Classifiers

**Rule-based** (`nlu/rule_classifier.py`): groups of paraphrase patterns per intent ("won | victories |
came first | winner ..."), scored together with the entity types present (a [TEAM] with "points" is a team
question, a [DRIVER] with "points" a driver question). Highest score wins; ties go to the more specific
intent.

**Neural – embedding similarity** (`nlu/embedding_classifier.py`): all-MiniLM-L6-v2 (the model used in
Lab 7), run through its official ONNX export. 152 example phrasings (11–28 per intent, `nlu/intent_examples.py`)
are embedded once; a message's score for an intent is the cosine similarity of its nearest example.
* best score < **MIN_SCORE** or (best − second) < **MARGIN** → ask the user to rephrase, not guess;
* out of scope is accepted only if the domain check agrees, so it is **never decided by similarity alone**.

Why this model: small (90 MB) and fast (3 ms per message on CPU), runs locally with no API call per
message, deterministic, and trained for sentence similarity.

## 5. Evaluation protocol (Milestone 1 principles: decisions on development data, test once)

1. The **labelled test set** (70 questions, 5–11 per intent: 47 standard, 7 follow-ups, 5 ambiguous
   names, 11 out of scope) was written and **committed to git before any classifier code**
   (commit `0b5f1f1`, SHA-256 checked by the evaluation script).
2. A separate **development set** (37 questions) was used for everything else.
3. Rules fixed in advance: thresholds = best development accuracy (ties → more cautious); "ask to
   rephrase" counts as wrong; deploy the higher test accuracy, tie → rule-based.

Development rounds for the embedding classifier (test set untouched):

| Round | Change | Dev accuracy | MIN_SCORE / MARGIN |
|---|---|---|---|
| 1 | initial 146 examples | 0.919 (34/37) | 0.55 / 0.02 |
| 2 | +6 phrasings for season leaders, team switches, team rankings | 0.946 (35/37) | 0.55 / 0.02 |

Tuning stopped after round 2. The two remaining development misses would only be fixed by copying
those questions into the examples.

## 6. Results on the frozen test set (run once, Windows, Python 3.13.2)

| | Rule-based | Embedding (MiniLM) |
|---|---|---|
| **Accuracy** | **0.986** (69/70) | 0.857 (60/70) |
| Macro-F1 | 0.989 | 0.863 |
| Asked to rephrase | 0 | 2 |
| Accuracy on answered questions | 0.986 | 0.882 |
| Ambiguous names / follow-ups / F1-not-in-graph | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Non-F1 out of scope | 0.80 | 0.80 |
| Mean time per message | 0.02 ms | 3.3 ms |

Confusion matrices: `eval/results/confusion_rule_based.png`, `eval/results/confusion_embedding.png`;
every prediction with its reason: `eval/results/predictions_*.csv`.

**Deployed: the rule-based classifier** (higher accuracy, by the rule fixed in advance). It also never asks
the user to rephrase on this set, needs no model in memory and is fully explainable, which matters for a
grounded assistant. The embedding classifier stays in the code for the comparison.

### Error analysis

| Classifier | Question | Predicted | Cause |
|---|---|---|---|
| Rule-based | "Who won the 2023 Tour de France?" | race_result | "France" is a country with F1 circuits; "won" + country + year looks like a race question |
| Embedding | "How many races did Fernando Alonso win in 2006?" | season_history | nearest example "which driver won the most races in [YEAR]" |
| Embedding | "What share of Haas entries ended with a classified finish ...", "Rank the teams by how often they finished races in 2019." | constructor_season_stats | team + statistic phrasing is close to team-stats examples |
| Embedding | "How many rounds were on the 2024 calendar?", "Who won the most races in 2011?" | out_of_scope | low similarity, and no F1-specific word, so the domain check found nothing F1 |
| Embedding | "Who won the 2022 football World Cup?" | season_history | confidently similar to "who won the drivers championship in [YEAR]" |
| Embedding | "Which drivers retired from the 2018 Azerbaijan Grand Prix?", "When was the first race at the Circuit of the Americas?" | season_history, race_result | neighbouring intents |
| Embedding | "Which driver gained the most places ...", "Run the podium model for Russell ..." | ask to rephrase | margin below 0.02 (the classifier asked instead of guessing) |

Pattern: the embedding model captures the topic well but not *who* the statistic is about (a driver,
a team or the whole season), which is exactly what separates several intents. The rules read that
directly from the entity types.

### Honest notes for the report
* The same person wrote the test questions and the rules, so the rule-based score is likely optimistic
  for questions phrased very differently from anything anticipated.
* A dry run of the evaluation code printed the rule-based test score once before the official run. The
  rule-based classifier was frozen in git immediately (commit `3a437de`) and never changed after that.

## 7. Limitations
* Questions about a whole season that use no F1 word ("How many rounds were on the calendar?") can look
  non-F1 to the domain check.
* Other sports phrased like F1 questions with a country and a year can be mistaken for race questions.
* The brief's rule makes every shared surname ask, so a bare "Hamilton" asks "Lewis or Duncan Hamilton?"
  (also "Senna", "Verstappen", "Rosberg", "Schumacher"). The full name avoids the question.
* Forename-only references ("Max", "George") are not recognised, except a few common nicknames.

## 8. Walkthrough for the evaluation (Member 1)
1. Open `nlu/pipeline.py`: `NLUSession.process()` is the whole Part A in 30 lines.
2. Show `extract()` on "How many wins did Hamilton have at Silverstone before 2020?": a driver
   mention with two candidates, a circuit, and a season "before 2020".
3. Show the masked text and the rule scores, then the clarifying question and the answer "Lewis".
4. Show the renamed-team question ("How reliable was Alpine in 2015?") and where the lineage comes from
   (Milestone 1, section 2.10).
5. Show `eval/results/` and explain the protocol: test set frozen first, thresholds from the development
   set, one test run, deployment rule fixed in advance.
