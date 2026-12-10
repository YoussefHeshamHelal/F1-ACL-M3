# Part A – Intent classification and entity extraction (brief section 1)

Code: `nlu/`. Evaluation: `eval/eval_intents.py`, results in `eval/results/`.
Tests: `tests/test_entities.py`, `tests/test_pipeline.py`, `tests/test_brief_examples.py` (80 checks, all
passing on Windows / Python 3.13.2; run with `python -m pytest tests -q`).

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

6 of the 9 knowledge-graph intents are new relative to the five Milestone 2 queries (7 of 11 with podium
prediction); the brief requires 6. The intent definitions are in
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

The cache holds the entities of the last answered question.

* **Follow-up** (no new intent named): keeps every cached slot and replaces only the ones the message names.
* **New question**: takes only its *missing required* slots from the cache (never a race, if it names its own
  Grand Prix or circuit), and its slots then **replace** the cache. Entities of older questions do not stay behind.
* **Out-of-scope question**: leaves the cache untouched.
* **"he" / "his"** means the cached driver. Right after a driver question that is that driver. After a question
  with no driver (for example "Who won the 2019 German Grand Prix?") the cache has no driver, so the assistant
  asks "Which driver do you mean?": "he" could be the earlier driver or the winner just shown.

*Corrected in Part D:* two of these rules were not followed by the code; it only showed in conversations
longer than the test conversations. The cache used to collect the entities of every earlier question, and a new
question that named its own race took the cached race. Both are fixed (`docs/part_d_app_and_integration.md`,
section 7). The classifier is unchanged, and the Part A test set and the QA evaluation give identical results.

| Turn | Result |
|---|---|
| "How many points did Fernando Alonso score in 2019?" | driver = Alonso, season = 2019 |
| "And in 2020?" | keeps Alonso, season → 2020 |
| "What about Norris?" | keeps 2020, driver → Norris |
| "What is the capital of France?" | out of scope, cache unchanged |
| "2021?" / "How many points did he score in 2019?" | reuse Norris |
| "Who won the 2019 German Grand Prix?" → "Who was on pole?" → "And the 2018 edition?" | the race carries over to the pole question, then the same Grand Prix one year earlier |
| "Who won the 2019 German Grand Prix?" → "Who won the 2021 Monaco Grand Prix?" | a new question with its own race: the 2021 Monaco Grand Prix |
| "How many wins did Lewis Hamilton get in 2019?" → "Who won the 2019 German Grand Prix?" | the cache now holds only the race and 2019 (no Hamilton) |
| ... → "How many podiums did he get in 2020?" | no driver in the cache: asks "Which driver do you mean?" |
| "How many points did Fernando Alonso score in 2019?" → "What about Ferrari?" | the cached intent is kept, so the assistant asks "Do you want the team results for Ferrari instead? (yes / no)" and switches only on "yes" |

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
   (commit "Add project setup, dataset, intent definitions and frozen intent test set"; its SHA-256 is
   checked by the evaluation script).
2. A separate **development set** (37 questions) was used for everything else.
3. Rules fixed in advance: thresholds = best development accuracy (ties → more cautious); "ask to
   rephrase" counts as wrong; deploy the higher test accuracy, tie → rule-based.
4. Phrasing check (brief: "Phrase them differently from the examples used to build the classifiers"):
   the evaluation refuses to run if any test question, masked like the examples, is identical to an
   example or within one word of it (token overlap ≥ 0.75). Final run: highest overlap 0.70.

Development rounds for the embedding classifier (test set untouched):

| Round | Change | Dev accuracy | MIN_SCORE / MARGIN |
|---|---|---|---|
| 1 | initial 146 examples | 0.919 (34/37) | 0.55 / 0.02 |
| 2 | +6 phrasings for season leaders, team switches, team rankings | 0.946 (35/37) | 0.55 / 0.02 |

Tuning stopped after round 2. The two remaining development misses would only be fixed by copying
those questions into the examples.

## 6. Results on the frozen test set (Windows, Python 3.13.2)

| | Rule-based | Embedding (MiniLM) |
|---|---|---|
| **Accuracy** | **0.986** (69/70) | 0.843 (59/70) |
| Macro-F1 | 0.989 | 0.858 |
| Asked to rephrase | 0 | 3 |
| Accuracy on answered questions | 0.986 | 0.881 |
| Ambiguous names / follow-ups | 1.00 / 1.00 | 1.00 / 1.00 |
| Out of scope: F1 topic not in graph / non-F1 | 1.00 / 0.80 | 0.83 / 0.80 |
| Mean time per message | 0.02 ms | 3.2 ms |

**Why there were two test runs.** The first run (kept in `eval/results/test_run1_before_phrasing_fix/`)
gave rule-based 0.986 and embedding 0.857. A requirements audit then found that one embedding example
("what tyres did [DRIVER] use at the [YEAR] [RACE]") was word-for-word identical to test question T58 once
masked, and two examples were one word away from T08 and T39, which breaks the brief's phrasing rule.
The three examples were rephrased, the thresholds re-chosen on the development set (unchanged: 0.55 /
0.02) and the test run repeated. The embedding score fell by exactly the copied question (T58 now asks
to rephrase); the rule-based classifier does not use examples and is identical. The change could only
lower the neural score, never raise it.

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
| Embedding | "Which driver gained the most places ...", "Run the podium model for Russell ...", "What tyres did Hamilton use ..." | ask to rephrase | margin below 0.02 (the classifier asked instead of guessing) |

Pattern: the embedding model captures the topic well but not *who* the statistic is about (a driver,
a team or the whole season), which is exactly what separates several intents. The rules read that
directly from the entity types.

### Honest notes for the report
* The same person wrote the test questions and the rules, so the rule-based score is likely optimistic
  for questions phrased very differently from anything anticipated.
* A dry run of the evaluation code printed the rule-based test score once before the official run. The
  rule-based classifier was frozen in git immediately (commit "Add entity extraction and both intent
  classifiers (rule-based classifier frozen)") and never changed after that.
* The test set was run twice; the reason and both results are above.

## 7. Limitations
* Questions about a whole season that use no F1 word ("How many rounds were on the calendar?") can look
  non-F1 to the domain check.
* Other sports phrased like F1 questions with a country and a year can be mistaken for race questions.
* The brief's rule makes every shared surname ask, so a bare "Hamilton" asks "Lewis or Duncan Hamilton?"
  (also "Senna", "Verstappen", "Rosberg", "Schumacher"). The full name avoids the question.
* Forename-only references ("Max", "George") are not recognised, except a few common nicknames.

## 8. Walkthrough for the evaluation
1. Open `nlu/pipeline.py`: `NLUSession.process()` is the whole Part A in 30 lines.
2. Show `extract()` on "How many wins did Hamilton have at Silverstone before 2020?": a driver
   mention with two candidates, a circuit, and a season "before 2020".
3. Show the masked text and the rule scores, then the clarifying question and the answer "Lewis".
4. Show the renamed-team question ("How reliable was Alpine in 2015?") and where the lineage comes from
   (Milestone 1, section 2.10).
5. Show `eval/results/` and explain the protocol: test set frozen first, thresholds from the development
   set, one test run, deployment rule fixed in advance.

## 9. Decisions that need explaining

| # | Decision | What the brief says | Why |
|---|---|---|---|
| 1 | **11 intents** instead of the minimum 10 | "Support at least 10 question types"; 7 table rows + out of scope + prediction = 9, "so you must define one more"; "at least six of the ten must be new relative to the five Milestone 2 verification queries" | The brief does not say whether out of scope and prediction count among the "six new". With 9 retrieval intents, 6 are new even if they do not count. The constructor row and the race/circuit row each became two intents because their example question types (season points vs reliability; race winner vs circuit location) need different entities and templates. |
| 2 | **A shared surname always asks**, even "Hamilton" in the brief's own example | "If a name matches more than one driver (e.g. 'Schumacher'), ask the user instead of guessing" | Duncan Hamilton (1951–1953) is in the data, so "Hamilton" matches two drivers. Picking Lewis would be a guess. To make the question easy, drivers who raced in the asked season are listed first, with their years. |
| 3 | **Everyday-word surnames never match alone** ("Driver", "Speed", "May", "George", "Lewis") | Accept "a full name or surname" | Taking every surname literally would find a driver in "Who was the fastest driver in May?" (Paddy Driver, Michael May). The full name still works ("Scott Speed"). The lists come from checking every surname against an English dictionary. |
| 4 | **Team or driver with the same name** ("Prost", "Williams", "McLaren") is decided by the season, otherwise by what the intent needs | The ambiguity rule is about names matching several *drivers* | When the season shows only one of the two raced then, that is evidence, not a guess (Prost in 1988 = Alain Prost; the Prost team started in 1997). Without a season, a team question has no driver slot, so the team is the only possible reading, and the reverse. If the driver reading itself is ambiguous ("Stewart"), the driver rule asks. The decision is shown in the trace. |
| 5 | **Renamed teams**: ask with Milestone 1's lineage ("Alpine in 2015" → "Use Lotus F1?") | Milestone 2: compare constructors by constructorId (Renault → Alpine counts as a change); Milestone 3: cannot rename or remove graph labels; ask instead of guessing | The graph keeps one node per team name, so "Alpine 2015" has no data. Milestone 1 linked renamed teams into one history (section 2.10). Using that list only to *ask* keeps both milestones' rules. |
| 6 | **Follow-ups keep the cached intent; switching to a team after a driver question needs a "yes"** | "A follow-up that does not name a new intent keeps the cached intent"; "a follow-up reuses that cache and replaces only the slot the new message names" | An earlier version switched silently, which breaks the first rule. Asking keeps the rule and still lets the user get the team answer. |
| 7 | **A new question takes only its missing *required* entities from the cache** | The brief describes follow-ups; it says nothing about new questions | Inheriting everything would add a stale driver to an unrelated question ("Who won the 2021 Monaco GP?" after an Alonso question). Pronouns ("How many points did he score in 2019?", a brief example) still use the cached driver. |
| 8 | **Entities are masked before classification** ([DRIVER], [TEAM], [YEAR] ...) | Not specified | "Podiums for Leclerc" and "podiums for Ferrari" belong to different intents and differ only in the entity's type. Masking gives both classifiers exactly that information, and keeps example phrasings independent of particular names. |
| 9 | **Both classifiers share follow-up detection and the out-of-scope domain check** | Follow-ups must keep the cached intent; with embeddings, "a message must not be marked out of scope by similarity alone"; "compare them on the same label set" | Sharing these pieces makes the comparison about the classification method only. The domain check is the second signal the brief requires besides similarity. |
| 10 | **"Ask to rephrase" counts as a wrong answer** | "If the best score is below the minimum, or too close to the second-best intent, ask the user to rephrase instead of guessing" | Counting it as correct would reward a classifier that always asks. Reported separately as "asked to rephrase" and "accuracy on answered questions". |
| 11 | **Some entities are optional, so the question is answered for all data instead of asking** (e.g. "How many wins does Ferrari have?" = all seasons) | "If a required entity is missing ... ask the user" | The brief lets us decide which entities a template requires. "All seasons" is a clear scope that the answer states, not a guess. Reliability is the exception: it needs a period, because one figure across 75 years mixes eras, and the Milestone 2 definition is over a period. |
| 12 | **A race given by circuit + year** becomes that race; two races there ask; renamed Grands Prix (Brazilian → São Paulo, Mexican → Mexico City) are followed with a note | Races are identified "by Grand Prix name and year" | "Monaco in 2021" names exactly one race in the data. Silverstone 2020 held two, so the assistant asks. A renamed Grand Prix is the same event, and the note tells the user the official name. |
| 13 | **MiniLM through its ONNX export** instead of the sentence-transformers library | "Choose an appropriate embedding model" | Same model, same embeddings, but no PyTorch install (much smaller on a slow connection). The setup checks it (similar sentences 0.94, unrelated 0.10). |
| 14 | **The rule-based classifier is deployed**, not the neural one | "Report accuracy and a confusion matrix for each approach, and justify which one you deploy" | 0.986 vs 0.843 on the same frozen test set, by a rule fixed in advance. It also never asks to rephrase here, needs no model in memory and every decision is explainable, which suits a grounded assistant. |
