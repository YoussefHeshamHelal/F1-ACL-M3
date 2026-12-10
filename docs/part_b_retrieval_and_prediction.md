# Part B: graph retrieval (section 2) and the podium prediction explainer (section 4)

This part covers the question types, the Cypher templates and their empty-result
handling, the podium prediction and its explanation, the question-answering test set and the error
analysis.

Everything follows the Milestone 1 decisions. The definitions of a start, a classified finish, a
mechanical failure, a podium, pole, team lineage and the leakage rules are the ones in the Milestone 1
notebook, so the chat and the model agree. The Milestone 2 graph is used unchanged: no label,
relationship or property was added, renamed or removed. `tools/check_graph.py` confirms 51,113 nodes and
163,510 relationships, and the template checks confirm they are the same after every run.

## 1. Question types

Nine knowledge-graph intents, plus `podium_prediction` and `out_of_scope` from Part A, make 11 intents.
"Result of the template" is the first row the template returned in the QA evaluation, which is the gold
fact (brief section 6).

| Brief row | Intent | Entities | Templates | Example | Result of the template |
|---|---|---|---|---|---|
| Driver performance | `driver_performance` | driver; optional season(s), circuit, country, Grand Prix name, race | `driver_stats`, `driver_race` | How many wins did Hamilton have at Silverstone before 2020? | Lewis Hamilton: 13 starts, 6 wins, 9 podiums, 206 points |
| Constructor performance | `constructor_season_stats` | team and/or season(s) | `constructor_stats`, `constructor_ranking` | Which team scored the most points in 1988? | McLaren: 199 points, 15 wins, 10 one-twos in 16 races |
| Constructor performance | `constructor_reliability` | season(s); optional team | `reliability_team`, `reliability_ranking` | How reliable was Williams between 2014 and 2021? | 319 starts, 266 classified (0.834), 24 mechanical failures |
| Head-to-head | `head_to_head` | two drivers; optional team, season(s) | `head_to_head` | Who finished ahead more often, Norris or Ricciardo at McLaren? | 44 shared races: Norris ahead 32, Ricciardo 12 |
| Race and circuit facts | `race_result` | race (Grand Prix + year); optional driver | `race_classification`, `driver_race` | Who won the 2019 German Grand Prix? | P1 Max Verstappen (Red Bull) from grid 2, 26 points |
| Race and circuit facts | `circuit_facts` | circuit or country; optional season(s) | `circuit_info`, `circuit_winners`, `circuits_in_country` | How many Grands Prix has Monaco hosted? | Circuit de Monaco, Monte-Carlo: 70 races, 1950-2024 |
| Qualifying and grid | `qualifying_grid` | race, driver or season(s) | `race_grid`, `driver_qualifying`, `pole_ranking` | Which driver gained the most places from the grid at Monza in 2021? | the whole 2021 Italian GP grid with places gained per classified finisher |
| Pit stops and strategy | `pit_stops` | race or season(s); optional driver, team | `pit_race_summary`, `pit_race_stops`, `pit_season_overview`, `pit_season_drivers`, `pit_season_fastest` | What was the fastest pit stop at the 2023 Qatar Grand Prix? | 54 stops by 18 drivers; fastest 27.489 s (Oscar Piastri, lap 43) |
| Season and history | `season_history` | season(s) | `season_overview`, `season_standings`, `team_changes` | Which drivers changed teams between 2020 and 2021? | 4: Sainz, Ricciardo, Vettel, Pérez |

Each intent is a family of questions (brief 2.a). For example, `driver_stats` answers points, wins,
podiums, poles, starts, retirements, average finish and best finish, for a season, a range, a career, a
circuit, a country or a Grand Prix name. The QA test set asks at least 4 different questions per intent (for example `race_result`: the winner, one driver's finish, who retired, the podium, the fastest lap).

Requirements checked by `tests/test_router.py` and the template checks:

* **At least 3 types cross two or more hops.** 20 of the 25 templates do. Examples:
  `Result-Race-Season`, `Result-Race-Circuit`, `Driver-Result-Race-Circuit` in `circuit_winners`, and
  `Driver-Result-Race-Result-Driver` (4 hops) in `head_to_head`.
* **At least 2 types take more than one entity.** `head_to_head` takes two drivers and an optional team
  and season. `driver_performance` takes a driver with a circuit and seasons. `race_result` takes a race
  with a driver. `pit_stops` takes a race or season with a driver or team.
* **At least 6 of 10 are new relative to the Milestone 2 queries.**
  * New: `constructor_season_stats`, `race_result`, `circuit_facts`, `qualifying_grid`, `pit_stops`,
    `podium_prediction`, and most of `season_history` (overview, standings). 6 of the 9 knowledge-graph
    intents are new relative to the five Milestone 2 queries (7 of 11 with podium prediction); the brief
    requires 6.
  * Generalised from a Milestone 2 query: `driver_performance` (queries 1 and 4), `constructor_reliability`
    (query 2), `head_to_head` (query 3) and `team_changes` (query 5).
* **Out of scope and prediction.** `out_of_scope` gets the refusal message. `podium_prediction` goes to
  the prediction view and runs no question template.

## 2. Cypher templates

The templates are in `retrieval/templates.py`, and `retrieval/router.py` chooses which ones run.

* **Parameters only.** The router passes ids and numbers: `$driver`, `$circuit`, `$season_start`, ...
  No user text is ever put into a Cypher string. A test checks that every `$parameter` is declared and
  that no template contains a write clause.
* **Milestone 2 directions.** For example `(Result)-[:FOR_RACE]->(Race)` and
  `(Race)-[:IN_SEASON]->(Season)`. A test rejects any reversed direction.
* **Small context.** Columns are named, and every template ends with an aggregation or a LIMIT.
  * An aggregation keeps a grouping key, so when nothing matches it returns no rows rather than a row of
    zeros.
  * `team_changes` returns one row with a count, because "nobody changed teams" (2023 to 2024) is a
    real answer and not missing data.
* **Which template runs.**
  * The intent picks the family, and the extracted entities pick the member. For example, a race slot
    gives `race_grid`, a driver gives `driver_qualifying` and only a season gives `pole_ranking`.
  * The one choice that reads the wording is `season_history`: "changed / switched / moved teams" runs
    `team_changes`.
  * Some question types run two templates. For a race's pit stops, a summary row is run beside the list
    of the fastest stops.
* **Empty results.** When no template returns a row, the app says "The knowledge graph has no data for
  that question." and does not call the language model. Each template carries a scope note (for example
  "Pit-stop data exists from the 2011 season"), and the answer layer must state it.
* **Graphical results.** Templates that return individual records (`driver_race`, `race_classification`,
  `race_grid`, `pit_race_stops`) also have a `subgraph` query. It returns the nodes and relationships of
  the top rows. The interface draws them with a node table, an edge table and statements such as
  `(Result)-[:BY_DRIVER]->(Driver)`. Aggregates are shown as values only.

Definitions (`retrieval/definitions.py`, all from Milestone 1):

| Term | Rule |
|---|---|
| Start | every result except "Did not prequalify", "Did not qualify", "107% Rule", and grid 0 with "Withdrew" or "Excluded" (M1 §2.6) |
| Classified (reliability figures) | status "Finished" or "+N Lap(s)" (M1 §2.5, M2 query 2). This status rule is what "classified" means in the reliability templates. The prediction view's actual-finish card uses the official classification instead: a number in `positionText` is a classified finish; a letter means retired (R), disqualified (D), excluded (E), withdrawn (W), did not qualify (F) or not classified (N) (M1 §1.4; `prediction/prefill.py`, `finish_text`) |
| Mechanical failure | the 74 statuses of M1 `STATUS_GROUPS['mechanical']` |
| Win / podium / pole | positionOrder = 1 / positionOrder ≤ 3 / grid = 1 (M1 §3.1, §8.1) |
| Points | Grand Prix points on the Result nodes (sprints are not in the graph) |
| Team change | the team a driver drove for most often in each season; team renames (M1 lineage, e.g. Renault to Alpine) are not changes |
| Reliability ranking | teams with at least 40 starts in the period (M1 §3.3); 10 for a single season |

The 1950-1960 Indianapolis 500 races stay in chat answers, because they counted for the championship and
Milestone 2 included them. The scope note says so. The prediction side excludes them, as Milestone 1 did.

### Checking the templates

`python -m eval.check_templates` runs 61 template calls from 44 cases on
Neo4j. It compares every row with an independent pandas computation on the CSVs
(`eval/template_reference.py`). Result: **61/61 identical, all 25 templates covered, graph unchanged**.

The first run found 2 differences. Both were exact ties in pit-stop times: Pérez and Verstappen both had a
14.113 s stop at the 2022 Dutch GP, and the two systems ordered them differently. Every "fastest" list
now breaks ties by driver name and lap.

## 3. Podium prediction (section 4)

### Loading the Milestone 1 model, never retraining it

The Milestone 1 notebook trained the model but did not save it. A short **export section** (section 10)
was added to the notebook (`milestone1/f1-acl.ipynb`). The notebook was then run top to bottom with the
Milestone 1 package versions (scikit-learn 1.9.1, shap 0.51.0, lime 0.2.0.1, pandas 2.3.3,
numpy 2.1.3). It writes to `models/podium/`:

| File | Content |
|---|---|
| `rf_model.joblib` | the selected random forest (300 trees, depth 6, min leaf 50, sqrt features, seed 42, recency weights) |
| `meta.json` | feature order and groups, threshold **0.3366**, training medians, training and full-data ranges, SHAP and LIME settings, versions, check values |
| `feature_table.parquet` | the 38 leakage-safe pre-race features of all 24,755 modelling rows 1950-2024 |
| `lime_background.npy` | the LIME background: training rows 2015-19, NaN filled with the training medians |

The rerun reproduces the notebook:

* The random forest, logistic regression and gradient boosting outputs, the threshold and the model
  selection are identical.
* Only the neural network's numbers moved, because TensorFlow is not bit-reproducible across machines.
* The app's model gives exactly the notebook's check values: Norris, 2024 Abu Dhabi **0.7274**;
  Verstappen, 2024 British **0.5442**; Doohan, 2024 Abu Dhabi **0.0066**.
* The SHAP top three for Norris match the notebook: grid +0.107, circuit grid prior +0.104,
  qualifying +0.102.

`prediction/model.py` scores one row:

* the probability is `predict_proba` and the class uses the frozen threshold;
* SHAP is `shap.TreeExplainer(rf)` with `explainer(X)[:, :, 1]`, computed live;
* LIME uses the Milestone 1 setup, with a new explainer per row so the same row always gets the same
  explanation.

### Input

**From the chat** (`prediction/prefill.py`). For "Predict Norris at the 2024 Miami Grand Prix":

* The driver and race come from Part A.
* A grid slot or qualifying position written in the message ("starting from pole") is the user's value.
* Every other field is gray:
  * For a race in the data, it is the driver's **real pre-race value** from the Milestone 1 feature
    table.
  * Otherwise, it is the training median.
* When the grid slot changes, the two features Milestone 1 derives from it (`circuit_grid_prior` and
  `strong_cars_ahead`) are re-read from the same race's rows. The record therefore stays exactly as
  Milestone 1 would have built it. This was checked on 300 real rows: re-syncing changes nothing.
* The actual finish is shown when the race is in the data, as the official classification from `positionText` (M1 §1.4).

**Manual form** (`prediction/feature_info.py`). Each of the 38 features has:

* a label, a unit, help text and an input type (whole number, decimal with a step, or yes/no);
* a valid range: the smallest to largest value of that feature in the 1950-2024 data (`meta.json`).

Validation rules:

* A value that is missing, not a number, not whole where it must be, or outside the range is
  **refused** with a message naming the field and the range. No probability is returned.
* The 18 features that Milestone 1 leaves empty when there is no history get a **"no history" box**
  instead. Examples: standings at a season opener, form at a debut, circuit history on a first visit.
  The model then uses the missing-value branch it learned.
* Two fields are computed, not typed, so a record cannot contradict itself:
  * `grid_penalty_d` = grid slot − qualifying position;
  * `years_since_reg_change` comes from the season.
* A value inside the range but outside the training seasons (1950-2019) is accepted with a warning, as
  Milestone 1's `predict_podium` did. Milestone 1 found this effect negligible for `season` and
  `team_starts`.

### Explanation

The explanation prompt (`prediction/explain.py`) receives only facts:

* the feature values;
* the 5 strongest positive and 5 strongest negative SHAP contributions, in probability points;
* the LIME rules;
* the Milestone 1 global SHAP findings: race context 29%, standings 19%, grid 13%, driver form 13%,
  qualifying 12%, ...;
* three pre-race graph facts, from templates that keep only races with `date < $before_date`:
  * `pre_driver_circuit`: the driver's record at this circuit;
  * `pre_driver_season`: the driver's results earlier in this season;
  * `pre_team_season`: the team's reliability and podiums earlier in this season.

The task tells the model:

* to say what pushed the estimate up and down, and by roughly how many points;
* to write for fans;
* never to call a contribution a cause;
* not to add any fact that is not in the context.

When the language-model call fails, `fallback_text` states the same facts as plain sentences. The
language-model call and its evaluation are Part C. Part C's before-and-after step added a second version of the task (`TASK_V2`:
name the three largest contributions first), which the app uses; version 1 is kept for the comparison
(docs/part_c_llm_layer.md, section 8).

### Explanation cases

`eval/explanation_cases.csv` has 8 driver-and-race cases: 3 predicted podiums and 5 predicted
non-podiums. Four of them are misses of the model:

* Norris at Miami 2024: started P5 and won (0.2306);
* Verstappen at São Paulo 2024: started P17 and won (0.3257);
* Alonso at Bahrain 2023: started P5, finished P3 (0.0261);
* Senna at Monza 1988: pole, then a collision (0.7554).

`python -m eval.eval_explanations` checks:

* the Milestone 1 check values;
* SHAP additivity;
* that every graph fact is from an earlier race.

It also reports LIME/SHAP agreement: LIME gives the same direction as SHAP for 63 of 65 shared top
features. It saves the contexts and the SHAP/LIME plots to `eval/results/`.

## 4. Question-answering test set and error analysis

`eval/qa_test_set.csv` has **60 items in 50 conversations**:

| Category | Items |
|---|---|
| Standard questions (every intent asked at least 4 different questions, not paraphrases) | 34 |
| Ambiguous names (Hamilton, Schumacher, Senna, Verstappen) with the reply to the clarifying question | 10 |
| Follow-ups ("And in 2020?", "What about Norris?", "he", the cache surviving an out-of-domain question) | 4 |
| Out of scope (tyres, football, weather, sprint) | 5 |
| Empty results (Norris in 2015, pit stops in 2008, a 2025 race) | 3 |
| Prediction requests | 4 |

`python -m eval.eval_qa` runs each conversation in its own session, as the app does. It checks each item
stage by stage (intent, entity, query, retrieval) and saves the retrieved rows, which are the gold facts
for Part C.

**Result on the real graph: 58/60 pass.**

*Added in Part C:* QA61 (pit stops) and QA62 (head-to-head), so that both intents have four answered items
for the language-model evaluation. The set is now 62 items in 52 conversations and **60/62 pass**; the
rows of the 60 earlier items are unchanged, and the only failures are still QA23/QA24.

| Stage | Failures | Example |
|---|---|---|
| intent | 2 | QA23/QA24 "Compare Senna and Prost in the races they both started" → `driver_performance` instead of `head_to_head` |
| entity | 0 | |
| query | 0 | |
| retrieval | 0 | (the 3 empty-result items correctly return no rows or a "no such race" message) |

**Why QA23/QA24 fail.**

* "Senna" matches Bruno and Ayrton, so at classification time the message has one unresolved name and
  one driver. The rule-based classifier's head-to-head pattern needs two drivers.
* With the full names ("Ayrton Senna and Alain Prost") the same question is classified correctly.
* The classifier was frozen after the Part A test (Part A section 9), so it is not changed here to make
  this test pass.
* A fix, for Part C's before-and-after step or later, is to count an ambiguous surname as a driver
  mention when classifying.

The language-model stages (misread rows, hallucination) are added in Part C, using the same items and
the saved rows.

### Problems found while building Part B, and the fixes

1. **Ties in "fastest" lists.** Neo4j and pandas ordered equal pit-stop times differently. Every such
   list now has a deterministic tie-break.
2. **"Nobody changed teams" read as "no data".** The 2023 to 2024 question returned no rows and would
   have produced "the knowledge graph has no data". `team_changes` now returns one row with the count
   and the list. It still returns no rows when a season is not in the graph.
3. **Pole questions returned the whole grid.** "Who started from pole at the 2024 Abu Dhabi GP?"
   returned 20 rows. Part A already extracts "pole" as grid slot 1, so `race_grid` now filters on it and
   returns exactly one row.
4. **Season-only qualifying questions.** "Who had the most poles in 2023?" asked the user for a race or
   driver. Part A's requirement for `qualifying_grid` now also accepts a season. This changes the
   missing-slot rule in `nlu/entities.py`, not the classifier, and all Part A tests still pass.
5. **Grid edits made the record inconsistent.** Changing the grid slot left `circuit_grid_prior` and
   `strong_cars_ahead` at their old values. They are now re-derived from the same race (section 3).

## 5. Decisions taken in Part B

1. **Pole = grid slot 1**, not qualifying P1. This follows Milestone 1 (§3.1 "grid is what counts"; §8.1
   "started from pole"). Qualifying P1 is still reported separately (`Qualified_First`), and the grid
   covers every season from 1950.
2. **The Indianapolis 500** stays in chat answers, with a scope note, and is excluded from prediction,
   as in Milestone 1.
3. **Gray defaults** are the real pre-race values for races in the data, and training medians otherwise.
4. **Valid ranges** are the full-data minimum to maximum. A value outside the training range only gets
   a warning.
5. **"No history" boxes** are used for the 18 features that Milestone 1 allows to be empty. Any other
   empty field is refused.
6. **SHAP drives the explanation text**, because it is additive and in probability points. LIME is
   shown as well.
7. **Team changes ignore renames** (Milestone 1 lineage). This differs from Milestone 2 query 5, which
   counted Stroll (Racing Point to Aston Martin) and Ocon (Renault to Alpine).
8. **Reliability ranking minimum:** 40 starts for a period (Milestone 1 §3.3) and 10 for one season.

## 6. Limitations

* **Partial sums.** Points are Grand Prix points only. From 2021 the totals can be lower than the
  official ones (sprints), and team totals are sums of the drivers' points, not the constructors'
  championship.
* **Grid changes in the form.** When the grid slot is changed in the form for a race **not** in the
  data, `circuit_grid_prior` and `strong_cars_ahead` cannot be re-derived and keep their defaults.
* **Range-only checks.** The form checks ranges, not whether the 38 values are consistent with each
  other (for example a 0 podium rate with a podium-rank of 1).
* **Seasons after 2024** are outside the data range and are refused. The model has no standings or form
  for them.
* **Equal-time ties.** "Fastest stop" lists show both stops of an equal time only if both fit within
  the limit.

## 7. Requirement checklist (brief sections 2, 4 and 6)

| Brief requirement | Where it is met | Evidence |
|---|---|---|
| ≥ 10 intents, one in each table row, plus out-of-scope and prediction | 9 KG intents + `podium_prediction` + `out_of_scope` (section 1) | Part A label set |
| ≥ 3 types cross two or more hops | 20 of 25 templates | `hops` field; `test_at_least_three_templates_cross_two_or_more_hops` |
| ≥ 2 types take more than one entity | `head_to_head`, `driver_performance`, `race_result`, `pit_stops`, ... | QA items QA02, QA21, QA28 |
| ≥ 6 of 10 new relative to Milestone 2 | 6 of the 9 knowledge-graph intents (7 of 11 with podium prediction; section 1) | |
| Each intent handles 4 different questions | ≥ 4 distinct questions per intent | `eval/qa_test_set.csv` |
| Parameterised templates, never user text in Cypher | `retrieval/templates.py`, `retrieval/router.py` | `test_parameters_are_ids_and_numbers_never_user_text` |
| Milestone 2 directions and conventions | unchanged schema | `test_relationship_directions_follow_milestone2`; graph counts unchanged |
| Named columns; LIMIT or aggregation | every template | `test_template_ends_with_limit_or_aggregation` |
| No rows → "no data", no language model | `Retrieval.has_data` / `NO_DATA_MESSAGE` | QA11, QA44 (no rows) |
| Prediction input from the chat, gray defaults, editable | `prediction/prefill.py` (`source` per field) | `test_chat_prefill_uses_real_values_and_marks_the_message_values` |
| Manual input: type, data-justified range, labels/units/help; refuse missing or out-of-range | `prediction/feature_info.py`, `PodiumModel.validate` | `test_missing_and_out_of_range_values_are_refused` |
| Load saved model and preprocessing; no fitting | `models/podium/`, `prediction/model.py` | `test_reproduces_the_milestone1_check_values` |
| Probability + class with the Milestone 1 threshold | `PodiumModel.predict` | threshold 0.3366 |
| SHAP / LIME live, Milestone 1 setup | `PodiumModel.contributions`, `PodiumModel.lime` | `test_shap_adds_up_and_matches_the_notebook`, `test_lime_is_deterministic` |
| Explanation context: values, top +/- contributions, global SHAP, pre-race graph facts (date strictly before) | `prediction/explain.py`, `pre_*` templates | `test_pre_race_calls_are_restricted_to_earlier_races`; explanation cases |
| Explanation rules: up/down and how much, fan-readable, not causal, nothing invented | the prompt's TASK in `prediction/explain.py` | checked by Part C's fidelity and causal-language metrics |
| ≥ 30 QA items incl. ambiguous, follow-ups, out-of-scope, empty; gold = template results at evaluation time | 60 items; `eval/results/qa_results.json` | 58/60 |
| ≥ 5 explanation cases with a podium and a non-podium | 8 cases (3 / 5) | `eval/results/explanation_cases.json` |
| Error analysis by stage | section 4 | intent 2, entity 0, query 0, retrieval 0 |

The language-model call that writes the explanation text uses the same model client as the grounded
answers (Part C): the models, the API key and the "API connection error" fallback are decided there.
Until then, and whenever a call fails, `fallback_text` shows the same facts as sentences.
