**MILESTONE 3 · GRAPH-RAG F1 ASSISTANT**

# F1 Assistant: a Graph-RAG Formula 1 assistant

**Team 60**

| Team member | Student ID |
|---|---|
| Youssef Hesham Abdelhamid Helal | 58-0552 |
| Samer Ramzy | 58-19523 |
| Kerollos Mohsen | 58-14434 |
| Dyala Elsmery | 58-21656 |

* **Repository:** [github.com/YoussefHeshamHelal/F1-ACL-M3](https://github.com/YoussefHeshamHelal/F1-ACL-M3) (branch `Milestone3`)
* **Milestone 1:** notebook [kaggle.com/code/youssefheshamhelal/f1-acl](https://www.kaggle.com/code/youssefheshamhelal/f1-acl)
  and repository [github.com/YoussefHeshamHelal/ACL_F1_Podium_Prediction](https://github.com/YoussefHeshamHelal/ACL_F1_Podium_Prediction)

*DMET904 / CSEN 903 Advanced Computer Lab · German University in Cairo · Winter 2026 · 10 December 2026*

---

## What this is

A Streamlit assistant with two capabilities, both grounded in the Milestone 2 Neo4j knowledge graph:

* **Grounded question answering.** A question is classified (intent), its entities are extracted (with a
  session cache for follow-ups), a parameterised Cypher template runs on the graph, and only the retrieved
  rows go to a language model, which writes the answer. Two models answer side by side.
* **Prediction explainer.** The saved Milestone 1 random forest predicts whether a driver finishes on the
  podium. SHAP and LIME are computed live, and a language model explains the result from them and from
  pre-race graph facts.

**Report:** [docs/report.md](docs/report.md) (also as a PDF: [docs/report.pdf](docs/report.pdf)). Details per part: [Part A](docs/part_a_intent_and_entities.md)
(intent and entities), [Part B](docs/part_b_retrieval_and_prediction.md) (retrieval and prediction),
[Part C](docs/part_c_llm_layer.md) (language-model layer), [Part D](docs/part_d_app_and_integration.md)
(integration and app).

**Qualitative sheet** (the two raters' scores): [eval/results/llm/run2/qualitative_sheet.csv](eval/results/llm/run2/qualitative_sheet.csv); which model wrote each answer: [eval/results/llm/run2/qualitative_sheet_key.csv](eval/results/llm/run2/qualitative_sheet_key.csv).

## Requirements

* Python 3.13 (tested with 3.13.2). The project was built and tested on **Windows with Python 3.13.2 and Neo4j Desktop 2**.
* Neo4j with the Milestone 2 graph. **Start the database before loading the graph or running the app.**
* A Groq API key. The free plan is enough. Without a key the app still works: each answer shows
  "API connection error" and the direct reading of the retrieved results.

## Setup

Run every command from the project folder.

```
python -m venv .venv
.venv\Scripts\activate                  (Windows)
source .venv/bin/activate               (macOS / Linux)

python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps wheels/lime-0.2.0.1-py3-none-any.whl
python tools/download_minilm.py
```

* **Why LIME is reinstalled from `wheels/`:** on Windows, the source build of `lime==0.2.0.1` from
  `requirements.txt` installs an empty package. The bundled wheel is the same version, pure Python.
* `tools/download_minilm.py` downloads the all-MiniLM-L6-v2 sentence-embedding model (official ONNX export)
  into `models/minilm/` (not committed). It is used by the embedding intent classifier.

### Configuration (two local files, never committed)

`config.txt` (Neo4j connection, read by `data/Create_kg.py` and the app):

```
URI=neo4j://localhost:7687
USERNAME=neo4j
PASSWORD=your_password
DATABASE=neo4j          (optional; without it the server's default database is used)
```

`.env` (Groq key; further keys `GROQ_API_KEY_2`, `GROQ_API_KEY_3` are used when a model reaches its daily limit):

```
GROQ_API_KEY=your_groq_key
```

### Load the knowledge graph

```
python data/Create_kg.py
python tools/check_graph.py
```

* `data/Create_kg.py` is the Milestone 2 script, unchanged. It uses `MERGE`, so running it again adds nothing.
* `tools/check_graph.py` must end with `GRAPH_OK` (51,113 nodes, 163,510 relationships, plus spot checks).

## Run the app

```
python -m streamlit run app.py
```

The app opens in the browser. **Chat** answers questions; **Prediction** predicts a podium. "Predict Max
Verstappen at the 2024 São Paulo Grand Prix starting 17th" in the chat opens the prediction view pre-filled.

## Tests and evaluation

| Command | What it checks | Expected result |
|---|---|---|
| `python -m pytest tests -q` | 213 offline tests (no Neo4j, no API) | all pass |
| `python tools/check_graph.py` | the graph is the Milestone 2 graph | `GRAPH_OK` |
| `python -m eval.check_templates` | every Cypher template against a pandas reference on the CSVs | 61/61, `TEMPLATE_CHECKS_PASSED` |
| `python -m eval.eval_intents --test` | both intent classifiers on the frozen test set | rule-based 0.986, embedding 0.843 |
| `python -m eval.eval_qa` | the 62-item question-answering set, stage by stage | 60/62 (QA23, QA24 fail at intent) |
| `python -m eval.eval_explanations` | the 8 explanation cases and the Milestone 1 check values | 0.7274, 0.5442, 0.0066 |
| `python -m eval.eval_llm --run run2 --score-only` | rescores the saved model answers (no API call) | `eval/results/llm/run2/summary.md` |
| `python -m eval.score_sheet --run run2` | the two raters' qualitative sheet | `qualitative_summary.md` |
| `python -m eval.check_app` | drives the real app through every requirement (Neo4j and keys needed) | 73/73, `APP_OK` |

All results are written to `eval/results/`. `check_graph`, `check_templates`, `eval_qa`, `eval_explanations`
and `check_app` need Neo4j running; the tests, `eval_intents`, `eval_llm --score-only` and `score_sheet` do not.

## How the pre-race features are computed

* The model needs 38 features, all from the **Milestone 1 pipeline** (`milestone1/f1-acl.ipynb`): grid and
  qualifying, championship standings, driver and team form, experience, circuit history, Elo ratings,
  race context and era.
* They are **leakage-safe**: each one uses only information available after qualifying and before the
  start. Standings are those after the previous round, form windows cover earlier races only, and circuit
  history counts only earlier visits (Milestone 1 rules).
* **Standings are not in the graph schema**, so they were not added to the graph: as the brief asks, they
  come from the Milestone 1 CSVs (`driver_standings.csv`, `constructor_standings.csv`).
* The notebook's export section wrote the features of all 24,755 driver-race rows (1950-2024) to
  `models/podium/feature_table.parquet`, with the model (`rf_model.joblib`), its preprocessing and
  threshold (`meta.json`) and the LIME background. The app loads these files; it never retrains.
* For a driver and race in the data, the form is pre-filled with that row's real values. Otherwise each
  field starts at the training median. Values typed in the chat message (for example "starting 17th")
  replace the defaults; defaults are shown in gray.
* The class uses the Milestone 1 threshold 0.34 (stored as 0.3366).

## The graph schema is unchanged

No label, relationship or property of the Milestone 2 schema was added, renamed or removed. The templates
only read the graph, and `python tools/check_graph.py` checks the node and relationship counts.

## Questions that are refused

* **Questions outside Formula 1** ("What is the capital of France?"): "I don't have the knowledge to answer
  that. ..." with no retrieval and no trace.
* **Formula 1 topics the graph does not hold** (tyres, sprints, lap times, team budgets): the same message.
* **Questions whose template returns no rows** (for example Norris in 2015): "The knowledge graph has no data
  for that question." No language model is called.
* **Prediction inputs out of range**: a missing value, or a value outside the range seen in the 1950-2024
  data, is refused with the field and its range, and no probability is shown. Races after 2024 are not in
  the data (season range 1950-2024).
* Unclear names ("Schumacher") or missing details are not refused: the assistant asks which one is meant.

## The turn log

Every chat turn and every prediction is written as one JSON line to `logs/turns.jsonl` (not committed;
set the environment variable `F1_APP_LOG` to write elsewhere). It holds the message, intent, entities,
templates, Cypher, results, prompt, answers, models, latency and token counts. API keys are never logged.
A committed sample from `eval/check_app.py` is in `eval/results/app_logs/sample_turns.jsonl`.

## Why `data/` holds 13 of the 14 tables

`data/` holds the dataset CSVs next to the Milestone 2 script. `lap_times.csv` (589,081 rows) is left out:
the graph does not use it, and Milestone 1 used lap times only in its data audit, never as a feature, because
they are post-race data. Re-running `milestone1/f1-acl.ipynb` needs the full 14-table Kaggle dataset at the
notebook's own data folder.

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | the Streamlit interface (draws only) |
| `nlu/` | Part A: intent classifiers (rule-based, deployed; MiniLM embedding), entity extraction, entity cache |
| `retrieval/` | Part B: Cypher templates, router, graph connection, Milestone 1 definitions |
| `prediction/` | Part B: saved-model scoring, SHAP/LIME, form fields, pre-fill, explanation prompt |
| `llm/` | Part C: Groq client, grounded-answer prompt, few-shot examples, explanation call, model list |
| `integration/` | Part D: chat turn, prediction form state, subgraph drawing, turn log |
| `eval/` | evaluation scripts and test sets; results in `eval/results/` |
| `tests/` | offline tests |
| `tools/` | graph check, MiniLM download, Groq model check, few-shot rows builder |
| `models/podium/` | the saved Milestone 1 model and feature table |
| `data/` | dataset CSVs and the Milestone 2 `Create_kg.py` |
| `milestone1/` | the Milestone 1 notebook with its export section |
| `wheels/` | the LIME wheel |
| `docs/` | the report and the four part write-ups |
| `.streamlit/`, `assets/` | theme and logo |
