**MILESTONE 3 · GRAPH-RAG F1 ASSISTANT**

# F1 Assistant: grounded Formula 1 answers and podium explanations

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

> **Summary.** We built a Streamlit assistant that answers Formula 1 questions from the Milestone 2 Neo4j
> graph and explains the Milestone 1 podium model's predictions.
> * **Intent:** the rule-based classifier (deployed) reaches **0.986** accuracy on a frozen 70-question test
>   set; the MiniLM embedding classifier reaches 0.843.
> * **Retrieval:** 25 parameterised Cypher templates, all 61 template checks identical to an independent
>   pandas computation; **60 of 62** question-answering items pass end to end.
> * **Language models:** four Groq models compared on the same prompts and rows. gpt-oss-120b answers every
>   zero-shot question correctly and faithfully; one prompt-layout change raised few-shot "refusal without
>   invention" from 0.571 to 0.750 (mean of four models).
> * **Prediction:** the saved Milestone 1 random forest reproduces its check values exactly (0.7274, 0.5442,
>   0.0066); SHAP and LIME are computed live; the explanation model names the three largest contributions in
>   8 of 8 cases.

*Every number in this report comes from the result files under `eval/results/`.* Milestone 1 figures are
quoted from the Milestone 1 report. Detail for each part is in the four write-ups linked below.

| Member | Part (brief's task allocation) | Write-up |
|---|---|---|
| Member 1 | Intent classification and entity extraction (sections 1.a, 1.b) | [Part A](part_a_intent_and_entities.md) |
| Member 2 | Graph retrieval, podium prediction and explanation, QA test set, error analysis (sections 2, 4) | [Part B](part_b_retrieval_and_prediction.md) |
| Member 3 | LLM layer: prompt, model comparison, zero-shot vs few-shot, metrics, before-and-after (section 3) | [Part C](part_c_llm_layer.md) |
| Member 4 | Session state and integration: cache, clarifications, log, trace, Streamlit app (section 5) | [Part D](part_d_app_and_integration.md) |

*DMET904 / CSEN 903 Advanced Computer Lab · German University in Cairo · Winter 2026 · 10 December 2026*

---

## 1. System architecture

```mermaid
flowchart LR
    MSG([Chat message]) --> PRE[1 Preprocessing<br/>intent classifier<br/>entity extraction<br/>entity cache]
    PRE --> RET[2 Retrieval<br/>parameterised<br/>Cypher templates]
    RET --> LLM[3 Language models<br/>A and B, same<br/>grounded prompt]
    LLM --> CV[4 Chat view<br/>two labelled answers<br/>retrieval trace<br/>entity cache]
    PRE -. clarify / out of scope .-> CV
    RET -. no rows: no-data message .-> CV

    PRE -- podium_prediction --> FILL[Pre-fill<br/>gray defaults]
    MAN([Manual input]) --> FILL
    FILL --> MOD[Saved Milestone 1<br/>random forest<br/>threshold 0.34]
    MOD --> XAI[SHAP and LIME<br/>computed live]
    XAI --> EXP[Explanation<br/>model]
    EXP --> PV[4 Prediction view<br/>probability, class,<br/>actual finish,<br/>plot and explanation]

    KG[(Neo4j knowledge graph<br/>Milestone 2 schema, unchanged)] --> RET
    KG -. pre-race facts, earlier races only .-> EXP
    FT[(Milestone 1<br/>feature table)] --> FILL
```

*Figure 1. The pipeline: preprocessing, retrieval, language model, interface, and the separate prediction
path. Both paths share one knowledge graph. Source: [Part D §1](part_d_app_and_integration.md); the same diagram as an
image: [images/architecture.png](images/architecture.png).*

**One question through the pipeline: "Who won the 2019 German Grand Prix?"** (QA27 in `qa_results.json`)
* **Preprocessing:** the rule-based classifier returns `race_result`; the extractor resolves the race
  "2019 German Grand Prix" and stores it in the entity cache.
* **Retrieval:** `race_classification` runs with the race id as a parameter. First row: Finish 1, Max
  Verstappen, Red Bull, Grid 2, 26.0 points, status Finished.
* **Language models:** both chosen models get the same prompt (persona, the question, intent, entities,
  rows, scope notes, task) and write the answer side by side, each labelled with its model id.
* **Interface:** the retrieval trace shows the intent, the entities, the subgraph drawing with node and edge
  tables and statements such as `(Result)-[:BY_DRIVER]->(Driver)`, the Cypher with its parameters, and the
  raw rows. The turn is logged.

**One prediction: "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th"** (QA60, case E05)
* **Preprocessing:** intent `podium_prediction`; entities driver, race and grid slot 17. The app switches to
  the prediction view.
* **Pre-fill:** grid 17 is the user's value. The other 37 fields are his real pre-race values from the
  Milestone 1 feature table, shown in gray (qualifying position 12, championship position 1, ...).
* **Model:** the saved Milestone 1 random forest (test PR-AUC 0.714, ROC-AUC 0.938, F1 0.686) gives probability
  **0.3257**, below the Milestone 1 threshold 0.34 (stored as 0.3366), so **no podium**. Actual finish: P1.
* **Explanation:** SHAP from a base value of 0.1414: recent podium rate +0.0669 pushed up; the past podium
  rate from grid 17 at this circuit −0.047 and the grid slot itself −0.046 pushed down. Three pre-race graph
  facts (earlier races only): 8 earlier starts at Interlagos with 2 wins; 7 wins in 20 earlier races of 2024;
  Red Bull classified in 0.9 of its car starts. The explanation model turns these into sentences.

| Decision | Justification |
|---|---|
| The language model never writes Cypher; every question goes through a fixed template | Brief section 2: "The language model does not write Cypher." Templates are testable (61/61 checks). |
| Out-of-scope and empty results never reach a model | A model with no rows can only invent. The refusal is fixed text, the same for every model. |
| The saved Milestone 1 model is loaded, never retrained; the threshold is Milestone 1's 0.34 (stored as 0.3366) | Brief: "Do not retrain the podium model inside the application." The app reproduces the check values 0.7274, 0.5442, 0.0066 (`eval_explanations`). |
| The prediction path reuses the same graph for its explanation facts | "Questions and predictions share one knowledge graph"; the facts come from templates restricted to `date < race date`. |
| `app.py` only draws; the logic is in `integration/` | The whole pipeline is tested offline (213 tests) and driven end to end by `eval/check_app.py` (73/73). |

## 2. Question types and examples

Nine knowledge-graph intents, plus `podium_prediction` and `out_of_scope`, make **11 intents**. Every row
of the brief's table is covered. The result is the first row returned by the template in the QA evaluation
(`eval/results/qa_results.json`), which is the gold fact.

| Brief row | Intent | Entities needed | Example | Result of the template |
|---|---|---|---|---|
| Driver performance | `driver_performance` | driver; optional season(s), circuit, race | How many wins did Hamilton have at Silverstone before 2020? (after "Lewis") | Lewis Hamilton: 13 starts, 6 wins, 9 podiums, 206.0 points |
| Constructor performance | `constructor_season_stats` | team and/or season(s) | Which team scored the most points in 1988? | McLaren: 199.0 points, 15 wins, 10 one-twos in 16 races |
| Constructor performance | `constructor_reliability` | season(s); optional team | How reliable was Williams between 2014 and 2021? | 319 starts, 266 classified (0.834), 24 mechanical failures |
| Head-to-head | `head_to_head` | two drivers; optional team, season(s) | Who finished ahead more often, Norris or Ricciardo at McLaren? | 44 shared races: Norris ahead 32, Ricciardo 12 |
| Race and circuit facts | `race_result` | race (Grand Prix + year); optional driver | Who won the 2019 German Grand Prix? | P1 Max Verstappen (Red Bull) from grid 2, 26.0 points |
| Race and circuit facts | `circuit_facts` | circuit or country; optional season(s) | How many Grands Prix has Monaco hosted? | Circuit de Monaco, Monte-Carlo: 70 races, 1950-2024 |
| Qualifying and grid | `qualifying_grid` | race, driver or season(s) | Which driver gained the most places from the grid at Monza in 2021? | the 2021 Italian GP grid with places gained per classified finisher |
| Pit stops and strategy | `pit_stops` | race or season(s); optional driver, team | What was the fastest pit stop at the 2023 Qatar Grand Prix? | 54 stops by 18 drivers; fastest 27.489 s (Oscar Piastri, lap 43) |
| Season and history | `season_history` | season(s) | Which drivers changed teams between 2020 and 2021? | 4: Sainz, Ricciardo, Vettel, Pérez |
| (required) | `podium_prediction` | driver; optional race, grid slot | Predict Norris at the 2024 Miami Grand Prix | opens the prediction view; probability 0.2306, no podium (actual P1) |
| (required) | `out_of_scope` | none | What tyres did Hamilton use at the 2021 British GP? | "I don't have the knowledge to answer that. ..." (no retrieval) |

* **Hops:** 20 of the 25 templates cross two or more hops (for example Result-Race-Season, Result-Race-Circuit,
  and Driver-Result-Race-Result-Driver in `head_to_head`).
* **More than one entity:** `head_to_head` (two drivers, team, seasons), `driver_performance` (driver,
  circuit, seasons), `race_result` (race, driver), `pit_stops` (race or season, driver or team).
* **New relative to Milestone 2:** 7 of the 11 intents.
* **Four different questions per intent:** `eval/qa_test_set.csv` (62 items; categories: 36 standard,
  10 ambiguous, 5 out of scope, 4 follow-ups, 4 prediction, 3 empty results).

## 3. Intent comparison

**Protocol** (Milestone 1 principle: decide on development data, test once):
* The **test set** (70 questions, 5 to 11 per intent, 11 out of scope) was committed **before any
  classifier code**. Its SHA-256 is checked by `eval/eval_intents.py` before every test run.
* A separate **development set** (37 questions) chose the embedding thresholds: MIN_SCORE 0.55 and
  MARGIN 0.02 (development accuracy 0.919 in round 1, 0.946 in round 2).
* **Phrasing check:** the evaluation refuses to run if a test question, masked like the examples, is within
  one word of an example (overlap ≥ 0.75). Final run: highest overlap 0.70.
* Deployment rule, fixed in advance: higher test accuracy; tie → rule-based.

| | Rule-based | Embedding (all-MiniLM-L6-v2) |
|---|---|---|
| **Accuracy** | **0.986** (69/70) | 0.843 (59/70) |
| Macro-F1 | 0.989 | 0.858 |
| Asked to rephrase | 0 | 3 |
| Accuracy on answered questions | 0.986 | 0.881 |
| Ambiguous names / follow-ups | 1.00 / 1.00 | 1.00 / 1.00 |
| Out of scope: F1 topic not in graph / non-F1 | 1.00 / 0.80 | 0.833 / 0.80 |
| Mean time per message | 0.02 ms | 3.18 ms |

*Table: `eval/results/intent_eval_results.json`.*

![Confusion matrix, rule-based](../eval/results/confusion_rule_based.png)

*Figure 2. Confusion matrix of the rule-based classifier on the frozen test set
(`eval/results/confusion_rule_based.png`). Its one error: "Who won the 2023 Tour de France?" → `race_result`.*

![Confusion matrix, embedding](../eval/results/confusion_embedding.png)

*Figure 3. Confusion matrix of the embedding classifier (`eval/results/confusion_embedding.png`). Most errors
mix up who a statistic is about: a driver, a team or the whole season.*

| Decision | Justification |
|---|---|
| **Deploy the rule-based classifier** | Higher test accuracy (0.986 vs 0.843), by the rule fixed in advance. It never asked to rephrase, needs no model in memory and every decision has a readable reason. |
| Embedding classifier: minimum score and margin, out of scope never by similarity alone | Brief 1.a. Below the minimum or margin it asks to rephrase; "out of scope" also needs the domain check to find no F1 entity or word. |
| MiniLM (all-MiniLM-L6-v2, ONNX) | Trained for sentence similarity, small, runs locally with no API call per message, deterministic. |
| The test set was run twice; both runs are kept | The phrasing audit (section 8) rephrased three embedding examples; the embedding score fell from 0.857 to 0.843, the rule-based score did not change. Run 1 is in `eval/results/test_run1_before_phrasing_fix/`. |

* **Honest note:** the same person wrote the test questions and the rules, so 0.986 is likely optimistic
  for phrasings nobody anticipated. The rule-based classifier was frozen in git after its first test run.

## 4. Language-model comparison

**Models** (Groq free plan; the four chat models the project key could use on 7 December 2026):

| Model | Family | Size | Context |
|---|---|---|---|
| `openai/gpt-oss-120b` | OpenAI gpt-oss | 120B, mixture of experts | 131K |
| `openai/gpt-oss-20b` | OpenAI gpt-oss | 20B, mixture of experts | 131K |
| `qwen/qwen3.8-27b` | Alibaba Qwen | 27B | 131K |
| `allam-2-7b` | SDAIA ALLaM | 7B | 4K |

**Same prompts, same context.** Every item is built from saved retrieval rows, so all models read identical
rows: 45 QA items with rows, 6 insufficient-context probes, and the 8 podium explanation cases. Temperature 0,
fixed seed, every response cached (`eval/results/llm/cache/`, 676 calls), so every number can be rescored
without calling a model.

**Metrics** (`eval/llm_metrics.py`):
* **Correctness:** every gold value (read from the rows, never typed) appears in the answer.
* **Faithfulness:** every number and name in the answer is in the context; one extra makes it unfaithful.
* **Refusal:** on the 7 insufficient items, the answer says the asked thing is missing; *refusal without
  invention* also requires faithfulness.
* **Explanation fidelity:** precision of the named features among the 10 strongest contributions, share of the
  top 3 named, and direction agreement.
* **Latency and tokens:** wall-clock time and the API's token counts.

**Grounded answers, zero-shot vs few-shot** (51 items per row; `eval/results/llm/run1/summary.md`):

| Model | Style | Correct | Faithful | Refusal | Refusal w/o invention | Non-answers | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | **1.000** | **1.000** | 1.000 | 1.000 | 0 | 0.752 | 702 | 101 |
| gpt-oss-120b | few | 0.977 | 1.000 | 1.000 | 1.000 | 0 | 0.778 | 1698 | 111 |
| gpt-oss-20b | zero | **1.000** | **1.000** | 1.000 | 1.000 | 0 | 0.600 | 702 | 108 |
| gpt-oss-20b | few | 0.295 | 1.000 | 0.143 | 0.143 | 36 | 0.545 | 1698 | 80 |
| qwen3.8-27b | zero | 0.932 | 0.961 | 1.000 | 1.000 | 0 | 0.878 | 696 | 67 |
| qwen3.8-27b | few | 0.955 | 0.980 | 1.000 | 1.000 | 0 | 0.663 | 1799 | 68 |
| allam-2-7b | zero | 0.705 | 0.725 | 0.857 | 0.571 | 0 | 0.452 | 773 | 93 |
| allam-2-7b | few | 0.341 | 0.235 | 0.429 | 0.143 | 0 | 0.485 | 2062 | 101 |

* **Out-of-scope refusal in the app** is the same for every model, because the pipeline refuses before any
  model is called: out of scope 5/5, empty results answered with the no-data message 3/3.
* **Zero-shot vs few-shot:** few-shot helped qwen slightly (0.932 → 0.955 correct), changed little for
  gpt-oss-120b, and **broke** gpt-oss-20b (36 of 51 answers were "I'm ready to help ...") and ALLaM (it copied
  facts from the examples; faithfulness 0.725 → 0.235). Few-shot also costs about 1,000 more input tokens.

**Podium explanations** (8 cases each, Part B's prompt v1; `run1/summary.md`):

| Model | Fidelity precision | Top 3 named | Direction agreement | Faithful | Causal pre-flag | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 0.955 | 0.833 | 1.000 | 0.875 | 0.000 | 1.661 | 2263 | 546 |
| gpt-oss-20b | 0.941 | 0.750 | 1.000 | 0.875 | 0.000 | 0.789 | 2263 | 249 |
| qwen3.8-27b | 0.881 | 0.667 | 1.000 | 0.875 | 0.000 | 0.962 | 2578 | 198 |
| allam-2-7b | 0.950 | 0.167 | 1.000 | 0.375 | 0.000 | 0.826 | 2970 | 465 |

| Decision | Justification |
|---|---|
| Statistics-desk persona, compact JSON context with scope notes, strict task | Brief 3.a: persona, context (question, intent, entities, results), task (only the context, exact numbers, insufficient context, scope, no added count or name). The scope notes give the scope sentence a source. |
| A derived total counts as an added count | "Do not add a count ... that is not in the context." A sum is not in the context. |
| The app uses **zero-shot**, models **gpt-oss-120b and qwen3.8-27b** by default | Zero-shot is as good as or better than few-shot for every model at about 40% of the input tokens; gpt-oss-120b is the best model, qwen the best of another family. The user can pick any two. |
| Explanation: **qwen3.8-27b with prompt v2** | Top 3 named 1.000, faithful 1.000, no causal pre-flag (section 7). |
| If a call fails, only "API connection error" and the direct reading of the rows | Brief 3.a; tested with the keys removed (`eval/check_app.py`). |

## 5. Qualitative sheet

* **Method:** `python -m eval.eval_llm --run run2 --sheet zero --sheet-explain v2` printed **44 items**
  (4 different questions for each of the 11 intents) with all four models' answers in the deployed settings:
  **176 answers**. The brief counts 10 intents (40 items); this project has 11, so 4 × 11 = 44.
* **Blind codes:** each item's answers appear shuffled as A-D; which model wrote which is in a separate key
  file (`qualitative_sheet_key.csv`).
* **Two raters scored alone, by hand:** fluency 1-5 (1 hard to read, 3 understandable but awkward,
  5 natural and clear) and a yes/no flag for causal language.
* `python -m eval.score_sheet --run run2` summarises the sheet.

| Model | Fluency rater 1 | Fluency rater 2 | Fluency mean | Causal flags (rater 1 / 2) | Same score | Weighted kappa |
|---|---|---|---|---|---|---|
| gpt-oss-120b | 4.61 | 4.68 | 4.65 | 0 / 0 | 0.80 | 0.628 |
| gpt-oss-20b | 4.55 | 4.41 | 4.48 | 0 / 0 | 0.50 | 0.097 |
| qwen3.8-27b | 4.95 | 4.91 | **4.93** | 1 / 0 | 0.95 | 0.738 |
| allam-2-7b | 2.57 | 2.66 | 2.61 | 1 / 1 | 0.86 | 0.895 |

*Table: `eval/results/llm/run2/qualitative_summary.md`.*

* The raters agree closely: weighted kappa **0.904** over all 176 answers, the same score for 137, and never
  more than one point apart.
* qwen3.8-27b reads most naturally; all 20 answers Rater 1 scored 1 or 2 are ALLaM's.
* gpt-oss-20b's low kappa is not disagreement: almost all its scores are 4 or 5, and kappa is unstable when
  nearly every score falls in two neighbouring values.
* Causal language was flagged twice, never by both raters for a deployed setting.

## 6. Error analysis by stage

Pipeline stages from the QA evaluation (62 items); language-model stages from the zero-shot run (51 answers
per model). An answer that adds a number or name not in the context is a **hallucination**; one that uses
only context facts but answers wrongly **misread the rows**.

| Stage | Pipeline (QA set) | gpt-oss-120b | gpt-oss-20b | qwen3.8-27b | allam-2-7b |
|---|---|---|---|---|---|
| intent | 2 of 62 | | | | |
| entity | 0 | | | | |
| query | 0 | | | | |
| retrieval | 0 (the 3 empty items correctly have no rows) | | | | |
| the model misread the rows | | 0 | 0 | 1 | 5 |
| hallucination | | 0 | 0 | 2 | 14 |

*Sources: `eval/results/qa_results.json`, `eval/results/llm/run1/summary.md`.*

| Stage | Item | What happened |
|---|---|---|
| intent | QA23/QA24 "Compare Senna and Prost in the races they both started" | "Senna" is ambiguous (Ayrton, Bruno), so the classifier sees one driver and picks `driver_performance`, not `head_to_head`. The frozen classifier is not patched to pass the test; with full names it is correct. |
| misread the rows | QA35 (ALLaM) | Names Verstappen as gaining the most places; he retired. The rows give Bottas, +16. |
| misread the rows | QA41 (ALLaM) | Credits the 27.489 s stop to Tsunoda; the rows give Piastri. |
| hallucination: added count | QA43 (qwen) | "a combined total of 89 pit stops": 47 + 42 is not in the rows. |
| hallucination: invented fact | QA29 (ALLaM) | Adds Alex Albon to the 2021 Abu Dhabi retirements. |
| hallucination: outside knowledge | probe P02 (ALLaM) | Invents a 2021 British sprint result; the rows hold the Grand Prix only. The other models say the sprint is not in the results. |

* Detail: [Part B §4](part_b_retrieval_and_prediction.md), [Part C §10](part_c_llm_layer.md).

## 7. Before and after

**Step 1: zero-shot vs few-shot** on the same models and rows (section 4). **Step 2: the weakest metric of the
first run** was *refusal without invention in the few-shot style* (mean 0.571). The cause: the examples sat in
the same message as the real context.

**Improvement 1: the same three examples as earlier chat turns** (the last message is then exactly the
zero-shot message). Rerun on the same 51 items × 4 models (`run2/summary.md`):

| Model | Refusal w/o invention: few → few_chat | Correct | Faithful | Non-answers |
|---|---|---|---|---|
| gpt-oss-120b | 1.000 → 1.000 | 0.977 → 1.000 | 1.000 → 1.000 | 0 → 0 |
| gpt-oss-20b | 0.143 → **1.000** | 0.295 → **1.000** | 1.000 → 0.961 | 36 → 0 |
| qwen3.8-27b | 1.000 → 1.000 | 0.955 → 0.955 | 0.980 → 0.980 | 0 → 0 |
| allam-2-7b | 0.143 → 0.000 | 0.341 → 0.205 | 0.235 → 0.157 | 0 → 0 |
| **mean** | **0.571 → 0.750** | 0.642 → 0.790 | 0.804 → 0.775 | 36 → 0 |

* It fixes the failure it was aimed at (gpt-oss-20b), but not ALLaM, which still blends example facts into
  its answers. Zero-shot remains as good or better for every model, so the app stays zero-shot.

**Improvement 2: explanations name the three largest contributions first** (one changed instruction,
`TASK_V2`; same context and rules):

| Model | Top 3 named: v1 → v2 | Fidelity precision | Faithful | Output tokens |
|---|---|---|---|---|
| gpt-oss-120b | 0.833 → 0.958 | 0.955 → 0.903 | 0.875 → 1.000 | 546 → 601 |
| gpt-oss-20b | 0.750 → 0.917 | 0.941 → 0.926 | 0.875 → 0.875 | 249 → 468 |
| qwen3.8-27b | 0.667 → **1.000** | 0.881 → 0.948 | 0.875 → **1.000** | 198 → 200 |
| allam-2-7b | 0.167 → 0.250 | 0.950 → 0.688 | 0.375 → 0.250 | 465 → 461 |

* Top 3 named improves for every model; the app uses prompt v2 with qwen3.8-27b.

## 8. Improvements

### 8.1 One issue in full: the "actual finish" used the wrong Milestone 1 definition

* **Issue.** The prediction view shows the driver's real result. It first said "Not classified" unless the
  status was "Finished" or "+n Laps". That is Milestone 1's *finished* group (§2.5), not its definition of a
  classified finish (§1.4: `positionText` is a number; a letter means R retired, D disqualified, E excluded,
  W withdrawn, F did not qualify, N not classified).
* **How it was found.** A user question in testing: when should "Not classified" appear? Checking the two
  definitions on all 26,759 results showed they disagree on **695**: **671** drivers retired late but were
  classified (Pérez, 2024 Azerbaijan GP, last-lap crash: status "Retired", officially **P17**) and **24**
  finished too many laps down to be classified.
* **Fix.** The card now follows §1.4 (`prediction/prefill.py`, `finish_text`): "P17", or "Retired (Collision),
  ranked P18". The reliability template keeps §2.5, which is what "classified" means in the reliability
  figures; the Part B definitions table says so. The podium flag (`positionOrder ≤ 3`, the Milestone 1
  target) is unchanged. A test checks Baku 2024, Senna at Monza 1988 and Monaco 2024.
* **Effect.** The explanation prompt never contained the actual finish, so no explanation or score changed.
  The committed `explanation_cases.json` still shows the older labels for E06 and E08 (Part D, problem 10).

### 8.2 Other issues found and fixed

| Issue | Fix | Part |
|---|---|---|
| **Phrasing rule broken.** One embedding example matched test question T58 word for word once masked; two were one word from T08 and T39. | The three examples were rephrased, thresholds re-chosen on the development set (unchanged), the test rerun once; both runs are reported (0.857 → 0.843). | A |
| **Frozen test set and line endings.** Normalising the repository's line endings would have changed the test file's bytes, so a fresh clone would refuse `--test`. | `eval/intent_test_set.csv` is marked `-text` in `.gitattributes`; its SHA-256 is unchanged. Verified on a fresh clone: 0.986 / 0.843. | A |
| **Entity cache collected every old entity.** In a long chat, "2021?" kept a team and a Grand Prix from older questions and answered something else. | The cache holds the last question's entities; a follow-up still keeps the slots it does not name ("Store the last identified entities"). Classification unchanged; QA still 60/62 with identical rows. | D (Part A files) |
| **A second race question answered the first race.** "Who won the 2021 Monaco Grand Prix?" after the 2019 German GP returned the German GP. | A question that names its own race no longer takes the cached one. | D (Part A files) |
| **Scorer too strict or too loose.** Possessives ("Ricciardo's") and "Red Bull Racing" counted as invented names; thin-space thousands read as two numbers; "Elo" matched inside "below"; QA29's gold rule included drivers who did not retire. | Fixed by reading every flagged answer; the whole cache rescored without new calls. | C |
| **Few-shot non-answers.** gpt-oss-20b replied "I'm ready to help" 36 times. | Examples as chat turns (section 7). | C |
| **Out-of-range values were dropped, not refused** by Streamlit's widget limits. | Ranges moved to the help text; the app's own check refuses with the field and its range. | D |
| **"Nobody changed teams" read as no data**; pole questions returned the whole grid. | `team_changes` returns a row with count 0; `race_grid` filters on grid slot 1. | B |
| An organisation id appeared in a logged API error. | The log redacts it; `check_app` fails if one is written. | D |

## 9. Remaining limitations

* **Rule-based coverage.** Questions phrased very differently from the patterns can be misrouted; bare shared
  surnames always ask ("Senna", "Schumacher"); forenames alone ("Max") are not recognised.
* **Head-to-head with an ambiguous surname** (QA23/QA24) stays a known failure: the classifier is frozen.
* **Points are Grand Prix points only** (sprints are not in the graph), so totals from 2021 can be lower than the
  official ones.
* **Automatic LLM scoring is pattern-based:** it checks numbers and names, not meaning; explanation fidelity
  depends on alias lists for 38 features.
* **Free-plan limits:** several predictions within a minute can exceed qwen's 8,000 tokens a minute; the user
  then sees "API connection error" and Part B's text. qwen3.8-27b is a Groq preview model and may be withdrawn.
* **Prediction:** the form checks each value's range, not consistency between values; races after 2024 are not
  in the data; for a race not in the data, the grid-derived features cannot be re-read when the grid changes.
* **One run per configuration**, no confidence intervals; one process with in-memory sessions.
* Further work: count an ambiguous surname as a driver mention when classifying; add sprint results to the
  graph (a schema extension, not allowed here); a model-graded faithfulness check alongside the rules.

## 10. The interface

A Streamlit application with two views (`app.py`), switched from the sidebar.

| View | What the user can do (brief section 5) | Checked by |
|---|---|---|
| Chat | Ask a question and see the history, including clarifying questions, in one thread | `check_app`: "Hamilton" → "Which driver ...?" → "Lewis" → answer |
| Chat | Choose two models; both answers side by side, each labelled with its model id; failures show only "API connection error" and the direct reading | `check_app`, with and without keys |
| Chat | Retrieval trace: intent and entities; subgraph drawing, node and edge tables and relationship statements for graphical results, the value otherwise; Cypher and parameters; raw results | `check_app`, `test_subgraph_drawing_and_tables` |
| Chat | Out-of-domain refusal with no trace | `check_app`: "capital of France", "What tyres ..." |
| Chat | The entity cache in the sidebar, so "And in 2020?" visibly reuses the driver | `check_app`: Sainz 2019 → "And in 2020?" |
| Prediction | Arrive pre-filled from the chat (gray defaults) or enter features; refused values give no probability | `check_app`, `test_refused_values_return_no_probability` |
| Prediction | Probability, predicted class, actual finish; SHAP plot beside the language-model explanation; LIME below | `check_app` |

* `python -m eval.check_app` drives the real app (real graph, real models) through every row: **73/73**
  (`eval/results/app_logs/check_app.md`).
* There is no screenshot upload, photo or voice input, and no generated-chart path.

![Clarification, then two labelled answers](images/01_clarification_and_two_answers.png)

*Figure 4. "Hamilton" matches two drivers, so the assistant asks; after "Lewis" both models answer side by side,
each labelled with its model id. The sidebar shows the entity cache (`docs/images/01_clarification_and_two_answers.png`).*

![Retrieval trace with the subgraph](images/02_retrieval_trace_subgraph.png)

*Figure 5. The retrieval trace of "Who won the 2019 German Grand Prix?": intent, entities, the subgraph drawing, the
node and edge tables and the relationship statements. The Cypher and parameters and the raw results are in the other
two tabs (`docs/images/02_retrieval_trace_subgraph.png`).*

![Entity cache after a follow-up](images/04_entity_cache_follow_up.png)

*Figure 6. "And in 2020?" keeps the driver and replaces the season; the sidebar cache shows Carlos Sainz and 2020
(`docs/images/04_entity_cache_follow_up.png`).*

![Out-of-scope refusal](images/03_out_of_scope_refusal.png)

*Figure 7. An out-of-domain question gets the refusal with no retrieval trace, and the cache is unchanged
(`docs/images/03_out_of_scope_refusal.png`).*

![Prediction view pre-filled from the chat](images/05_prediction_prefilled.png)

*Figure 8. "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th" opens the prediction view: the grid
slot from the message in normal colour, every other field a gray default (his real pre-race values)
(`docs/images/05_prediction_prefilled.png`).*

![Prediction result](images/06_prediction_result.png)

*Figure 9. After Predict: probability 32.6%, class no podium, actual finish P1, and the SHAP plot beside the
explanation by qwen3.8-27b; LIME and the graph facts are under "Details" (`docs/images/06_prediction_result.png`).*

![SHAP waterfall, Verstappen 2024 British GP](../eval/results/explanation_plots/E02_shap.png)

*Figure 10. The SHAP plot the prediction view shows, for the Milestone 1 worked example: Verstappen, 2024
British GP, started P4, p = 0.544 (`eval/results/explanation_plots/E02_shap.png`; LIME in `E02_lime.png`).*

## Appendix: where each number comes from

| Numbers | Command | Result file |
|---|---|---|
| Graph: 51,113 nodes, 163,510 relationships | `python tools/check_graph.py` | printed, `GRAPH_OK` |
| Templates 61/61 | `python -m eval.check_templates` | `eval/results/template_checks.json` |
| Intent accuracy, macro-F1, confusion matrices | `python -m eval.eval_intents --test` | `eval/results/intent_eval_results.json`, `confusion_*.png` |
| QA 60/62, error stages | `python -m eval.eval_qa` | `eval/results/qa_results.json` |
| Check values 0.7274 / 0.5442 / 0.0066, explanation cases | `python -m eval.eval_explanations` | `eval/results/explanation_cases.json`, `explanation_plots/` |
| LLM metrics, before-and-after | `python -m eval.eval_llm --run run1 --score-only --score-styles zero,few --score-explain v1`; `--run run2 --score-only` | `eval/results/llm/run1/summary.md`, `run2/summary.md` |
| Qualitative sheet | `python -m eval.score_sheet --run run2` | `eval/results/llm/run2/qualitative_summary.md` |
| App 73/73 | `python -m eval.check_app` | `eval/results/app_logs/check_app.md` |
| Milestone 1 model: random forest, test PR-AUC 0.714, ROC-AUC 0.938, F1 0.686; threshold 0.34 (stored 0.3366) | Milestone 1 notebook | Milestone 1 report |
