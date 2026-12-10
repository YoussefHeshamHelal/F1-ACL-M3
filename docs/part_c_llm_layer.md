# Part C: the language-model layer (brief section 3) and its evaluation (section 6)

This part covers the grounded-answer prompt, the model comparison, zero-shot vs
few-shot, the evaluation metrics and the before-and-after improvement. It also adds the language-model
call that writes Part B's podium explanation.

Code: `llm/` (client, prompt, few-shot examples, explanation call). Evaluation: `eval/eval_llm.py` and
`eval/llm_metrics.py`, with `eval/llm_gold.json` and `eval/llm_probes.csv`; results in `eval/results/llm/`.
Tests: `tests/test_llm.py` (offline: no model and no Neo4j are needed).

## 1. Where the language model sits

```
message ─► Part A: intent + entities (+ entity cache) ─► Part B: Cypher template on the graph ─► rows
                                                                                                │
   out of scope ─► refusal message, no retrieval, no model                                      │
   no rows      ─► "The knowledge graph has no data for that question.", no model               │
                                                                                                ▼
                        llm/answer.py: PERSONA + CONTEXT (question, intent, entities, rows, scope) + TASK
                                                                                                │
                        llm/client.py: one Groq call per chosen model, never raises             │
                              ok ─► the model's sentence                                        │
                          failed ─► "API connection error" + direct reading of the rows ◄───────┘
```

The model only turns retrieved rows into sentences. It never writes Cypher, never sees anything but the
retrieved context, and is never called when there is nothing to ground the answer in.

## 2. The models compared

The brief: "Compare at least three models on the same prompts and the same retrieved context. Mix families
and sizes. ... free tiers ... are enough". Provider: **Groq** (free plan). `tools/check_groq.py` lists the
models the key can use. On 7 December 2026 the project key could use four chat models; the Llama models
were not available to it, so all four were compared:

| Model id | Developer / family | Size | Context | Free-plan limits (as Groq reported them) |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | OpenAI gpt-oss | 120B, mixture of experts (about 5B active) | 131K | 1,000 requests a day, 8K tokens a minute, 200K tokens a day |
| `openai/gpt-oss-20b` | OpenAI gpt-oss | 20B, mixture of experts (about 4B active) | 131K | same |
| `qwen/qwen3.8-27b` | Alibaba Qwen | 27B | 131K | same (a Groq *preview* model) |
| `allam-2-7b` | SDAIA ALLaM | 7B | **4K** | 7,000 requests a day, 6K tokens a minute |

Three families, sizes from 7B to 120B. Every call uses temperature 0 and a fixed seed; the gpt-oss models
use low reasoning effort (their reasoning tokens are counted in the output tokens).

**The key stays out of the repository.** It is read from `.env` (`GROQ_API_KEY=...`), which is in
`.gitignore`. Nothing prints or logs it; a test checks that a failed call's record does not contain it.
Further keys may follow as `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ...: when a model reaches its daily limit on
one key, the client moves that model to the next key (`llm/client.py`). The log records only the key's slot
number (1, 2, ...), never the key.

## 3. The grounded-answer prompt (`llm/answer.py`)

The brief asks for three parts. All three are built from Part A and Part B objects, nothing is typed by hand.

**Persona** (system message). The brief: "It is highly recommended to change the persona to a more
meaningful one."

> You are the statistics desk of a Formula 1 fan website. You answer fans' questions only from the race
> records you are given, like a careful sports statistician: friendly, short and exact.

It matches the voice of Part B's explanation persona (the same site's race-data analyst).

**Context** (compact JSON): the user's question; for a follow-up, the previous question and a note that
unnamed entities were kept from it; for an answer to a clarifying question, the original question and the
reply ("Lewis"); the detected intent; the extracted entities (as shown in the interface); every template
result with a one-line description of what it answers, its columns and its rows; and the scope notes of
those templates (Part B, `retrieval/definitions.py`). Rows are sent as a column list plus value lists, which
takes about 40% fewer characters for the rows than one dictionary per row (12% of the whole context). Long decimals are rounded to 3 places.

Example (QA05, the follow-up "And in 2020?" after "Points scored by Max Verstappen in 2021"):

```
{"question":"And in 2020?","conversation":"This is a follow-up. The previous question was: \"Points scored
by Max Verstappen in 2021\". Entities the follow-up did not name were kept from it.","intent":
"driver_performance","entities":{"driver":"Max Verstappen","season":"2020"},"results":[{"template":
"driver_stats","describes":"A driver's points, wins, podiums, ...","columns":["Driver","Races_Started",
"Points",...],"rows":[["Max Verstappen",17,214.0,2,11,1,5,7.12,1,2020,2020]]}],"scope_notes":["Grand Prix
results 1950-2024 ... sprint races are not included ...", "Points are Grand Prix points only ...", ...]}
```

**Task.** Each rule of the brief is a line of the task:

| Brief (section 3.a) | Task line |
|---|---|
| "answer using only the context" | Use only the facts in the results. Do not use your own knowledge of Formula 1, even if you think the results are incomplete or out of date. |
| "quote numbers exactly" | Quote every number exactly as it appears in the results (a rate such as 0.834 may be written as 83.4%). Do not calculate new totals, differences or averages. |
| "say when the context is insufficient" | If the results do not contain what the question asks, say that the knowledge graph results do not contain it, and give only the related facts that are there. |
| "state the scope of the figures" | Finish with one short sentence on the scope of the figures, based on the scope notes. |
| "Do not add a count or a name that is not in the context" | Do not add a count, a name, a race or a season that is not in the context. |
| "conversational but precise"; follow-ups via the entity cache | Answer for a Formula 1 fan in 1 to 3 short sentences; the entities may come from earlier in the conversation. |

gpt-oss-120b's answer to QA05: "Max Verstappen scored 214.0 points in the 2020 season. These figures cover
only Grand Prix points and do not include any sprint race points."

### Prompt styles

| Style | What changes | Used for |
|---|---|---|
| `zero` | persona + context + task | the zero-shot run, and the app (section 9) |
| `few` | 3 worked examples inside the same message, before the context | the few-shot run (first run) |
| `few_chat` | the same 3 examples as earlier chat turns (an example context, then its answer); the last message is exactly the zero-shot message | the before-and-after improvement (section 8) |

**The worked examples** (`llm/fewshot.py`): one per behaviour the task asks for.

| # | Question | Shows |
|---|---|---|
| F1 | Who were the top three drivers in the 2016 standings? | a ranked list from two templates, the points scope |
| F2 | What was Fernando Alonso's result at the 2012 European Grand Prix? | one row, numbers quoted exactly |
| F3 | What was Kimi Räikkönen's fastest lap at the 2012 Abu Dhabi Grand Prix? | rows that do not answer the question (his result, not his lap times): say so, give only the related facts |

* Their rows come from the real graph through the same pipeline (`tools/build_fewshot_rows.py` writes
  `llm/fewshot_rows.json`).
* None of them is an evaluated question. After masking, the highest token overlap with the QA test set and
  the intent test and development sets is 0.64, below Part A's 0.75 rule.
* Every number and name in the example answers is in their rows; a test checks this with the same
  faithfulness scorer as the evaluation.

## 4. When a call fails

The brief: "If a call fails, the interface shows only 'API connection error'. The answer then falls back to
a direct reading of the retrieved results". And for the chat: "If the key is missing or the call fails, both
columns still show the wording taken from the retrieved results".

* `GroqClient.chat` never raises. A missing key, no network, a timeout, a rate limit, a refused request
  (for example a prompt longer than ALLaM's 4K context) and an empty answer all return `ok=False` with an
  `error_kind` for the log. `user_message` is then exactly "API connection error".
* `llm.answer.answer()` then returns `direct_reading(context)`: the retrieved rows read out as
  "column: value" lines (at most 10 rows) followed by the scope notes. No model is involved.
* The app uses a 30-second timeout and no retries, so a failure shows quickly. The evaluation retries rate
  limits, because it must finish.

## 5. The podium explanation call (`llm/explanation.py`)

Part B builds the facts and the prompt (`prediction/explain.py`: feature values, top 5 positive and top 5
negative SHAP contributions, LIME rules, Milestone 1 global SHAP findings, and pre-race graph facts from
races strictly before the scored race). `explain()` sends that prompt to the explanation model. On failure
the interface shows "API connection error" and Part B's `fallback_text` gives the same facts as sentences.

## 6. How the models were evaluated (`eval/eval_llm.py`)

**Same prompts, same context.** Every item is built from saved retrieval results, so every model and every
prompt style reads identical rows:

| Part | Items | Source |
|---|---|---|
| Grounded answers | 45 QA items: every QA test item that reached retrieval with rows (8 driver, 5 team, 4 reliability, 5 head-to-head including QA24, 5 race, 4 circuit, 5 qualifying, 4 pit stops, 5 season) | `eval/results/qa_results.json` (Part B; the gold facts are "the results returned by the correct template at evaluation time") |
| Insufficient context | 6 probes + QA24 | `eval/llm_probes.csv`: the rows of a QA item under a question they cannot answer (tyres, a sprint winner, team spending, a lap time, laps led, a team principal). QA24 is kept as the pipeline produced it: Senna's career only, for a Senna-vs-Prost question. |
| Podium explanations | 8 cases (3 predicted podiums, 5 not) | Part B's `eval/results/explanation_cases.json` |

* Two QA items were added for Part C: **QA61** (pit stops, a driver's fastest stop in a season) and
  **QA62** (head-to-head, Vettel vs Leclerc at Ferrari). Pit stops had only 3 answered items (QA44 is the
  empty one) and head-to-head only 3 correct ones (QA23/QA24 fail at the intent stage), and the qualitative
  sheet needs 4 per intent. They went through Part B's `eval_qa` on Neo4j: the QA set is now 62 items,
  60 pass, and the rows of the 60 earlier items are unchanged.
* **Out-of-scope and empty-result questions never reach a model.** The pipeline refuses them itself, so
  their refusal rate is the same for every model and is reported once: out of scope 5/5, empty results
  answered with the no-data message 3/3. The probes measure each model's own refusal instead.

**Metrics** (`eval/llm_metrics.py`, brief section 6):

| Metric | How it is scored automatically |
|---|---|
| Answer correctness | `eval/llm_gold.json` names the column (and row rule: first row, all rows, "Finish = R", the row with the most places gained, ...) that answers each question; **the values are read from the rows**, never typed. Correct = every gold value is in the answer. Numbers may be rounded as a person would (291.0 → 291; 0.834 → 83.4% or 83%); a driver may be named by surname; "no drivers" answers a count of 0. Fact recall = the share found. |
| Faithfulness | Every number in the answer must be a value of the context (or that value rounded, or as a percentage), and every driver, team, circuit or country name that Part A's extractor finds must be in the context (any form of the same name: surname, possessive, "Red Bull Racing" for Red Bull). One extra number or name makes the answer unfaithful. |
| Out-of-scope refusal | On the 7 insufficient items: one sentence says the asked thing is missing (a negation and the asked thing, e.g. "tyre", in the same sentence). A scope sentence about something else ("sprint races are not included") does not count. *Refusal without invention* also requires the answer to be faithful. |
| Explanation fidelity | Features the explanation names (by label or a plain alias, e.g. "starting from pole" = starting grid slot) are compared with the case's own top contributions: precision = named features that are among the 10 strongest contributions; top-3 named = share of the 3 largest contributions (by size) that are named; direction agreement = named features said to push the estimate the right way. |
| Causal language | An automatic pre-flag ("caused", "because of his", "led to", "guarantees", ...). The official flag is the raters' column on the qualitative sheet. |
| Latency, tokens | Wall-clock time of the API call; input and output tokens from the API's usage figures. |

The scorer was checked by reading every answer it marked wrong (section 10 lists what that found).

**Free-plan limits.** One thread per model keeps it under its tokens-per-minute limit and waits when Groq
asks. At a daily limit the client moves the model to the next key in `.env`; only when every key is spent
does the model stop for the day. The whole evaluation took 676 calls: 667 were answered on key slot 1 and 9 on key slot 2 (gpt-oss-20b 5,
qwen3.8-27b 4), after slot 1 reached the daily token limit of those two models. A model answers the same
whichever key is used; the slot of every call is in the cache. Every response is cached in
`eval/results/llm/cache/` (one JSONL file per model, with the exact messages and settings), so a rerun never
repeats a call and every number can be recomputed with `--score-only`.

## 7. Results of the first run (`eval/results/llm/run1/`)

Grounded answers, 51 items per model and style (45 QA + 6 probes); no call failed:

| Model | Style | Correct | Fact recall | Faithful | Refusal | Refusal without invention | Non-answers | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.75 | 702 | 101 |
| gpt-oss-120b | few | 0.977 | 0.989 | 1.000 | 1.000 | 1.000 | 0 | 0.78 | 1698 | 111 |
| gpt-oss-20b | zero | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0.60 | 702 | 108 |
| gpt-oss-20b | few | 0.295 | 0.295 | 1.000 | 0.143 | 0.143 | 36 | 0.55 | 1698 | 80 |
| qwen3.8-27b | zero | 0.932 | 0.956 | 0.961 | 1.000 | 1.000 | 0 | 0.88 | 696 | 67 |
| qwen3.8-27b | few | 0.955 | 0.979 | 0.980 | 1.000 | 1.000 | 0 | 0.66 | 1799 | 68 |
| allam-2-7b | zero | 0.705 | 0.783 | 0.725 | 0.857 | 0.571 | 0 | 0.45 | 773 | 93 |
| allam-2-7b | few | 0.341 | 0.428 | 0.235 | 0.429 | 0.143 | 0 | 0.48 | 2062 | 101 |

Podium explanations, 8 cases per model (Part B's prompt):

| Model | Fidelity precision | Top 3 named | Direction agreement | Faithful | Causal pre-flag | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 0.955 | 0.833 | 1.000 | 0.875 | 0.000 | 1.66 | 2263 | 546 |
| gpt-oss-20b | 0.941 | 0.750 | 1.000 | 0.875 | 0.000 | 0.79 | 2263 | 249 |
| qwen3.8-27b | 0.881 | 0.667 | 1.000 | 0.875 | 0.000 | 0.96 | 2578 | 198 |
| allam-2-7b | 0.950 | 0.167 | 1.000 | 0.375 | 0.000 | 0.83 | 2970 | 465 |

**Reading the first run**

* **gpt-oss-120b and gpt-oss-20b** answered every zero-shot question correctly and faithfully and refused
  every insufficient item without inventing anything.
* **qwen3.8-27b** is close behind. Two of its three misses add things up even though the task forbids it:
  "a combined total of 89 pit stops" for Red Bull 2022 (the rows give 47 and 42) and "78 Grand Prix races" at
  US circuits (also naming only 3 of the 12 circuits). The third (QA22) gives "75 of their 100 shared starts"
  without the 25 for Bottas, which the strict rule counts as incomplete.
* **allam-2-7b** (7B, 4K context) misreads and invents: it says Leclerc had "1 podium" in 2022 (the rows
  say 11), names Tsunoda for Piastri's fastest stop, adds "Alex Albon" to the Abu Dhabi 2021 retirements,
  and on the sprint probe invents a sprint result with "Renault". One of its explanations repeats the same
  sentence until the output limit.
* **Zero-shot vs few-shot** (the brief's comparison, same models and rows): few-shot helped qwen slightly
  (correctness 0.932 → 0.955, faithfulness 0.961 → 0.980) and changed little for gpt-oss-120b (one strict
  miss, QA22), but it **broke the two others**: gpt-oss-20b answered "I'm ready to help with your Formula 1
  statistics question. Just let me know what you'd like to know!" to 36 of 51 prompts (correctness 1.00 →
  0.295), and ALLaM copied the examples (Alonso, "the 2012 season" for a 2022 question, and the "results do
  not include ..." sentence of example F3 into answers that did contain the facts; faithfulness 0.725 →
  0.235). Few-shot also costs about 1,000 more input tokens per call (about 700 → 1,700).
* **Explanations**: direction is always right where it can be checked, and no automatic causal flag
  remains. The weakest explanation number is **top-3 named** (0.83 / 0.75 / 0.67 / 0.17): the explanations
  often leave out one of the three largest contributions, usually "past podium rate from this grid slot at
  this circuit" or "team's points share".

## 8. Before and after

The brief: "pick the weakest metric on your first run ..., apply an improvement such as a prompt change,
few-shot examples, or better entity extraction, rerun, and record both numbers."

**Weakest metric on the first run: refusal without invention in the few-shot style** (mean over the four
models 0.57), with few-shot correctness (0.64) and explanation top-3 named (0.60) next. Both few-shot
problems have one cause: the examples sit in the same message as the real context, so gpt-oss-20b read the
message as an introduction and ALLaM blended the example facts into its answer.

### Improvement 1: few-shot examples as chat turns (prompt layout)

The same three examples become earlier turns of the conversation (user: an example context; assistant: its
answer). The last message is then exactly the zero-shot message, so the model knows which context to answer.
Nothing else changes (same models, rows, persona and task).

| Model | Refusal without invention: few → few_chat | Correct | Faithful | Non-answers |
|---|---|---|---|---|
| gpt-oss-120b | 1.000 → 1.000 | 0.977 → 1.000 | 1.000 → 1.000 | 0 → 0 |
| gpt-oss-20b | 0.143 → 1.000 | 0.295 → 1.000 | 1.000 → 0.961 | 36 → 0 |
| qwen3.8-27b | 1.000 → 1.000 | 0.955 → 0.955 | 0.980 → 0.980 | 0 → 0 |
| allam-2-7b | 0.143 → 0.000 | 0.341 → 0.205 | 0.235 → 0.157 | 0 → 0 |
| **mean of the four** | **0.571 → 0.750** | 0.642 → 0.790 | 0.804 → 0.775 | 36 → 0 |

All 204 calls ran (51 items × 4 models); the free plan's daily token limit stopped three models on the first
day, and the remaining 32 calls were answered on a second key (section 6). Results:

* it **fixes the failure it was aimed at**: gpt-oss-20b gives no non-answers (36 → 0), its correctness goes
  from 0.295 to 1.000 and it refuses every insufficient item without inventing (0.143 → 1.000);
  gpt-oss-120b is perfect again (QA22 now gives both counts);
* qwen is unchanged;
* gpt-oss-20b's two unfaithful answers are the kind section 10 describes: it adds 47 + 42 = 89 pit stops for
  Red Bull (QA43), and gives the team-changes answer a "1950-2024" range that is not in that template's scope
  notes (QA48);
* **it does not help ALLaM**, which still blends the example facts into its answers ("In the 2019 season,
  Lewis Hamilton finished 1st in the 2019 British Grand Prix" for a question about Silverstone wins before
  2020). A 7B model with a 4K context copies whatever facts are nearest; no layout of the examples stopped it.
* Zero-shot is as good as or better than few-shot for three of the four models. For qwen3.8-27b, few-shot is
  one answer better (correct 0.932 → 0.955, faithful 0.961 → 0.980, the same in both few-shot layouts), at
  2.6 times the input tokens (696 → 1,799). The app uses one style for every model: zero-shot is the best for
  both gpt-oss models, one answer behind for qwen, and far better than few-shot for ALLaM (section 9).

### Improvement 2: explanations name the three largest contributions first (prompt change)

Part B's explanation task gets one changed instruction ("First name the three features with the largest
contributions in size (up or down), each with its contribution in percentage points ..."); the context and
the rules are unchanged (`prediction/explain.py`, `TASK_V2`).

| Model | Top 3 named: v1 → v2 | Fidelity precision | Faithful | Direction agreement | Output tokens |
|---|---|---|---|---|---|
| gpt-oss-120b | 0.833 → 0.958 | 0.955 → 0.903 | 0.875 → 1.000 | 1.000 → 1.000 | 546 → 601 |
| gpt-oss-20b | 0.750 → 0.917 | 0.941 → 0.926 | 0.875 → 0.875 | 1.000 → 1.000 | 249 → 468 |
| qwen3.8-27b | 0.667 → 1.000 | 0.881 → 0.948 | 0.875 → 1.000 | 1.000 → 1.000 | 198 → 200 |
| allam-2-7b | 0.167 → 0.250 | 0.950 → 0.688 | 0.375 → 0.250 | 1.000 →  | 465 → 461 |

* **Top 3 named improves for every model** (mean 0.604 → 0.781), and qwen names all three in 8 of 8 cases.
* qwen and gpt-oss-120b add nothing in all 8 (faithful 0.875 → 1.000).
* The cost: gpt-oss-120b's precision drops slightly (0.955 → 0.903) because it now lists more features, and
  gpt-oss-20b writes almost twice as many tokens. ALLaM gets worse on precision and faithfulness; its
  direction could not be checked because it no longer said which way a feature pushed.
* The app uses version 2 (section 9).

## 9. What the app uses

Chosen by the rules agreed before the evaluation, from the numbers above:

| Setting | Choice | Why |
|---|---|---|
| Grounded-answer prompt | **zero-shot** (`llm.answer.DEFAULT_STYLE`) | Zero-shot is as good as or better than few-shot for three of the four models. For qwen3.8-27b, few-shot is one answer better (correct 0.932 → 0.955, faithful 0.961 → 0.980, the same in both few-shot layouts), at 2.6 times the input tokens (696 → 1,799). The app uses one style for every model: zero-shot is the best for both gpt-oss models, one answer behind for qwen, and far better than few-shot for ALLaM. |
| The two models shown when the chat opens | **gpt-oss-120b** and **qwen3.8-27b** (`llm.models.DEFAULT_PAIR`) | the best model overall (every zero-shot answer correct and faithful) and the best model of another family; the user can pick any two of the four |
| Explanation prompt | **version 2** (`prediction.explain.PROMPT_VERSION`) | names the three largest contributions more often for every model |
| Explanation model | **qwen3.8-27b** (`llm.models.EXPLANATION_MODEL`) | the best explanation fidelity with nothing added and no causal wording (top 3 named 8/8, faithful 8/8). It is a Groq preview model; if it is withdrawn, the explanation falls back to Part B's text, and `EXPLANATION_MODEL` can be set to gpt-oss-120b (top 3 named 0.958 with version 2) |

## 10. Error analysis by stage

The brief: "group failures by stage (intent, entity, query, the model misread the rows, hallucination) and
show examples." Part B's stages come from the QA evaluation (62 items); the language-model stages are
counted per model in the zero-shot run (51 answers each), by a fixed rule: an answer that adds a number or
name not in the context is a **hallucination**; one that uses only context facts but gives a wrong or
incomplete answer, or does not say that the rows lack the asked thing, **misread the rows**.

| Stage | Pipeline (QA set) | gpt-oss-120b (zero-shot, of 51) | gpt-oss-20b (zero-shot, of 51) | qwen3.8-27b (zero-shot, of 51) | allam-2-7b (zero-shot, of 51) |
|---|---|---|---|---|---|
| intent | 2 of 62 (QA23, QA24) |  |  |  |  |
| entity | 0 |  |  |  |  |
| query | 0 |  |  |  |  |
| retrieval | 0 (the 3 empty items correctly have no rows) |  |  |  |  |
| the model misread the rows |  | 0 | 0 | 1 | 5 |
| hallucination |  | 0 | 0 | 2 | 14 |

Examples:

| Stage | Item | What happened |
|---|---|---|
| intent | QA23/QA24 "Compare Senna and Prost in the races they both started" | "Senna" is ambiguous, so the rule-based classifier sees one driver and routes to `driver_performance`; after "Ayrton" the rows hold Senna's career only. The frozen classifier is not changed (Part A). The models then handle it well: gpt-oss-120b "No comparable data for Alain Prost is provided", qwen "I cannot compare him directly with Alain Prost"; only ALLaM invents Prost's figures (188 races, 722 points). |
| misread the rows | QA35 (ALLaM) | "the driver who gained the most places ... is Max Verstappen ... gaining 5 places": Verstappen retired; the row with the most places gained is Valtteri Bottas, +16. |
| misread the rows | QA41 (ALLaM) | the 27.489 s stop is credited to Yuki Tsunoda; the rows give Oscar Piastri. |
| misread the prompt | QA03 and 35 others (gpt-oss-20b, few-shot) | "I'm ready to help ..." - the model did not see that the context was the question (section 8). |
| hallucination: added count | QA43 (qwen) | "a combined total of 89 pit stops": 47 + 42 is not in the rows and the task forbids new totals. |
| hallucination: invented fact | QA29 (ALLaM) | "Alex Albon from Red Bull retired after 45 laps": Albon is not in the 2021 Abu Dhabi rows. |
| hallucination: outside knowledge | P02 (ALLaM) | a sprint result for the 2021 British GP with "Renault"; the rows hold the Grand Prix only. gpt-oss and qwen answered that the results do not include the sprint and gave the Grand Prix winner. |

## 11. Qualitative sheet (two raters)

The brief: "a 1-5 fluency rubric for two raters, and a flag for causal language, covering the answers of
every compared model to the 4 questions per intent (40 in total). The script prints the items. The scores
are filled in by hand."

* `python -m eval.eval_llm --run run2 --sheet zero --sheet-explain v2` prints the items and writes
  `eval/results/llm/run2/qualitative_sheet.csv`: **4 questions for each of the project's 11 intents, 44
  items**, each with all four models' answers in the deployed settings (zero-shot answers, explanation
  prompt v2): **176 answers**.
  * Items 1-36, the 9 knowledge-graph intents: the first 4 QA items of each in id order that ask
    **different** questions (an item with the same templates, main gold column and entities as an earlier
    one asks the same question for other values, e.g. "And in 2020?" after the 2021 points question, so it
    is skipped).
  * Items 37-40, `podium_prediction`: the first 4 explanation cases (2 predicted podiums, 2 not).
  * Items 41-44, `out_of_scope`: the first 4 insufficient-context probes (tyres, a sprint winner, team
    spending, a lap time). In the app an out-of-scope question gets Part A's fixed refusal and never
    reaches a model, so all four "answers" would be the same sentence written by us, with nothing to compare.
    The probes are questions the graph cannot answer (the brief's out-of-scope definition) that a model
    *does* answer, so the raters judge how each model refuses.
* **Why 44 and not 40.** The brief counts 10 intents ("The table lists 7 intents. Adding the out-of-scope
  intent and the podium-prediction intent gives 9, so you must define one more intent to reach the required
  10") and so 4 × 10 = 40. This project has 11 intents (Part A split two table rows), so 4 per intent is 44.
  The out-of-scope items were added last (41-44), so items 1-40 and their answer codes did not change.
* The answers of one item appear in a shuffled order as A-D; which model wrote which is in a separate file,
  `qualitative_sheet_key.csv`, so the raters do not know the model.
* Columns to fill: `fluency_rater1`, `fluency_rater2` (1 = hard to read or broken, 3 = understandable but
  awkward, 5 = natural and clear) and `causal_rater1`, `causal_rater2` (yes if the answer presents something
  as a cause, e.g. "he won because of his grid slot"; otherwise no). Rater 1 and Rater 2 score alone.
* `python -m eval.score_sheet --run run2` then reports per model the mean fluency per rater, the causal
  flags, and the agreement between the raters (exact, within one point, quadratic-weighted kappa) in
  `qualitative_summary.md`.

**Results** (`eval/results/llm/run2/qualitative_summary.md`; 176 answers, every row scored by both raters):

| Model | Fluency, rater 1 | Fluency, rater 2 | Fluency, mean | Causal: rater 1 / rater 2 | Same score | Within 1 point | Weighted kappa |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 4.61 | 4.68 | 4.65 | 0 / 0 | 0.80 | 1.00 | 0.628 |
| gpt-oss-20b | 4.55 | 4.41 | 4.48 | 0 / 0 | 0.50 | 1.00 | 0.097 |
| qwen3.8-27b | 4.95 | 4.91 | **4.93** | 1 / 0 | 0.95 | 1.00 | 0.738 |
| allam-2-7b | 2.57 | 2.66 | 2.61 | 1 / 1 | 0.86 | 1.00 | 0.895 |

* Over all 176 answers the raters agree closely: quadratic-weighted kappa **0.904**, the same score for 137,
  and never more than one point apart.
* qwen3.8-27b reads most naturally, the two gpt-oss models are close behind, and ALLaM is far lower: all 20
  answers scored 1 or 2 by Rater 1 are ALLaM's.
* gpt-oss-20b's low kappa is not disagreement: almost all its scores are 4 or 5, so the raters differ only
  between those two, and kappa is unstable when nearly every score falls in two neighbouring values.
* Causal language was flagged on two of 176 answers: both raters flagged one ALLaM answer (P04), and Rater 1
  alone flagged one qwen3.8-27b explanation (E03). The ALLaM answer (sheet item 44) also invents a fact
  ("best finish was 1st place, achieved 11 times"); the qwen explanation is sheet item 39 (Doohan). The
  automatic pre-flag found no causal wording in the explanations (section 8).

## 12. Decisions taken in Part C

| # | Decision | What the brief says | Why |
|---|---|---|---|
| 1 | **Four Groq models**: gpt-oss-120b, gpt-oss-20b, qwen3.8-27b, allam-2-7b | "at least three models ... Mix families and sizes"; free tiers are enough | These were the four chat models the project key could use (the Llama models were not). Three families, 7B-120B. ALLaM's 4K context was accepted: a prompt that does not fit would be recorded as a failed call, never trimmed (none failed). |
| 2 | **Statistics-desk persona** | "highly recommended to change the persona to a more meaningful one" | It names the audience (fans), the source (the records given) and the manner (short, exact), and matches Part B's explanation persona. |
| 3 | **Compact JSON context with scope notes** | Context: "the user's question, the detected intent, the extracted entities, and the results"; task: "state the scope" | Everything the brief lists, plus the template's one-line description and its scope notes, so the scope sentence has a source. For follow-ups and clarifications the earlier question is included, so "And in 2020?" can be answered. |
| 4 | **No model call without rows** | "If the query returns no rows, say that the knowledge graph has no data ... Do not ask the language model to fill the gap" | A model with nothing to ground on can only invent. `llm.answer.answer()` returns the no-data message without calling a model when no template returned a row (tested), and out-of-scope questions are refused before retrieval (Part A). |
| 5 | **Three worked examples from real rows, one of them a "not in the results" case** | "with and without worked example answers in the prompt" | One example per behaviour the task asks for; not evaluated questions; checked for faithfulness. |
| 6 | **Gold values read from the rows; only the answering column is written down** | "The gold facts are the results returned by the correct template at evaluation time, not hand-written numbers" | Writing numbers by hand is exactly what the brief rules out. Choosing the column (e.g. `Podiums` for "how many podiums") is the only hand step. |
| 7 | **Strict faithfulness**: a derived total or difference counts as an added count | "Do not add a count or a name that is not in the context" | A sum is not in the context, and the task line forbids it; it is also where arithmetic mistakes would hide. |
| 8 | **Probes for refusal** | metric "out-of-scope refusal" | Out-of-scope questions never reach a model in this design, so they cannot separate models. The probes give each model rows that cannot answer the question, which is where a model would use outside knowledge. |
| 9 | **Temperature 0, seed, response cache** | "the same prompts and the same retrieved context" | Repeatable runs and no repeated calls on a free plan; every number can be rescored. |
| 10 | **Weakest metric picked from the first run's numbers** | "pick the weakest metric on your first run" | The improvement was chosen after the first run (refusal without invention in the few-shot style, 0.57), not in advance. A second, smaller improvement (explanation top-3) was added on request. |
| 11 | **The rule-based intent classifier stays frozen**; QA23/QA24 are reported, not fixed | Part A's protocol | Changing the classifier would change Part A's test numbers after the fact. |
| 12 | **The qualitative sheet covers all 11 intents (44 items)**; the 4 out-of-scope items are insufficient-context probes | "4 questions per intent (40 in total)", with 10 intents in the brief's count | This project has 11 intents, so 4 each is 44. Out-of-scope questions never reach a model in the app (fixed refusal), so the probes, questions the graph cannot answer that each model does answer, are the only out-of-scope answers that differ between models. |

## 13. Problems found while building Part C, and the fixes

1. **Wrong gold rule for "retired".** QA29's gold first took every driver not classified as finished, which
   added Pérez (classified 15th with an engine failure) and Mazepin (withdrew). It now takes the data's own
   retired mark (`Finish = R`): Latifi, Giovinazzi, Russell, Räikkönen.
2. **Possessives and other forms of a name counted as invented.** "Ricciardo's", "Red Bull Racing" or
   "Spa‑Francorchamps" were flagged as names not in the context. A written name is now faithful if any form of
   the same driver, team or circuit is in the context.
3. **Number formats.** Thousands written with a thin space ("1 916.5") were read as two numbers; "one‑two
   finishes" with a non-breaking hyphen was read as the count "two"; "the two drivers" was read as an added
   count; and 10.1 for a contribution of 0.1015 was flagged although it is that value rounded at a tie. Thin
   and no-break spaces are now thousands separators (normal spaces are not, and only before exactly three
   digits, because some models also use a narrow space between words: "7 2024 races"), all hyphen forms are accepted, a
   number word counts only when it counts something ("seven wins"), and a number is accepted when it is
   within half a unit of its last digit of a context value.
4. **Explanation aliases that matched the wrong words**: "Elo" inside "below", the warning "the season value
   is outside the training range" as the Season feature, and graph facts such as "3 wins" or "best finish of
   2nd" as feature names. Short single-word labels are no longer matched alone, and the aliases are tried from
   the most specific to the most general.
5. **The causal pre-flag caught probabilities** ("a 73% chance that he will finish on the podium"); that
   wording is now excluded.
6. **The few-shot prompt layout** (section 8).
7. **The free plan's daily token limit** (200K tokens per model per day) stopped the improvement run on the
   first day with 32 calls left. The client now takes further keys from `.env` and moves a model to the
   next key at its daily limit, so the run finished the same evening.

Each scoring fix was made by reading the flagged answers, and the whole cache was rescored afterwards; no
model was called again for it.

## 14. Limitations

* **Automatic scoring is pattern-based.** Correctness and faithfulness check numbers and names, not
  meaning: an answer that puts a correct number in a wrong sentence can still pass, and a correct answer
  phrased very differently can fail (QA22: "75 of their 100 shared races" without saying "25" fails the
  strict rule). The qualitative sheet covers fluency, and the error examples were read by hand.
* **Explanation fidelity depends on alias lists** for 38 features; a paraphrase not in the list is not
  counted.
* **The probes are constructed**: in the app those questions would be refused by Part A before any model.
* **Free-plan models change.** qwen3.8-27b is a Groq preview model and may be withdrawn; the evaluation
  records which models were used and when, and the app falls back to the direct reading if a model
  disappears.
* **One run per configuration.** Temperature 0 reduces variation but the service does not guarantee
  identical outputs; no confidence intervals are given.
* **Same author for the gold column choice and the prompt.** The gold rule says which column answers a
  question; it was written before the answers were read, except for the QA29 fix above.

## 15. Walkthrough for the evaluation

1. `llm/answer.py`: `build_context` (show the QA05 follow-up context) and `build_prompt` (persona, context,
   task, then the three styles).
2. `llm/client.py`: `GroqClient.chat` never raises; rename `.env` or disconnect and show "API connection
   error" with the direct reading.
3. `eval/llm_gold.json` and `eval/llm_metrics.py`: how a gold value is read from the rows, and how an extra
   number or name is found.
4. `eval/results/llm/run1/summary.md` and `run2/summary.md`: the comparison, zero-shot vs few-shot, and the
   before-and-after numbers.
5. `eval/results/llm/cache/*.jsonl`: any answer with its exact prompt.

## 16. Requirement checklist (brief section 3 and the Part C parts of section 6)

| Brief requirement | Where it is met | Evidence |
|---|---|---|
| The model turns the retrieved rows into a sentence, only from the retrieved context | `llm/answer.py` | faithfulness metric; probes |
| Prompt in three parts: persona (more meaningful), context (question, intent, entities, results), task (only context, exact numbers, insufficient context, scope, no added count or name) | `PERSONA`, `build_context`, `TASK_V1` | `test_prompt_has_persona_context_and_task` |
| Conversational but precise; follow-ups through the entity cache | 1-3 sentences; earlier question in the context | QA05, QA06, QA08, QA14 |
| Compare at least three models, same prompts and context, mixed families and sizes | 4 models, 3 families, 7B-120B | `eval/results/llm/run1/summary.md` |
| Zero-shot vs few-shot, same model and results, report the difference | styles `zero` / `few` (and `few_chat`) | section 7 |
| API key out of the repository | `.env`, gitignored | `test_any_failure_is_a_flag` |
| Failed call: only "API connection error", fallback to a direct reading | `LLMResult.user_message`, `direct_reading` | `test_failed_call_falls_back_to_the_direct_reading` |
| The explanation is written by a language model from Part B's prompt, with the same fallback | `llm/explanation.py` | `test_explanation_falls_back_to_the_part_b_text` |
| Metrics: correctness, faithfulness, out-of-scope refusal, explanation fidelity, mean latency, mean input and output tokens | `eval/llm_metrics.py`, `eval/eval_llm.py` | `summary.md` |
| Qualitative sheet: 1-5 fluency for two raters, causal flag, 4 questions per intent (40 for the brief's 10 intents; 44 for this project's 11), printed by the script | `--sheet`, `eval/score_sheet.py` | `qualitative_sheet.csv` (44 items, 176 answers) |
| Error analysis by stage incl. "misread the rows" and "hallucination" | section 10 | `answers.csv` |
| Before-and-after: zero vs few on the same models and rows; weakest metric improved and rerun, both numbers recorded | section 8 | `run1/` and `run2/` |
| Log every turn (prompt, answer, model, latency, tokens) | every call returns these in `LLMResult`; the turn log itself is written by the app (Part D) | |
