# Part D: session state, integration and the Streamlit application (brief sections 1.b, 3.b, 4.a, 5)

This part connects the stages into one working system: the session cache and follow-up
handling, clarification turns, the turn log and the retrieval trace, and the Streamlit application with its
two views, including the validation of the manual feature input.

Code: `app.py` (the interface only draws) and `integration/` (the logic, testable without a browser):

| File | What it does |
|---|---|
| `integration/chat.py` | One chat turn: Part A → Part B → Part C, the clarification and follow-up context, the two models in parallel, the log record |
| `integration/prediction.py` | The prediction form's state: pre-fill, gray defaults, read-only fields, data ranges, validation, scoring and the explanation call |
| `integration/subgraph.py` | The subgraph of a graphical result as a Graphviz drawing, a node table and an edge table |
| `integration/turnlog.py` | The turn log (one JSON line per turn) |
| `eval/check_app.py` | Drives the real app (Streamlit's own test runner, real graph, real models) through every requirement below |
| `tests/test_integration.py` | The same logic offline, with a fake graph and a fake model client |
| `tests/test_app_ui.py` | The interface offline (no graph, no model call): start screen, tabs, field help (range and source), gray defaults |
| `.streamlit/config.toml` | The theme: one dark theme, always used, accent colour, fonts |
| `assets/logo.svg` | The app logo (a checkered flag), shown in the sidebar, on the start screen, as the assistant's avatar and in the browser tab |

Run the app from the project folder (Neo4j started, `.env` and `config.txt` in place):

```
python -m streamlit run app.py
```

## 1. How a message flows through the system

```
chat input
  │
  ▼  ChatSession.handle (integration/chat.py)
  │    saves the pending clarification (if any), then
  ▼  Part A  NLUSession.process ─ intent + entities + entity cache
  │    clarify       → the question is added to the thread; the next message answers it
  │    out_of_scope  → the refusal message; no retrieval, no trace, cache unchanged
  │    rephrase      → ask to rephrase
  │    ready + podium_prediction → Part B prefill → the app switches to the prediction view
  ▼  Part B  Graph.retrieve ─ parameterised Cypher templates on the Milestone 2 graph
  │    no rows → "The knowledge graph has no data for that question." (no model call)
  ▼  Part C  build_context (+ earlier question / clarification) → answer() for model A and model B,
  │          in two threads, on the same context
  ▼  thread entry (two labelled answers + retrieval trace) and one log record
```

The prediction view: the form (pre-filled from the chat, from a driver and race in the data, or from typical
values) → **Predict** → `PodiumModel.validate` (refuse, no probability) → Part B `score_and_explain` (probability,
class, SHAP and LIME live, pre-race graph facts) → Part C `explain` (qwen3.8-27b, prompt v2) → probability,
class, actual finish, SHAP plot beside the explanation, LIME and the facts below, one log record.

## 2. Decisions taken in Part D

| # | Decision | What the brief says | Why |
|---|---|---|---|
| 1 | **Two tabs (Chat / Prediction) in the sidebar under the app name**, with the two model pickers, "New conversation" and the entity cache below them; the chat input is fixed at the bottom of the window in the chat view | "Build a Streamlit application with two views"; "The app then switches to the prediction view"; "See the entity cache" | The active tab is a session value (`st.tabs(..., key="view")`), so the automatic switch for `podium_prediction` is one assignment. Both views are drawn on every run and the one not chosen is hidden, so a switch shows the other view within one quick rerun (about 0.15 s in the browser check) and neither loses its content; the prediction view is a fragment, so editing a field reruns only the form. The cache stays visible in both views. |
| 2 | **Two model pickers, defaulting to gpt-oss-120b and qwen3.8-27b**; model B cannot be the same as model A | "Choose two language models and compare their answers" | The default pair is Part C's choice (section 9 there). Two identical columns would compare nothing. |
| 3 | **The subgraph is drawn with Streamlit's `graphviz_chart`** from a DOT string, with the node table, edge table and Part B's relationship statements below it | "a drawing, a node table, an edge table, and the relationship statements ... not only as JSON" | No new package (the DOT string is drawn in the browser), clear for the 7-11 nodes these templates return. Nodes are coloured by Milestone 2 label and named readably ("Driver: Max Verstappen"); edges carry the relationship type. |
| 4 | **Non-graphical results show the value table only**; every result also has a "Cypher and parameters" tab and a "Raw results" tab | "If they are not graphical (for example a maximum or an average), just return the value"; "the Cypher query and its parameters"; "the raw results" | Each item of the trace list has its own place. The trace sits in a "Retrieval trace" expander under each in-domain answer and stays in the history. |
| 5 | **Out-of-scope, clarifying and rephrase replies have no trace** | "Receive an out-of-domain refusal with no retrieval trace" | Nothing was retrieved. A "no data" reply keeps its trace (intent, entities, Cypher, empty result), because a query did run. |
| 6 | **Both models are called at the same time** (two threads), on one context object | "compare their answers to the same question" | Same rows and same prompt for both. The wait is the slower call, not the sum. The client's key rotation is already guarded by a lock. Streamlit drawing stays on the main thread. |
| 7 | **Context of a clarified question**: the original question plus the reply; the template router reads the original question. The "yes" to "Do you want the team results for Ferrari instead? (yes / no)" is passed as the follow-up it is (with the previous question), not as a choice between candidates | Part C's context rules; "Support follow-up questions with the entity cache"; the router reads the wording ("changed teams") | "Lewis" alone says nothing about what was asked. After "What about Ferrari?" → "yes", the useful context is the earlier question ("... Sainz ... in 2019?"), not "the user answered yes". |
| 8 | **The turn log is `logs/turns.jsonl`** (not committed; `F1_APP_LOG` changes it); a committed sample from `eval/check_app.py` is in `eval/results/app_logs/sample_turns.jsonl` | "Log every turn: the user message, the intent, the entities, the template, the Cypher, the retrieved results, the prompt, the answer, the model, the latency, and the token counts" | The live log can hold anything a user types. The sample shows the exact format. Every turn is logged, including clarifications, refusals, no-data replies and predictions (scored and refused). Only the key slot is logged, never a key; organisation ids in API error texts are replaced by `org_[redacted]`. |
| 9 | **Gray defaults**: the value and the label of every field the user did not supply are drawn in gray (CSS on Streamlit's `st-key-<key>` class; a mid gray, readable on the dark theme). Each field's help (ⓘ) gives its definition, unit, valid range and source: "default: this driver's real pre-race value for this race", "default: typical value (training median)", "from your message", "computed from other fields (read-only)", "re-read for this grid slot from the same race"; once edited, a field turns to the normal text colour and its source is "your value" | "Features the user did not supply are filled with some default values and shown in gray. The user can edit any value" | Streamlit has no gray option for an input. The help also says where the value comes from (Part B decision 2), so the meaning does not rest on the colour alone, without a line of text under each of the 38 fields. |
| 10 | **No hard min/max on the number inputs**: the valid range is in every field's help, and `PodiumModel.validate` refuses at Predict with a message naming the field and its range | "A value that is missing or outside the valid range is refused with a clear message, and no probability is returned"; "how the form guides the user (labels, units, help text, limits)" | Found while testing: with min/max set on the widget, Streamlit silently drops a value outside them, so the user saw "a value is required" instead of the range. Without them, the refusal is the clear message the brief asks for. Inputs keep their step, unit (in the label), help text and the data range. |
| 11 | **Form values are kept in the session** (`FormState`) and put back into the widgets when the view returns | – | Streamlit forgets the value of a widget that was not drawn in a run, so going to the chat and back would otherwise reset the form. |
| 12 | **Manual input can start from a driver and race in the data or from typical values** | "enter the pre-race features through the input you designed" | Picking a real driver and race makes a manual case realistic (and shows the actual finish); "typical values" is the fully manual form. A manual row with no driver is explained as "the driver". |
| 13 | **Shared objects are loaded once** (`st.cache_resource`: the Neo4j connection, the Milestone 1 model, the race tables, the Groq client); everything of one conversation is in `st.session_state` (the chat session with its entity cache and thread, the two models, the form, the last prediction) | "Keep an entity cache for the session"; "Load your saved Milestone 1 model ... from file" | The model and the graph connection are read-only and costly to load; the entity cache must belong to one conversation. "New conversation" starts a new chat session (empty cache). |
| 14 | **The explanation call runs only on Predict**; a result that no longer matches the form is marked "the form has changed since this result" | "The user can edit any value, then press the Predict button" | One model call per prediction, and a shown probability always belongs to the values it says. |
| 15 | **If Neo4j is not reachable**, the chat says so for that question (no model call); a prediction is still scored, without graph facts | – | The chat cannot answer without the graph; the podium model does not need it. |
| 16 | **The entity cache holds the entities of the last answered question**: a new question replaces the cache with its own entities (including the required ones it took from the cache); a follow-up keeps the cached entities it does not name (`nlu/pipeline.py`, `_updated_cache`) | "Keep an entity cache for the session. Store the last identified entities. A follow-up reuses that cache and replaces only the slot the new message names." | Found in the Part D audit: the cache used to collect every entity named since the start of the chat, so in a long conversation "2021?" after "How many points did Lewis Hamilton score in 2019?" also kept Williams, Silverstone and the German Grand Prix from older questions and answered a different question. The brief says "the last identified entities", and its task allocation puts "the session cache from 1.b and follow-up handling" with the integration work. The classifier is not touched. |
| 17 | **A question that names its own race never takes the cached race** (`nlu/entities.py`, `_fill_required_from_cache`) | "A follow-up reuses that cache"; a new question is not a follow-up | Found in the Part D audit: "Who won the 2021 Monaco Grand Prix?" right after "Who won the 2019 German Grand Prix?" answered about the 2019 German Grand Prix, because the "race" slot was filled from the cache before the message's own Grand Prix name was resolved. Part A's rule is that a new question takes only its *missing* required slots from the cache; a race named in the message is not missing. |
| 18 | **The season / race / driver pickers of the form reset to the first valid choice** when the season or race changes | – | Otherwise the race box keeps a race of the old season that is not in the new list. |
| 19 | **A minimal look from a theme** (`.streamlit/config.toml`): one dark theme, always used, whatever the computer's setting (`base = "dark"` and no light section, so the settings menu offers no switch), one red accent, Inter for text, Titillium Web for headings and IBM Plex Mono for code, "Deploy" hidden. The app is called "F1 Assistant": the logo (`assets/logo.svg`) is on the sidebar's top row (`st.logo`), the name is the sidebar's title. Only the text the brief asks for is on screen; explanations are in help icons. A field's label ends with its scale only when the scale is a range, such as (0-1), (0-3) or (max 10); the unit (position, places, years, ...) is in its help. The driver-and-race picker is always visible above the form; every list (models, season, race, driver) is choose-only, with no typing. Each model's answer is a bordered card under its model-id badge; intent and entities are badges; each feature group of the form is a bordered box with two fields per row (label, input, "no history"), the two fields sharing one row so their inputs line up; the result is three metric cards, then the SHAP plot and the explanation side by side | "Build a Streamlit application with two views"; "how the form guides the user (labels, units, help text, limits)" | One theme file styles every element. The brief sets no rule on styling; the only CSS is the gray defaults (decision 9, which Streamlit cannot draw otherwise), the number fields' clear (x) button hidden (deleting the text still empties a field, so a missing value is still refused), the chat input's send button kept beside a message of several lines (Streamlit otherwise moves it to a row of its own, so one new line added two lines of height), the same small margin under the chat input as above it (Streamlit's default leaves 3.5 rem under it), the view not chosen hidden (decision 1), and the example questions centred. One short script (fixed code, no user input) makes a dropdown list close when its field is clicked again, as its arrow does; Streamlit's list only closes from the arrow or a click outside. White text on the red accent has a contrast of 4.8:1. The code font has no ligatures, so "->" in Cypher and the relationship statements is shown as typed. Without an internet connection the fonts fall back to the browser's own. |
| 20 | **A start screen with four example questions** (a statistic with a follow-up, a race result with a drawn subgraph, a value without a drawing, a prediction); a clicked example is sent exactly like typed text, and the examples disappear once the conversation starts | "Ask a question and see the history" | A first-time user sees at once what the assistant can do; the examples are questions the checks answer correctly. |
| 21 | **The chat input is disabled while an answer is running**; the two model pickers offer only the listed models (no typing) | "Choose two language models" | Sending a second question mid-answer would interrupt it and, on the free plan, run into the per-minute token limit. A typed model id could name a model that is not deployed. |

## 3. Requirement checklist

`python -m eval.check_app` runs the real app (real graph, real models) and checks each item; the result is in
`eval/results/app_logs/check_app.md`. `tests/test_integration.py` checks the same logic offline, and
`tests/test_app_ui.py` the interface.

| Brief requirement | Where | Checked by |
|---|---|---|
| **Chat 1.** Ask a question and see the history, including clarifying questions, in the same thread | `ChatSession.messages`, `chat_view` | "Hamilton" → "Which driver ...?" → "Lewis" → answer, four messages in one thread |
| **Chat 2.** Choose two models; both answers to the same question, each labelled with the model id | sidebar pickers, `answer_both` | both answers shown in their own card under the badges `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`; offline test proves one shared prompt and parallel calls |
| Missing key or failed call: both columns still show the wording from the results; only "API connection error" | `llm.answer.answer` fallback, `render_assistant` | check run with the keys removed: both columns "API connection error" + "Here is what the knowledge graph returned: ... Podiums: 11"; no other error text |
| **Chat 3.** Trace: intent and entities | `render_trace` | every in-domain answer |
| Graphical: drawing, node table, edge table, relationship statements | `integration/subgraph.py` | 2019 German GP: Graphviz chart, "Nodes", "Edges", `(Result)-[:BY_DRIVER]->(Driver)` |
| Not graphical: the value | `render_trace` | Williams reliability 2014-2021: value table, no subgraph |
| Cypher and its parameters; raw results | tabs of each result | code block with the Cypher, JSON parameters, JSON rows |
| **Chat 4.** Out-of-domain refusal with no trace (graph cannot answer, and non-F1) | `kind == "out_of_scope"` | "capital of France" and "What tyres did ... use" → refusal, no trace expander |
| **Chat 5 / 1.b.** Entity cache shown; "And in 2020?" visibly uses the previous driver | sidebar "Entity cache" | after "And in 2020?" the sidebar shows driver Carlos Sainz, season 2020, and the entities are exactly {driver, season}; "What about Norris?" keeps 2020; two refusals leave the cache unchanged; "he" then reuses Norris; "2021?" after a Hamilton question keeps only Hamilton (no entity of older questions) |
| Follow-up handling and clarification turns | `ChatSession.handle`, `NLUSession` | "What about Ferrari?" after a driver question asks "(yes / no)", "yes" gives the team answer; "How reliable was Alpine in 2015?" asks "Use Lotus F1?", "yes" answers for Lotus F1; a race not held ("2025 Miami") asks, the reply "2024" opens the prediction view; a second race question uses its own race; an unclear first message ("Hamilton") asks to rephrase, with no trace |
| Changing the models | sidebar pickers | model B never offers model A; the next answer is labelled with the new pair |
| Empty result → "no data", no model | `Retrieval.has_data`, `answer()` | Norris 2015 → "The knowledge graph has no data for that question.", no model answer |
| **Prediction 1.** Arrive from the chat pre-filled, defaults gray; or enter the features | `prefill_from_slots`, `from_prefill`, `manual_form`, race picker | "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th" → view switches, grid 17 "from your message" in its help (not gray), other fields gray |
| Form design: input type, valid range from the data, labels, units, help, limits; "no history" box; read-only derived fields | `widget_spec` (from `prediction/feature_info.py` and `meta.json`) | valid range and source in the help of every field; step 0.1 on age and "Unit: years." in its help, "(0-1)" on rates; derived fields disabled |
| Missing or out-of-range value refused with a clear message, no probability | `PodiumModel.validate` via `run_prediction` | empty championship position and age 99 → both named with the reason, no probability shown |
| Manual input from a driver and race in the data; grid change re-reads the grid-based features | race picker, `resync_grid` | Leclerc, 2024 Monaco: real pre-race values, actual finish P1; grid 1 → 10 re-reads "past podium rate from this grid slot" from the same race; changing the season lists that season's races |
| **Prediction 2.** Probability, predicted class (threshold 0.3366), actual finish when known | `show_prediction`, `finish_label`, `finish_help` | Verstappen São Paulo 2024: probability, class, actual finish P1; Norris Abu Dhabi 2024 = 0.7274 (the Milestone 1 check value); "Predict Lando Norris" (no race): typical values, actual finish "unknown", no graph facts; the actual finish follows the official classification of Milestone 1 §1.4 (Pérez, 2024 Azerbaijan GP: P17; Senna, 1988 Italian GP: P10); an unclassified finish shows its outcome alone ("Retired", "Disqualified", ...; the reason and the rank are in the card's help), and "unknown" says why (no race chosen, or the driver did not take part in that race) (`tests/test_prediction.py`, `tests/test_integration.py`) |
| **Prediction 3.** Local explanation plot beside the language-model explanation | two columns: SHAP waterfall, explanation | SHAP image and the qwen3.8-27b explanation side by side; LIME plot and rules below |
| **3.b log.** Every turn: message, intent, entities, template, Cypher, results, prompt, answer, model, latency, tokens | `integration/turnlog.py` | every message sent is one record, in order; answered turns have every field; predictions logged scored and refused; no key and no account id in the log |
| No screenshot upload, photo, voice or generated-chart path | – | none exists |
| Start screen with example questions | `chat_view` | a clicked example is sent once, answered like typed text, and the examples disappear |
| The view itself in a browser | – | rendered in Microsoft Edge (headless) with the browser set to light and to dark; the app is dark in both and pixel-identical apart from the blinking text cursor: the start screen; the two answer cards and the trace (intent and entity badges, value table; subgraph drawing with coloured nodes and labelled edges, the tables and statements); the prediction form with the message value in normal text and every default gray; probability, class, actual finish, SHAP plot beside the explanation |

## 4. Problems found while building Part D, and the fixes

1. **Out-of-range values were dropped, not refused.** With `min_value`/`max_value` on a number input, a value
   outside them never reached the app, so the refusal said "a value is required". The widget limits were removed;
   the range is in each field's help and the app's own check refuses with the range (decision 10).
2. **The form was reset after visiting the chat.** Streamlit discards the state of widgets that were not drawn.
   The values are now kept in the session's `FormState` and restored (decision 11).
3. **Three predictions within a few seconds exceeded the free plan's per-minute token limit.** qwen3.8-27b allows
   8,000 input tokens a minute on the free plan, and one explanation prompt is about 2,600 tokens. The app behaved
   as the brief requires (only "API connection error" and Part B's fallback text), but the scripted check now
   presses Predict a minute apart, as a person would. In normal use this does not happen; see limitations.
4. **An organisation id appeared in a logged API error text.** The log now replaces it with `org_[redacted]`, and
   the check fails if one is ever written.
5. **Old entities leaked into later follow-ups** (audit, long conversation). The cache collected every entity
   since the start of the chat, so "2021?" kept a team, a circuit and a Grand Prix from older questions and
   answered something else; one stale Grand Prix name later trapped the conversation in a loop of "no German Grand
   Prix in 2021" questions. The cache now holds the last question's entities (decision 16). Part A's evaluation
   is unaffected: the QA evaluation gives the same 60/62 with identical intents, entities, cache and rows for all
   62 items (each conversation there is short and starts fresh, which is why it never showed), and every test passes.
6. **A second race question answered the first race** (audit): "Who won the 2021 Monaco Grand Prix?" after the 2019
   German Grand Prix returned the German Grand Prix (decision 17). Same verification as 5.
7. **The race picker kept a race of the previous season** after the season changed (decision 18).
8. **Edge labels of the drawing were hard to read on the dark theme**; they are now mid-gray.
9. The scripted check now asserts the *whole* entity set of each follow-up, not only the driver and season, so a
   stale slot can no longer pass unseen (this is how 5 was found).
10. **The actual finish used the wrong Milestone 1 definition.** It called a driver "not classified" unless the status
   was "Finished" or "+n Laps". That is Milestone 1's *finished* group (§2.5, "reached the flag"), which Part B's
   reliability template uses. A finishing position follows the official classification instead (§1.4: `position` is
   empty exactly when `positionText` is a letter: R retired, D disqualified, E excluded, W withdrawn, F did not qualify,
   N not classified). The two disagree on 695 of 26,759 results: 671 drivers who retired late but were classified (Pérez,
   2024 Azerbaijan GP, last-lap crash: officially P17, shown as "Not classified") and 24 drivers too many laps down to be
   classified. The card now follows §1.4 (`prediction/prefill.py`, `finish_text`). The podium flag (`positionOrder` ≤ 3,
   the Milestone 1 target) is unchanged, and so is the reliability template. The committed explanation cases
   (`eval/results/explanation_cases.json`) were recorded before the change: case E08 (Senna, 1988 Italian GP, 49 of 51
   laps) reads "Not classified (Collision), ranked P10" there; it is now "P10". Case E06 (Pérez, 2024 Monaco GP) reads
   "Not classified (Collision), ranked P18"; it is now "Retired (Collision), ranked P18". The actual finish is not part
   of the explanation prompt, so the explanations and their scores are not affected.
11. **Long outcomes were cut off on narrow windows.** "Did not qualify" did not fit the result card below about 1,280
   px. The card values now scale with the card's width (full size on wider windows), so every outcome fits.
12. **The driver and race picker did not follow the chat.** After "Predict Max Verstappen at the 2024 São Paulo
   Grand Prix", the form was filled for São Paulo but the picker still showed the first race of the season. Filling
   the form now also sets the picker to the same season, race and driver (`app.py`, `load_form`).
13. **The app opened white on a computer in light mode.** The theme had a light and a dark variant and followed the
   computer's setting, while the minimal toolbar shows no switch. The theme is now dark only (`base = "dark"`, the
   dark values moved into `[theme]` and `[theme.sidebar]`, the light sections removed), and the gray defaults use one
   gray. With the browser set to light, the chat view and the pre-filled prediction view are pixel-identical to the
   earlier dark view (apart from the blinking text cursor).
14. Details showed developer detail (the Cypher, its parameters and the full explanation prompt): it now shows only
   the LIME plot and table and the graph-fact tables; the prompt is still written to the turn log.

## 5. Limitations

* **Free-plan rate limits.** Several predictions (or many questions) within one minute can exceed a model's
  tokens-per-minute limit; the call then fails and the user sees "API connection error" with the direct reading
  or Part B's text. The app does not retry (Part C: 30-second timeout, no retries, so a failure shows quickly).
* **One process, in-memory sessions.** Sessions live in the Streamlit server's memory; restarting the app starts
  every conversation again. The turn log is kept.
* **The drawing shows the top rows only.** Part B's subgraph queries return the nodes of the first rows of a
  result (for example the top 10 finishers), so the drawing stays readable; the raw results tab has every row.
* **Range-only form checks** (Part B): the values are checked one by one, not for consistency with each other.
* **The actual finish** is the real result of that race; it does not change when the user edits the inputs, and
  the interface says so.
* Opening Details at the end of the prediction view moves the page down: Streamlit 1.68 keeps the page pinned to its
  end while st.chat_input exists, and the prediction view relies on the same behaviour to bring the result into view
  after Predict.

## 6. Walkthrough for the evaluation

1. Start the app (`python -m streamlit run app.py`). Point at the start screen's example questions, the Chat and Prediction
   tabs and the sidebar: model pickers, entity cache. The app is always dark, whatever the computer's setting.
2. Ask "How many wins did Hamilton have at Silverstone before 2020?" → the clarifying question in the thread →
   "Lewis" → two labelled answers. Open the retrieval trace: intent, entities, Cypher and parameters, raw results.
3. "How many points did Carlos Sainz score in 2019?" → "And in 2020?" → the cache shows the season change;
   "What about Norris?" → the driver changes; "What is the capital of France?" → refusal, no trace, cache
   unchanged; "2021?" → Norris in 2021. (Fernando Alonso did not race in 2019-2020, so the graph has no data for him.)
4. "Who won the 2019 German Grand Prix?" → the subgraph drawing, node table, edge table and statements.
5. "Predict Max Verstappen at the 2024 São Paulo Grand Prix starting 17th" → the prediction view opens, grid 17 in
   normal text, everything else gray → Predict → probability, class, actual finish (32.6%, just under the 0.3366
   threshold, so "no podium"; he won: a miss of the model), SHAP plot beside the explanation.
6. Type an age of 99 → Predict → refused with the range, no probability.
7. Show `integration/chat.py` (`ChatSession.handle`: the whole pipeline of one turn in one method) and a line of
   `logs/turns.jsonl`.
8. Rename `.env` and restart: both columns show "API connection error" and the direct reading.

## 7. Changes to Part A files

The Part D audit changed two Part A files, `nlu/entities.py` (2 lines) and `nlu/pipeline.py` (one method). The
frozen classifier is untouched: `nlu/rule_classifier.py`, `nlu/intents.py`, `eval/intent_test_set.csv` and
`eval/intent_dev_set.csv` are identical to their Part A versions. The classifier reads only the message and the
cached *intent*, and neither change alters those, so **no message is classified differently**. `extract()` (what
the message names) is unchanged too. Both changes act only on the entity cache, so they can matter only from the
second question of a conversation onwards.

**1. A new question that names its own race keeps it** (`nlu/entities.py`, `_fill_required_from_cache`).
A new question (not a follow-up) takes its *missing* required slots from the cache. The race slot was filled from
the cache before the Grand Prix or circuit named in the message was looked up, so the message's own race was
ignored. Now, if the message names a Grand Prix or a circuit, the race is not taken from the cache and is resolved
from the message as usual.

| Conversation | Before | After |
|---|---|---|
| "Who won the 2019 German Grand Prix?" → "Who won the 2021 Monaco Grand Prix?" | the 2019 German Grand Prix | the 2021 Monaco Grand Prix |
| ... → "Who won at Monza in 2020?" | the 2019 German Grand Prix | the 2020 Italian Grand Prix |
| ... → "Who won the 2021 German Grand Prix?" | the 2019 German Grand Prix, answered | asks: "The knowledge graph has no German Grand Prix in 2021 ..." |

Why Part D needed it: in the app, a user asks several race questions in a row, and the second one was answered
about the first race. Effect: the entities extracted from the message are unchanged; the resolved race can differ,
and the last row shows it can now ask a clarifying question where a wrong race was answered before. This is Part
A's own clarification for a race that was not held, now reached because the named race is looked up.

**2. The cache holds the last answered question's entities** (`nlu/pipeline.py`, `_updated_cache`).
Before, every answered turn was merged into the cache, so the cache collected every entity named since the start
of the conversation. Now a new question replaces the cache with its own slots (which already include the required
slots it took from the cache); a follow-up still keeps the cached slots it does not name, as before.

| Conversation | Before | After |
|---|---|---|
| "How reliable was Williams from 2014 to 2021?" → "Who won the 2019 German Grand Prix?" → "How many points did Lewis Hamilton score in 2019?" → "2021?" | Hamilton, Williams, German Grand Prix, 2021 | Hamilton, 2021 |
| "How many wins did Lewis Hamilton get in 2019?" → "Who won the 2019 German Grand Prix?" → "How many podiums did he get in 2020?" | Hamilton, 2020 | asks "Which driver do you mean?" |
| "How many wins did Carlos Sainz get in 2019?" → "And in 2020?" → "What about Lando Norris?" | same | same |

Why Part D needed it: the brief asks to "Store the last identified entities"; in a long conversation in the app
the old cache answered a different question than the one asked (first row), and once trapped the conversation in
repeated "no German Grand Prix in 2021" questions. Effect: classification and extraction are unchanged; the
entities of a later follow-up can differ, and the second row shows a side effect: "he" after a question with no
driver now asks which driver is meant, because the driver of the question before that is no longer in the cache.
After a race question, "he" is genuinely unclear (the earlier driver or the winner just shown), so asking is
the safe reading.

**Part A's and Part B's results are unchanged.** After both changes: `python -m eval.eval_intents --test` gives
rule-based 0.986 (69/70) and embedding 0.843 (59/70) with every prediction identical; `python -m
eval.check_templates` passes 61/61; `python -m eval.eval_qa` gives 60/62 with only QA23 and QA24 failing at the
intent stage, and no item's status, intent, entities, templates or rows changes (only timings). These sets never
show the difference because each conversation in them is short and starts with an empty cache. The rows above
were produced by running each conversation through the code before and after the change. Five fast tests in
`tests/test_pipeline.py` (no Neo4j needed) fix the new behaviour: the named race beats the cached race; a race not
held that year asks; a new question replaces the cache; "he" right after a driver question uses that driver; "he"
after an unrelated race question asks which driver. Four of them fail on the code before the change (the "he right
after" case behaved the same before). The 2021 Monaco question and the "2021?" follow-up are also checked on every
run of `eval/check_app.py`. The rule as Part A states it is in `docs/part_a_intent_and_entities.md`, section 3
("Entity cache").
