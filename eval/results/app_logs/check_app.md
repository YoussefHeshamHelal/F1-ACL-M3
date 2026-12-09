# App check (`python -m eval.check_app`)

73 of 73 checks passed. Turn log: `sample_turns.jsonl`.

| Check | Result |
|---|---|
| the start screen offers example questions | pass |
| a clicked example question is sent once and answered like a typed one, and the examples disappear | pass |
| app starts without an exception | pass |
| two model pickers default to the deployed pair | pass |
| unclear first message -> ask to rephrase, no trace | pass |
| ambiguous name -> clarifying question shown in the thread | pass |
| no retrieval trace for a clarifying question | pass |
| the reply to the clarification is answered, same thread | pass |
| context of the answer names the original question | pass |
| two answers side by side, each labelled with its model id | pass |
| both answers ok | pass |
| cache after a new question | pass |
| 'And in 2020?' keeps the driver and replaces the season (and nothing else) | pass |
| the entity cache is shown in the interface (sidebar) | pass |
| 'What about Norris?' keeps the season and replaces the driver (and nothing else) | pass |
| out of scope refused without a trace: What is the capital of France? | pass |
| out of scope refused without a trace: What tyres did Lewis Hamilton use at the 2021 British Grand Prix? | pass |
| refusals add no retrieval-trace expander | pass |
| an out-of-domain question does not clear the cache | pass |
| 'he' reuses the cached driver after the refusals | pass |
| graphical result has a subgraph | pass |
| subgraph drawn (graphviz chart) | pass |
| node table, edge table and relationship statements shown | pass |
| relationship statement (Result)-[:BY_DRIVER]->(Driver) shown | pass |
| Cypher query shown | pass |
| parameters and raw results shown (JSON) | pass |
| non-graphical result: value table, no subgraph | pass |
| empty result -> 'no data' message, no model answer | pass |
| '2021?' reuses the cached driver and replaces the season (no entity of older questions) | pass |
| 'What about Ferrari?' after a driver question asks before switching | pass |
| 'yes' gives the team answer | pass |
| renamed team -> clarifying question naming the 2015 team | pass |
| 'yes' answers for Lotus F1 | pass |
| model B does not offer the model chosen as A | pass |
| a second race question uses its own race, not the cached one | pass |
| answers are labelled with the newly chosen models | pass |
| prediction for a race not in the data -> clarifying question, view stays on the chat | pass |
| answering it with a year opens the prediction view for that race | pass |
| podium_prediction switches to the prediction view | pass |
| grid slot from the message is pre-filled | pass |
| message value marked 'from your message' | pass |
| defaults shown in gray, the message value not | pass |
| read-only derived fields are disabled | pass |
| each field shows its valid range from the data (field help) | pass |
| number inputs have a step, the unit in the help and the scale in the label | pass |
| probability, predicted class and actual finish shown | pass |
| actual finish of Verstappen at the 2024 São Paulo GP is P1 | pass |
| SHAP plot shown beside the explanation | pass |
| explanation written by the explanation model | pass |
| pre-race graph facts used | pass |
| Milestone 1 check value: Norris 2024 Abu Dhabi = 0.7274 | pass |
| explanation written for the Norris case too | pass |
| an edited field is no longer gray and is marked 'your value' | pass |
| a stale result is flagged after an edit | pass |
| missing value refused with a clear message | pass |
| out-of-range value refused with its valid range | pass |
| no probability when refused | pass |
| manual entry with 'no history' ticked is scored | pass |
| form values kept after switching views | pass |
| form filled from a driver and race picked in the form (Leclerc, 2024 Monaco, actual finish P1) | pass |
| changing the season in the picker lists that season's races | pass |
| grid change re-reads 'past podium rate from this grid slot' from the same race | pass |
| prediction without a race opens the view with typical values | pass |
| without a race: probability shown, actual finish 'unknown', no graph facts | pass |
| 'Open the prediction view' on an earlier message reloads its pre-filled form | pass |
| 'New conversation' empties the entity cache and the thread | pass |
| missing key: both columns show 'API connection error' | pass |
| missing key: both columns show the direct reading of the rows | pass |
| the only failure text shown is 'API connection error' | pass |
| every chat turn is logged | pass |
| answered turns log message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, tokens | pass |
| predictions are logged (scored and refused) | pass |
| no API key and no account id in the log | pass |
