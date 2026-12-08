"""Part D: session state and integration (brief sections 1.b cache display, 3.b log, 4.a form, 5 interface).

The Streamlit file `app.py` only draws. The logic it calls is here, in plain Python, so it can be tested
without a browser:
  chat.py      one chat turn through Part A -> Part B -> Part C, with the clarification and follow-up context
  prediction.py  the prediction view's form state: pre-fill, gray defaults, read-only fields, validation, scoring
  subgraph.py  the retrieval trace for graphical results: drawing (Graphviz DOT), node table, edge table
  turnlog.py   the turn log (one JSON line per turn)
"""
