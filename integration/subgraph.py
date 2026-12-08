"""The subgraph of a graphical result as a drawing, a node table and an edge table (brief section 5, chat 3).

Part B's graphical templates (`driver_race`, `race_classification`, `race_grid`, `pit_race_stops`) return,
next to their rows, the nodes and relationships those rows come from:
    {"nodes": [{id, labels, properties}], "rels": [{id, type, start, end}], "statements": [...]}
This module turns that into a Graphviz DOT string (drawn by Streamlit's `graphviz_chart` in the browser,
no extra package), one row per node and one row per relationship. The relationship statements such as
"(Result)-[:BY_DRIVER]->(Driver)" come from Part B unchanged.
"""

# One colour per Milestone 2 label (fill, border).
COLOURS = {
    "Race": ("#fde2e1", "#c0392b"), "Result": ("#e3f2fd", "#1f77b4"), "Driver": ("#e8f5e9", "#2e7d32"),
    "Constructor": ("#fff3e0", "#e67e22"), "Circuit": ("#f3e5f5", "#8e44ad"), "Season": ("#eceff1", "#546e7a"),
    "PitStop": ("#e0f7fa", "#00838f"), "Qualifying": ("#fffde7", "#b7950b"), "Status": ("#f5f5f5", "#7f8c8d"),
}
DEFAULT_COLOUR = ("#ffffff", "#555555")


def node_label(node):
    """A short readable name for a node, from its Milestone 2 properties."""
    label = node["labels"][0] if node["labels"] else "Node"
    p = node.get("properties", {})
    if label == "Driver":
        name = f"{p.get('forename', '')} {p.get('surname', '')}".strip()
    elif label == "Constructor":
        name = p.get("constructor_name") or p.get("name")
    elif label == "Circuit":
        name = p.get("circuit_name") or p.get("name")
    elif label == "Race":
        name = f"{p.get('year', '')} {p.get('name', '')}".strip()
    elif label == "Season":
        name = str(p.get("year", ""))
    elif label == "Result":
        name = f"P{p.get('positionOrder')} (grid {p.get('grid')})"
    elif label == "PitStop":
        ms = p.get("milliseconds")
        name = f"stop {p.get('stop')}, lap {p.get('lap')}" + (f", {ms / 1000:.3f} s" if ms is not None else "")
    elif label == "Qualifying":
        name = f"Q P{p.get('position')}"
    elif label == "Status":
        name = p.get("status")
    else:
        name = None
    return f"{label}: {name}" if name else label


def _quote(text):
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(subgraph):
    """Graphviz DOT for the subgraph: nodes coloured by label, edges labelled with the relationship type."""
    ids = {n["id"]: f"n{i}" for i, n in enumerate(subgraph["nodes"])}
    lines = ["digraph G {", "  rankdir=LR;", "  bgcolor=\"transparent\";",
             "  node [shape=box, style=\"rounded,filled\", fontname=\"Helvetica\", fontsize=10];",
             # mid-gray lines and labels stay readable on Streamlit's light and dark themes
             "  edge [fontname=\"Helvetica\", fontsize=9, color=\"#8a8f98\", fontcolor=\"#8a8f98\"];"]
    for n in subgraph["nodes"]:
        fill, border = COLOURS.get(n["labels"][0] if n["labels"] else "", DEFAULT_COLOUR)
        lines.append(f"  {ids[n['id']]} [label={_quote(node_label(n))}, fillcolor=\"{fill}\", color=\"{border}\"];")
    for r in subgraph["rels"]:
        if r["start"] in ids and r["end"] in ids:
            lines.append(f"  {ids[r['start']]} -> {ids[r['end']]} [label={_quote(r['type'])}];")
    lines.append("}")
    return "\n".join(lines)


def node_table(subgraph):
    """One row per node: a short id, its label, its readable name and its properties."""
    ids = {n["id"]: f"n{i}" for i, n in enumerate(subgraph["nodes"])}
    return [{"node": ids[n["id"]], "label": ":".join(n["labels"]), "name": node_label(n),
             "properties": ", ".join(f"{k}={v}" for k, v in sorted(n.get("properties", {}).items()))}
            for n in subgraph["nodes"]]


def edge_table(subgraph):
    """One row per relationship: start node, type, end node (by short id and readable name)."""
    ids = {n["id"]: f"n{i}" for i, n in enumerate(subgraph["nodes"])}
    names = {n["id"]: node_label(n) for n in subgraph["nodes"]}
    return [{"from": ids.get(r["start"], "?"), "from_name": names.get(r["start"], "?"),
             "relationship": r["type"],
             "to": ids.get(r["end"], "?"), "to_name": names.get(r["end"], "?")}
            for r in subgraph["rels"]]
