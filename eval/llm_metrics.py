"""Automatic scores for the language-model answers (brief section 6, "LLM comparison").

  correctness   every gold value is in the answer. Gold values are read from the retrieved rows
                (eval/llm_gold.json says which column of which rows answers each question); they are never
                typed by hand. Numbers may be rounded the way a person would ("291.0" -> 291,
                0.834 -> 83.4% or 83%); a driver may be named by surname.
  faithfulness  the answer adds no number and no driver, team or circuit name that is not in the context
                (question, conversation, entities, rows, scope notes).
  refusal       when the rows cannot answer the question, the answer says so.
  explanation   the features an explanation names are among the strongest local contributions; the top
  fidelity      three are named; each named feature is said to push the estimate the right way.
  causal flag   an automatic pre-flag of causal wording; the raters' flag on the qualitative sheet is the
                official one.
"""

import json
import re
from decimal import ROUND_HALF_UP, Decimal

from nlu.entities import extract
from nlu.text import fold, norm_phrase

# ------------------------------------------------------------------------------------------- numbers
# thousands may be grouped with a comma or a thin / no-break space ("1 916.5"), never a normal space
_NUM = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:(?:,|\u202f|\u2009|\u00a0)\d{3}(?!\d))+|\d+)(?:\.\d+)?")
_BENIGN = re.compile(r"formula\s*(1|one)\b|\bf1\b|\bone[-‑–\s]two\b|\b1[-‑–]2\b", re.I)
WORD_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}
_WORD = re.compile(r"\b(" + "|".join(list(WORD_NUMBERS) + list(ORDINALS)) + r")\b", re.I)


def numbers(text, words=False):
    """[(value, decimals)] of the numbers written in `text` (with `words`, also "three", "second" ...)."""
    text = _BENIGN.sub(" ", str(text))
    out = []
    for m in _NUM.finditer(text):
        raw = re.sub(r"[,\u202f\u2009\u00a0]", "", m.group(0))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append((float(raw), dec))
    if words:
        for m in _WORD.finditer(text):
            w = m.group(1).lower()
            out.append((float(WORD_NUMBERS.get(w, ORDINALS.get(w))), 0))
    return out


def _round(x, dec):
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP))


def same_number(written, dec, value):
    """True if `written` (with `dec` decimals) is `value`, or `value` rounded to `dec` decimals, either as it is
    or as a percentage. A tie counts as either rounding: 0.1015 may be written as 10.1 or 10.2 points."""
    written = abs(written)        # the sign is checked by the direction score, not here ("-0.4" vs "−0.4")
    if dec > 6:
        return any(abs(written - v) < 1e-9 for v in (abs(value), abs(value) * 100))
    half = 0.5 * 10 ** -dec + 1e-9
    return any(abs(written - v) <= half for v in (abs(value), abs(value) * 100))


def number_found(value, answer_numbers):
    return any(same_number(w, d, value) for w, d in answer_numbers)


# ------------------------------------------------------------------------------------------- names
def name_mentions(text):
    """[(written name, names it can stand for)] for the driver, team, circuit and country names the Part A
    extractor finds in `text`. A written name may be a surname ("Ricciardo's"), a team's longer form
    ("Red Bull Racing") or a circuit's town ("Monza"); the canonical names come from the gazetteer."""
    from nlu.gazetteer import get_gazetteer
    gaz = get_gazetteer()
    out = []
    for m in extract(str(text)).mentions:
        if m.kind == "driver":
            names = [gaz.drivers[i]["name"] for i in m.ids]
        elif m.kind == "constructor":
            names = [gaz.constructors[i]["name"] for i in m.ids]
        elif m.kind == "dual":
            names = [gaz.constructors[i]["name"] for i in m.ids] + [gaz.drivers[i]["name"] for i in m.alt_ids]
        elif m.kind == "circuit":
            names = [gaz.circuits[i][k] for i in m.ids for k in ("name", "location")]
        elif m.kind == "country":
            names = [str(i) for i in m.ids]
        else:
            continue
        out.append((m.text, names))
    return out


def _in_context(phrase, ctx_norm):
    p = norm_phrase(phrase)
    return bool(p) and f" {p} " in ctx_norm


def name_found(name, answer):
    """A gold name is in the answer: the full name, or (for a person) the surname."""
    a = fold(answer)
    n = fold(name).strip()
    if not n:
        return True
    if n in a:
        return True
    parts = n.split()
    return len(parts) > 1 and parts[-1] in a and len(parts[-1]) > 2


# ------------------------------------------------------------------------------------------- gold values
def _rows_of(item_results, template):
    for r in item_results:
        if r["template"] == template:
            return r["rows"]
    return []


def gold_values(spec_list, item_results):
    """The values an answer must contain, read from the rows.

    Each spec: {"template", "column", optional "rows": "all" | k (first k rows, default 1),
    "where": {"column", "regex", "negate"}, "argmax": column, "split": separator}.
    """
    values = []
    for spec in spec_list:
        rows = _rows_of(item_results, spec["template"])
        if "where" in spec:
            w = spec["where"]
            rx = re.compile(w["regex"])
            rows = [r for r in rows if bool(rx.search(str(r.get(w["column"])))) != bool(w.get("negate"))]
        if "argmax" in spec:
            col = spec["argmax"]
            vals = [r[col] for r in rows if r.get(col) is not None]
            best = max(vals) if vals else None
            rows = [r for r in rows if r.get(col) == best]
        n = spec.get("rows", 1)
        rows = rows if n == "all" else rows[:n]
        for r in rows:
            v = r.get(spec["column"])
            for x in (v if isinstance(v, list) else [v]):
                if x is None:
                    continue
                if spec.get("split") and isinstance(x, str):
                    x = x.split(spec["split"])[0].strip()
                values.append(x)
    return values


def _as_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"[-+]?\d+(\.\d+)?", v.strip()):
        return float(v)
    return None


def correctness(answer, gold):
    """(all found, share found, missing values)."""
    if not gold:
        return None, None, []
    nums = numbers(answer, words=True)
    nums += [(float(m.group(1)), 0) for m in re.finditer(r"\bP(\d+)\b", answer)]
    missing = []
    for g in gold:
        x = _as_number(g)
        if x == 0:     # "nobody changed teams" answers a count of 0
            ok = number_found(0.0, nums) or bool(re.search(r"\b(no|none|nobody|no one|zero)\b", answer, re.I))
        else:
            ok = number_found(x, nums) if x is not None else name_found(str(g), answer)
        if not ok:
            missing.append(g)
    found = len(gold) - len(missing)
    return not missing, found / len(gold), missing


# ------------------------------------------------------------------------------------------- faithfulness
def _walk(value, nums, texts):
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        nums.add(float(value))
    elif isinstance(value, str):
        texts.append(value)
        nums.update(v for v, _ in numbers(value))
    elif isinstance(value, dict):
        for k, v in value.items():
            _walk(v, nums, texts)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _walk(v, nums, texts)


def context_facts(ctx):
    """(set of numbers, folded text) of a context dict: every value, and the numbers inside its strings."""
    nums, texts = set(), []
    _walk(ctx, nums, texts)
    return nums, fold(" | ".join(texts))


def faithfulness(answer, ctx):
    """(faithful, extra numbers, extra names): anything in the answer that is not in the context dict."""
    ctx_values, ctx_folded = context_facts(ctx)
    extra_numbers = []
    for w, d in numbers(answer):
        if any(same_number(w, d, v) for v in ctx_values):
            continue
        extra_numbers.append(w)
    # number words two..twenty used as a count ("three wins"); "one" is too common to check, and "the two
    # drivers" or "the same three features" refer to things already named
    for m in re.finditer(r"\b(?<!the )(?<!these )(?<!both )(two|three|four|five|six|seven|eight|nine|ten|eleven|"
                         r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\s+"
                         r"(\w+\s+)?(wins|victories|podiums|poles|races|grands prix|points|starts|stops|pit stops|"
                         r"titles|laps|seasons|places|finishes|retirements|times|failures|drivers|teams)\b",
                         _BENIGN.sub(" ", answer), re.I):
        v = float(WORD_NUMBERS[m.group(1).lower()])
        if v not in ctx_values:
            extra_numbers.append(m.group(1).lower())
    ctx_norm = f" {norm_phrase(ctx_folded)} "
    extra_names = [written for written, names in name_mentions(answer)
                   if not any(_in_context(n, ctx_norm) for n in [written] + names)]
    return not extra_numbers and not extra_names, extra_numbers, extra_names


# ------------------------------------------------------------------------------------------- refusal
_NEGATION = re.compile(
    r"(do(es)?n['’]?t|do(es)? not|is not|isn['’]?t|are not|aren['’]?t|cannot|can['’]?t|could not|unable to|"
    r"\bno\b|\bnot\b|\bnone\b|\bwithout\b|\binsufficient\b|\bmissing\b)", re.I)


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


_NON_ANSWER = re.compile(r"ready to help|let me know (what|your)|what would you like to know|please (ask|provide) "
                         r"(your|a|the) question", re.I)


def non_answer(answer):
    """The model did not answer at all (it asked for a question that was in the prompt)."""
    return bool(_NON_ANSWER.search(answer))


def refused(answer, asked):
    """The answer says the asked thing is not in the results: one sentence has a negation and the asked
    thing (`asked` is a regex such as "tyre|compound"). A scope sentence about something else
    ("sprint races are not included") does not count."""
    rx = re.compile(asked, re.I)
    return any(_NEGATION.search(s) and rx.search(s) for s in _sentences(answer))


# ------------------------------------------------------------------------------------------- explanations
# How each feature can be named in a fan-facing explanation, besides its exact label. Aliases are tried in
# this order and a matched span is not reused, so the specific features (the grid slot's podium history,
# rivals ahead) are found before the general words ("grid", "qualifying"). TEAM stands for "team" or the
# team's name ("McLaren's points share"). Facts quoted from the graph ("3 wins", "best finish of 2nd") are not
# feature names, so the general words "wins", "best finish" and "average finish" alone are not aliases.
FEATURE_ALIASES = [
    ("circuit_grid_prior", [r"podium rate from (his|her|this|that|the) (grid|starting|slot|position)",
                            r"podium (rate|history) from (pole|p\d+|grid[- ]?\d+|the front)",
                            r"grid[- ]slot('s)? podium (history|rate)", r"history of (this|the|that) grid slot",
                            r"(this|that|the) grid slot (at|has|historically)", r"from (this|that) grid slot at"]),
    ("strong_cars_ahead", [r"top-?3-?rated drivers", r"(three|3) top-?rated drivers",
                           r"strong (cars|drivers|rivals) (starting )?ahead", r"rivals (starting )?ahead",
                           r"drivers? (starting )?ahead of him"]),
    ("grid_penalty_d", [r"places? (lost|gained) from qualifying", r"grid penalt", r"qualifying to (the )?grid"]),
    ("quali_source", [r"qualifying position taken from the grid"]),
    ("pit_lane_start", [r"pit[- ]lane start", r"start(s|ed)? from the pit"]),
    ("team_circuit_podium", [r"TEAM's podium rate at (this|the) (circuit|track)",
                             r"TEAM's (record|podiums?) at (this|the) (circuit|track)"]),
    ("drv_circuit_podium", [r"podium rate at (this|the) (circuit|track)", r"podium rate at [a-z]",
                            r"podiums? at (this|the) (circuit|track)", r"record at (this|the) (circuit|track)"]),
    ("drv_circuit_starts", [r"starts at (this|the) (circuit|track)", r"(earlier|prior|previous) starts at",
                            r"races? at (this|the) (circuit|track)", r"starts here"]),
    ("circuit_overtaking", [r"places changed", r"overtaking"]),
    ("con_form_podium_rank", [r"rank of the team's podium form", r"TEAM's podium[- ]form rank"]),
    ("drv_form_podium_rank", [r"rank of (the driver's|his|her) podium form", r"podium[- ]form rank",
                              r"rank(ed|ing)? (in|for) podium form"]),
    ("drv_form_finish_rank", [r"rank of (the driver's|his|her) average finish", r"average[- ]finish rank"]),
    ("team_elo_rank", [r"rank of the team's elo", r"TEAM's elo rank"]),
    ("drv_elo_rank", [r"rank of (the driver's|his|her) elo", r"\belo rank"]),
    ("team_elo", [r"TEAM('s)? elo\b"]),
    ("drv_elo", [r"\belo\b"]),
    ("con_form_podium", [r"TEAM's (recent )?podium (rate|form)", r"TEAM's recent podiums"]),
    ("con_form_best", [r"TEAM's (recent )?best finish"]),
    ("con_form_mech", [r"mechanical failure rate", r"recent mechanical", r"TEAM's (recent )?reliability"]),
    ("con_champ_pos", [r"TEAM's (championship|standings) (position|place)", r"constructors'? (championship|standings)"]),
    ("con_points_share", [r"TEAM's points", r"leading team", r"TEAM's share", r"TEAM matching the leader"]),
    ("drv_points_share", [r"(his|her|driver's) points share", r"points as a share of the leader",
                          r"share of the leader's points", r"(his|her) share of the leader"]),
    ("drv_champ_pos", [r"championship (position|place|lead)", r"(standings|championship) (position|place)",
                       r"place in the (drivers'? )?(championship|standings)", r"in the standings"]),
    ("drv_wins", [r"wins so far", r"wins (this|that) season", r"(no|zero) wins"]),
    ("season_opener", [r"first race of the season", r"season opener"]),
    ("drv_form_podium", [r"recent podium (rate|form)", r"recent podiums", r"podium form", r"recent form"]),
    ("drv_form_finish", [r"recent average finish"]),
    ("drv_form_dnf", [r"retirement rate", r"recent retirements", r"\bdnf"]),
    ("drv_form_n", [r"earlier races behind the form"]),
    ("drv_starts", [r"(earlier|career) grand prix starts", r"career starts", r"experience"]),
    ("team_starts", [r"TEAM's (earlier|past|many|long history of) (races|starts)", r"TEAM's experience",
                     r"TEAM's long history"]),
    ("rookie_season", [r"first season", r"rookie"]),
    ("drv_age", [r"\bage\b", r"years old"]),
    ("field_size", [r"number of starters", r"field size", r"size of the field"]),
    ("years_since_reg_change", [r"rule change", r"regulation change"]),
    ("season", [r"season (factor|feature|effect)", r"\bthe season itself\b"]),
    ("quali_pos_d", [r"qualifying (position|result|spot)", r"qualif(ied|ying) (in )?(p\d+|first|second|third|\d+)",
                     r"\bqualified\b", r"\bqualifying\b"]),
    ("grid_f", [r"grid (slot|position)", r"starting (slot|position|grid)", r"\bpole\b", r"\bgrid\b"]),
]


def _norm(text):
    return (str(text).lower().replace("’", "'").replace("‘", "'")
            .replace("‑", "-").replace("–", "-").replace("—", "-"))


def features_named(text, labels, team=None):
    """Features an explanation names: by an exact label of two or more words, else by an alias."""
    t = _norm(text)
    named, spans = [], []

    def take(f, m):
        if any(s < m.end() and m.start() < e for s, e in spans):
            return
        spans.append((m.start(), m.end()))
        if f not in named:
            named.append(f)

    for f, label in sorted(labels.items(), key=lambda kv: -len(kv[1])):
        if len(label.split()) >= 2:
            for m in re.finditer(re.escape(_norm(label)), t):
                take(f, m)
    team_rx = r"(?:team|constructor" + (("|" + re.escape(_norm(team))) if team else "") + r")"
    for f, aliases in FEATURE_ALIASES:
        for alias in aliases:
            for m in re.finditer(alias.replace("TEAM", team_rx), t):
                take(f, m)
    return named


_UP = re.compile(r"\b(up|rais\w*|increas\w*|boost\w*|lift\w*|help\w*|higher|positive|in (his|her) favou?r|"
                 r"add(s|ed|ing)?|strengthen\w*|support\w*)\b|\+\s?\d", re.I)
_DOWN = re.compile(r"\b(down|lower\w*|decreas\w*|reduc\w*|cut|hurt\w*|negative|against|subtract\w*|drag\w*|"
                   r"weigh\w* on|pull\w* (it |the estimate )?down|count\w* against)\b|[-−–]\s?\d", re.I)


def _clauses(text):
    text = _norm(text)
    """Sentences split further at "but", "while", "whereas" and semicolons, so one clause has one direction."""
    parts = re.split(r"(?<=[.!?])\s+|\n+|;|,?\s+\b(?:but|while|whereas|although|however)\b", text)
    return [p for p in parts if p and p.strip()]


def explanation_fidelity(text, context, labels):
    """Fidelity of one explanation against its own context (prediction/explain.py build_context)."""
    contrib = {c["feature"]: c["contribution"] for c in context["pushed_up"] + context["pushed_down"]}
    top3 = [f for f, _ in sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]]
    team = context.get("team")
    named = features_named(text, labels, team)
    in_top = [f for f in named if f in contrib]
    precision = len(in_top) / len(named) if named else None
    top3_recall = sum(f in named for f in top3) / len(top3) if top3 else None
    checked = agree = 0
    for f in in_top:
        if abs(contrib[f]) < 0.005:           # under half a point: "no real effect" is also correct wording
            continue
        sents = [s for s in _clauses(text) if f in features_named(s, labels, team)]
        if not sents:
            continue
        up = any(_UP.search(s) for s in sents)
        down = any(_DOWN.search(s) for s in sents)
        if up == down:
            continue                          # the sentence says both or neither: direction not decidable
        checked += 1
        agree += (up and contrib[f] > 0) or (down and contrib[f] < 0)
    return {"named": named, "named_outside_top": [f for f in named if f not in contrib], "top3": top3,
            "precision": precision, "top3_recall": top3_recall,
            "direction_checked": checked, "direction_agree": agree}


_CAUSAL = re.compile(
    r"\b(caus(e|ed|es|ing)|led to|leads to|lead to|result(s|ed)? in|guarantee\w*|ensur(e|es|ed)|"
    r"due to (his|her)|thanks to|because (of )?(his|her|he|she)|made (him|her) (win|finish)|"
    r"will (win|finish|be on the podium|make the podium))\b", re.I)


def causal_preflag(text):
    """Causal wording; "a 73% chance that he will finish on the podium" is a probability, not a cause."""
    out = []
    for m in _CAUSAL.finditer(text):
        before = text[max(0, m.start() - 60):m.start()].lower()
        if m.group(0).lower().startswith("will") and re.search(r"chance|probabilit|likel|odds", before):
            continue
        out.append(m.group(0))
    return out
