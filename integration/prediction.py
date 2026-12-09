"""The prediction view's form state and the Predict action (brief sections 4.a, 4.b and 5, prediction view).

Input modes (brief 4.a):
  1. From the chat: Part A routes "Predict Norris at the 2024 Miami Grand Prix" to `podium_prediction`; Part B's
     `prefill` fills every field. Values the user wrote are "message"; the rest are defaults ("data" = the
     driver's real pre-race value for that race, "default" = training median), shown in gray.
  2. Manual: the same form, started from a driver and race in the data or from typical values, and edited.

A field is shown in gray while it still holds its default; once the user changes it, it is the user's value.
The two derived fields (grid_penalty_d, years_since_reg_change) are computed, read-only, and always gray.

Predict: `PodiumModel.validate` first. Any missing or out-of-range value is refused with a message naming the
field and its range, and no probability is computed. Otherwise Part B scores the row (SHAP and LIME live) with
pre-race graph facts, and Part C's explanation model writes the explanation.
"""

import re
from dataclasses import dataclass, field

from prediction.feature_info import FEATURES as INFO, GROUP_LABELS, apply_derived
from prediction.prefill import Prefill, RaceContext, prefill, sync_grid_features

SOURCE_CAPTION = {
    "message": "from your message",
    "data": "default: this driver's real pre-race value for this race",
    "default": "default: typical value (training median)",
    "derived": "computed from other fields",
    "user": "your value",
}


@dataclass
class FormState:
    record: dict                        # feature -> value (None = empty)
    origin: dict                        # feature -> (value, source) when the form was filled
    no_history: set = field(default_factory=set)
    context: RaceContext = None
    note: str = ""
    origin_label: str = ""              # "chat" | "data" | "manual"

    def source(self, f, value):
        """Where the value shown now comes from: message | data | default | derived | user."""
        if INFO[f].get("derived"):
            return "derived"
        value0, source0 = self.origin.get(f, (None, "default"))
        if _same(value, value0):
            return source0
        return "user"

    def is_gray(self, f, value):
        return self.source(f, value) in ("data", "default", "derived")


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < 1e-9


def _widget_value(f, v):
    if v is None:
        return None
    kind = INFO[f]["kind"]
    if kind in ("int", "bool"):
        return int(round(float(v)))
    return float(v)


def from_prefill(pf: Prefill, origin_label="chat"):
    record = {f: _widget_value(f, v) for f, v in pf.record.items()}
    origin = {f: (record[f], pf.source.get(f, "default")) for f in record}
    return FormState(record=record, origin=origin, no_history=set(pf.no_history), context=pf.context,
                     note=pf.note, origin_label=origin_label)


def manual_form(model):
    """Typical values (training medians) for every field; no driver or race."""
    rec = model.defaults()
    record = {f: _widget_value(f, rec[f]) for f in model.features}
    origin = {f: (record[f], "default") for f in record}
    ctx = RaceContext(driver="the driver")
    return FormState(record=record, origin=origin, context=ctx, origin_label="manual",
                     note="No driver or race chosen: every field starts at a typical value (training median). "
                          "Enter the pre-race values you want to score.")


def prefill_from_slots(model, info, slots):
    """Part A slots of a `podium_prediction` turn -> Part B's pre-filled record."""
    season = slots.season.start if slots.season is not None and slots.season.kind == "single" else None
    return prefill(model, info, slots.driver, slots.race, grid_position=slots.grid_position,
                   quali_position=slots.quali_position, season=season)


RANGE_IN_LABEL = re.compile(r"\d+-\d+|max \d+")


def widget_spec(model, f):
    """Input type, limits (smallest to largest value in the 1950-2024 data), step, unit and help text."""
    info = INFO[f]
    lo, hi = model.valid_range(f)
    kind = info["kind"]
    unit = info.get("unit")
    help_text = info["help"] + (f" Unit: {unit}." if unit else "")
    help_text += f" Valid range: {lo:g} to {hi:g} (smallest and largest value in the 1950-2024 data)."
    if info.get("no_history"):
        help_text += f" Tick 'no history' for: {info['no_history']}."
    # The label shows only the scale of the field ("0-1", "0-3", "max 10"); the unit is in the help.
    scale = [p for p in (unit or "").split(", ") if RANGE_IN_LABEL.fullmatch(p)]
    spec = {"kind": kind, "label": info["label"] + (f" ({scale[0]})" if scale else ""), "help": help_text,
            "group": info["group"], "group_label": GROUP_LABELS[info["group"]],
            "nullable": bool(info.get("no_history")), "derived": bool(info.get("derived"))}
    if kind in ("int", "bool"):
        spec.update(min=int(lo), max=int(hi), step=1, format="%d")
    else:
        step = float(info.get("step", 0.01))
        # one more decimal than the step, so a real pre-race value is shown as it is
        spec.update(min=float(lo), max=float(hi), step=step,
                    format="%.3f" if step < 0.1 else "%.2f" if step < 1 else "%.1f")
    return spec


def resync_grid(model, state, record):
    """After the grid slot changes for a race in the data: re-read the two grid-based features (Part B)."""
    ctx = state.context
    if ctx is None or ctx.race_id is None or ctx.driver_id is None:
        return []
    if model.row_for(ctx.race_id, ctx.driver_id) is None:
        return []
    rec = {f: (None if v is None else float(v)) for f, v in record.items()}
    changed = sync_grid_features(model, ctx.race_id, ctx.driver_id, rec)
    return [(f, _widget_value(f, rec[f])) for f in changed]


def current_record(state, values, no_history):
    """The record that is scored: widget values, "no history" fields empty, derived fields recomputed."""
    rec = {f: (None if f in no_history or values.get(f) is None else float(values[f])) for f in values}
    return apply_derived(rec)


def run_prediction(model, record, no_history, ctx, graph=None, client=None, explain_model=None):
    """Validate, then score and explain. Returns {"errors": [...]} when the record is refused."""
    from llm.explanation import explain
    from llm.models import EXPLANATION_MODEL
    from prediction.service import score_and_explain

    errors = model.validate(record, no_history)
    if errors:
        return {"errors": errors}
    graph_error = None

    def runner(call):
        nonlocal graph_error
        try:
            return graph.run_call(call).rows
        except Exception as exc:            # the prediction still works without graph facts
            graph_error = f"{type(exc).__name__}: {exc}"[:300]
            return []
    out = score_and_explain(model, record, no_history, ctx, runner=runner if graph is not None else None)
    out["graph_error"] = graph_error
    if client is not None:
        out["explanation"] = explain(client, out["prompt"], out["context"], model=explain_model or EXPLANATION_MODEL)
    else:
        out["explanation"] = {"model": None, "prompt": out["prompt"], "result": None, "text": out["fallback"],
                              "fallback": True, "user_message": "API connection error"}
    return out


def finish_label(ctx):
    """The actual finish as it fits the card: "P3", the official outcome alone ("Retired", "Disqualified", ...; the
    reason and the rank are in the help) or "unknown"."""
    if not ctx.actual_finish:
        return "unknown"
    return ctx.actual_finish.split(" (")[0].split(",")[0]


def finish_help(ctx):
    if ctx.actual_finish:
        detail = f"{ctx.actual_finish}. " if finish_label(ctx) != ctx.actual_finish else ""
        return detail + "The real result of this race in the data; it does not change when you edit the fields."
    if ctx.race_id is None:
        return "No race was chosen, so there is no real result to show."
    return f"{ctx.driver or 'This driver'} did not take part in the {ctx.race_label} in the data."
