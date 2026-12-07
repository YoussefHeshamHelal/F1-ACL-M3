"""The saved Milestone 1 model, its explanations and the form validation."""

import pytest

from prediction.model import PodiumModel
from prediction.prefill import RaceInfo, prefill, sync_grid_features


@pytest.fixture(scope="module")
def model():
    return PodiumModel()


def test_reproduces_the_milestone1_check_values(model):
    assert round(model.threshold, 4) == 0.3366
    for check in model.meta["checks"]:
        rec = model.row_for(check["raceId"], check["driverId"])
        p = model.predict(rec, no_history={f for f, v in rec.items() if v is None})
        assert round(p.probability, 4) == check["p_podium"]
        assert p.podium == check["podium_call"]


def test_shap_adds_up_and_matches_the_notebook(model):
    rec = model.row_for(1144, 846)
    base, contribs = model.contributions(rec)
    assert abs(base + sum(c[2] for c in contribs) - model.predict(rec).probability) < 1e-9
    top3 = {f: round(c, 4) for f, _v, c in contribs[:3]}
    assert top3 == model.meta["shap_check"]["top3"]


def test_lime_is_deterministic(model):
    rec = model.row_for(1144, 846)
    a, b = model.lime(rec)["weights"], model.lime(rec)["weights"]
    assert [r for r, _ in a] == [r for r, _ in b]
    assert [w for _, w in a] == pytest.approx([w for _, w in b], abs=1e-12)


def test_missing_and_out_of_range_values_are_refused(model):
    rec = model.row_for(1144, 846)
    bad = dict(rec, grid_f=40, drv_age=None)
    errors = model.validate(bad)
    assert any("Starting grid slot" in e and "outside the valid range" in e for e in errors)
    assert any("age" in e and "required" in e for e in errors)
    with pytest.raises(ValueError):
        model.predict(bad)


def test_no_history_only_for_the_nullable_features(model):
    rec = dict(model.row_for(1144, 846), drv_form_podium=None)
    assert model.validate(rec, no_history={"drv_form_podium"}) == []
    assert model.validate(rec, no_history={"drv_form_podium", "grid_f"})


def test_chat_prefill_uses_real_values_and_marks_the_message_values():
    model, info = PodiumModel(), RaceInfo()
    pf = prefill(model, info, 846, 1126, grid_position=1)
    assert pf.source["grid_f"] == "message" and pf.record["grid_f"] == 1
    assert pf.source["drv_elo"] == "data"
    assert pf.context.actual_finish == "P1"
    assert pf.record["grid_penalty_d"] == pf.record["grid_f"] - pf.record["quali_pos_d"]


def test_grid_sync_reproduces_the_milestone1_values(model):
    rows = model.table[model.table["raceId"] == 1144]
    for _, r in rows.iterrows():
        rec = model.row_for(1144, r["driverId"])
        before = dict(rec)
        sync_grid_features(model, 1144, r["driverId"], rec)
        assert rec["strong_cars_ahead"] == before["strong_cars_ahead"]
        assert rec["circuit_grid_prior"] == pytest.approx(before["circuit_grid_prior"])
