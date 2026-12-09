"""The Streamlit interface, offline: no Neo4j and no model call (no chat message is answered here).

The full requirement checks with the real graph and models are in eval/check_app.py.
"""
import os

import pytest
from streamlit.testing.v1 import AppTest

from prediction.model import PodiumModel

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture(scope="module")
def model():
    return PodiumModel()


def new_app():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def switch(at, view):
    at.session_state["view"] = view
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def field_help(at, f):
    """The help of a feature's label (definition, valid range and where the value comes from)."""
    label = at.number_input(key=f"f_{f}").label
    return [m.proto.help for m in at.markdown if m.value == label][0]


def styles(at):
    return "".join(h.proto.body for h in at.get("html"))


def test_app_starts_on_the_chat_tab_with_example_questions():
    at = new_app()
    assert [t.label for t in at.tabs][:2] == ["Chat", "Prediction"] and at.session_state["view"] == "Chat"
    assert len(at.chat_input) == 1
    examples = [o for p in at.pills for o in p.options]
    assert any(o.startswith("Predict ") for o in examples) and len(examples) >= 4
    for key in ("model_a", "model_b"):
        assert at.sidebar.selectbox(key=key).value


def test_prediction_form_help_gives_source_and_valid_range(model):
    at = switch(new_app(), "Prediction")
    ni = {n.key: n for n in at.number_input}
    assert {"f_grid_f", "f_drv_age", "f_drv_elo"} <= set(ni)
    assert ni["f_grid_penalty_d"].disabled and ni["f_years_since_reg_change"].disabled
    lo, hi = model.valid_range("grid_f")
    assert f"Valid range: {lo:g} to {hi:g}" in field_help(at, "grid_f")
    assert "Source: default: typical value (training median)." in field_help(at, "grid_f")
    assert ni["f_drv_age"].step == 0.1 and "Unit: years." in field_help(at, "drv_age")
    assert ni["f_drv_form_podium"].label.endswith("(0-1)") and "(" not in ni["f_drv_age"].label
    css = styles(at)
    assert ".st-key-f_drv_elo input" in css and ".st-key-f_grid_f input" in css      # every value is a default


def test_edited_field_is_not_gray_and_says_your_value():
    at = switch(new_app(), "Prediction")
    at.number_input(key="f_drv_elo").set_value(1700.0).run()
    assert ".st-key-f_drv_elo input" not in styles(at)
    assert "Source: your value." in field_help(at, "drv_elo")


def test_form_values_survive_switching_tabs():
    at = switch(new_app(), "Prediction")
    at.number_input(key="f_drv_elo").set_value(1650.0).run()
    switch(switch(at, "Chat"), "Prediction")
    assert at.number_input(key="f_drv_elo").value == 1650.0
