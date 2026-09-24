"""AppTest-Rauchtests: Voreinstellung, jedes Preset, Kern-Dreieck-Auswahl, Würfel-Knopf, Permalink-Grenzen, Extremwerte, drei Experimente auf Abruf, Footer."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import kn_constants as C
import kn_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _run(**state):
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


def test_default_run_has_no_exception_and_says_the_core_is_not_empty():
    at = _run()
    _ok(at)
    assert at.metric and any("Der Kern ist nicht leer" in s.value for s in at.success)


@pytest.mark.parametrize("name", list(P.PRESETS))
def test_every_preset_button_runs(name):
    at = _run()
    next(b for b in at.button if b.key == f"preset_{name}").click().run()
    _ok(at)
    p = P.PRESETS[name]
    assert at.session_state["n_slider"] == p["n"] and at.session_state["layout_select"] == p["layout"] and at.session_state["seed_input"] == p["seed"]
    assert at.metric and at.get("plotly_chart")


def test_shapley_outside_the_core_is_reported_for_the_special_seed():
    at = _run(seed_input=12)
    _ok(at)
    assert any("verletzt der Shapley-Wert die Stabilität" in w.value for w in at.warning)


def test_triangle_needs_exactly_three_carriers_and_survives_shrinking_n():
    at = _run()
    _ok(at)
    assert not any("Bitte genau drei" in i.value for i in at.info)
    at.multiselect(key="tri_pick").set_value([1, 2]).run()
    _ok(at)
    assert any("Bitte genau drei" in i.value for i in at.info)
    at.multiselect(key="tri_pick").set_value([2, 6, 8]).run()
    _ok(at)
    at.slider(key="n_slider").set_value(4).run()                        # 6 und 8 gibt es nicht mehr
    _ok(at)
    assert at.session_state["tri_pick"] == [2]


def test_dice_button_changes_the_seed():
    at = _run()
    old = at.session_state["seed_input"]
    next(b for b in at.button if b.label == "🎲 Neues Vehikel generieren").click().run()
    _ok(at)
    assert at.session_state["seed_input"] != old


def test_permalink_values_are_clamped():
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["n"] = "9999"
    at.query_params["layout"] = "clustered"
    at.run()
    _ok(at)
    assert at.session_state["n_slider"] == C.N_MAX and at.session_state["layout_select"] == "clustered"


@pytest.mark.parametrize("kw", [dict(n_slider=C.N_MIN), dict(n_slider=C.N_MAX), dict(layout_select="clustered"), dict(n_slider=4, layout_select="clustered", seed_input=0)])
def test_extreme_settings_run(kw):
    _ok(_run(**kw))


def test_three_carrier_game_shows_the_polygon_caption():
    at = _run(n_slider=3, seed_input=57)
    _ok(at)
    assert any("Der Kern ist ein 5-Eck" in c.value for c in at.caption)


def test_core_experiment_runs_on_demand(monkeypatch):
    monkeypatch.setattr(C, "CORE_SEEDS", tuple(range(900000, 900003)))
    monkeypatch.setattr(C, "CORE_N", 5)
    at = _run()
    next(b for b in at.button if b.key == "core_start").click().run()
    _ok(at)
    assert at.session_state["core_on"] and any("nicht leer (größter Least-Core-Wert" in w.value for w in at.warning)


def test_scaling_experiment_runs_on_demand(monkeypatch):
    monkeypatch.setattr(C, "SCALING_NS", (4, 5))
    monkeypatch.setattr(C, "SCALING_SEEDS", tuple(range(910000, 910004)))
    at = _run()
    next(b for b in at.button if b.key == "scaling_start").click().run()
    _ok(at)
    assert at.session_state["scaling_on"]


def test_search_experiment_runs_on_demand(monkeypatch):
    monkeypatch.setattr(C, "SEARCH_NS", (4,))
    monkeypatch.setattr(C, "SEARCH_RESTARTS", 2)
    monkeypatch.setattr(C, "SEARCH_STEPS", 10)
    at = _run()
    next(b for b in at.button if b.key == "search_start").click().run()
    _ok(at)
    assert at.session_state["search_on"] and any("ein leerer Kern wurde nicht gefunden" in w.value for w in at.warning)


def test_footer_and_grenzen_are_present_and_no_unresolved_f_strings():
    at = _run()
    assert any("Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net)" in c.value for c in at.caption)
    assert any("Wo die Annahmen enden" in s.value for s in at.subheader)
    for el in list(at.caption) + list(at.markdown) + list(at.warning) + list(at.success) + list(at.info):
        assert "de(" not in el.value and "pct(" not in el.value
