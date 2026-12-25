"""SETTING_SPECS-Permalink-Muster, Presets und Zufalls-Seed-Button (Standardmuster des Portfolios, vgl. nash_presets.py)."""

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional

import streamlit as st

import kn_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: Optional[float] = None
    hi: Optional[float] = None


def _choice(options):
    def cast(value):
        value = str(value)
        if value not in options:
            raise ValueError(value)
        return value
    return cast


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "layout_select": SettingSpec("layout", _choice(C.LAYOUTS), "uniform"),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"n": "n_slider", "layout": "layout_select", "seed": "seed_input"}
STEPS = {"n_slider": C.N_STEP}

PRESETS = {
    "Standardfall (8 Spediteure)": {"n": 8, "layout": "uniform", "seed": 35},
    "Zwei Ballungszentren": {"n": 8, "layout": "clustered", "seed": 35},
    "Sechs Spediteure": {"n": 6, "layout": "uniform", "seed": 35},
    "Shapley nicht im Kern": {"n": 8, "layout": "uniform", "seed": 12},
    "Vier Spediteure": {"n": 4, "layout": "uniform", "seed": 35},
    "Drei Spediteure (Kern-Dreieck)": {"n": 3, "layout": "uniform", "seed": 57},
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
                if isinstance(value, float) and not math.isfinite(value):
                    continue
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
                st.session_state[state_key] = value
            except (ValueError, TypeError):
                pass
    for key, step in STEPS.items():
        if key in st.session_state:
            spec = SETTING_SPECS[key]
            snapped = spec.lo + round((st.session_state[key] - spec.lo) / step) * step
            st.session_state[key] = int(min(spec.hi, max(spec.lo, snapped)))
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = PRESETS[name][key]


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)


PRESET_HELP = {
    "Standardfall (8 Spediteure)": "Gemeinsame Tour 328,7 km. Der Kern ist nicht leer: selbst im besten Fall hat jede Koalition mindestens 15,5 km (4,7 % der Gesamtkosten) Luft. Der Nukleolus liegt im Kern, aber weit vom Shapley-Wert entfernt (Abstand 13,8 % der Gesamtkosten); seine Berechnung durchläuft 22 Stufen (Überschuss-Niveaus).",
    "Zwei Ballungszentren": "Stopps in zwei Ballungszentren, gemeinsam 152,0 km: der Nukleolus weicht mit 11 % der Gesamtkosten vom Shapley-Wert ab (Spediteur 3 trägt 67,3 statt 66,7 km, Spediteur 8 trägt 38,9 statt 37,8 km). Die proportionale Aufteilung liegt außerhalb des Kerns.",
    "Sechs Spediteure": "6 Spediteure, gemeinsam 311,2 km: der Kern hat Luft von mindestens 14,5 km (4,7 %). Nukleolus und Shapley-Wert liegen beide im Kern, unterscheiden sich um 10,8 % der Gesamtkosten.",
    "Shapley nicht im Kern": "Das Vehikel aus shapley-demo, in dem der Shapley-Wert eine Koalition benachteiligt (2,95 km Überschuss): der Kern ist trotzdem nicht leer (Luft 4,7 km) und der Nukleolus liegt in ihm.",
    "Vier Spediteure": "Nur vier Spediteure, gemeinsam 273,0 km: der Kern lässt Spediteur 2 zwischen 69,6 und 124,7 km; Nukleolus (97,2 km) und Shapley-Wert (96,8 km) liegen hier dicht beieinander (Abstand 0,9 % der Gesamtkosten). Proportional und gleiche Ersparnis liegen außerhalb des Kerns.",
    "Drei Spediteure (Kern-Dreieck)": "Drei Spediteure (Seed 57): der Kern ist ein Fünfeck in der Ebene der Anteile. Nukleolus (19,3 / 44,7 / 59,3 km) und Shapley-Wert (17,3 / 48,7 / 57,3 km) liegen beide darin, an verschiedenen Stellen.",
}
