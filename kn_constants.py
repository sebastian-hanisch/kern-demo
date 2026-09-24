"""Konstanten der Kern-&-Nukleolus-Demo: Vehikel B "Spediteurs-Kooperation" (wie shapley-demo), Regler, Experimente (Presets nach den Messungen)."""

EPS = 1e-9
TOL = 1e-7                         # Toleranz für "gleich" bei LP-Ergebnissen (Überschreitungen, Fixierungen)
SEED_MAX = 999999

# --- Vehikel B --------------------------------------------------------------------------------------------------------------------------------

AREA = 100.0                       # Gebiet in km
CLUSTER_SIGMA = 8.0                # Streuung der Stopps um die Ballungszentren
N_CLUSTERS = 2
LAYOUTS = ("uniform", "clustered")
LAYOUT_LABELS = {"uniform": "Gleichmäßig verteilt", "clustered": "Zwei Ballungszentren"}

N_MIN, N_MAX, DEFAULT_N, N_STEP = 3, 10, 8, 1
DEFAULT_SEED = 35

# --- Experimente (feste Seeds) ---------------------------------------------------------------------------------------------------------------

CORE_N = 8
CORE_SEEDS = tuple(range(930000, 930040))
SCALING_NS = (4, 5, 6, 7, 8)
SCALING_SEEDS = tuple(range(940000, 940020))
SEARCH_NS = (5, 6)
SEARCH_RESTARTS = 3
SEARCH_STEPS = 250
SEARCH_SEED = 1
