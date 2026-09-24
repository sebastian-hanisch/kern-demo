"""Auswertung: Kern, Least-Core und Nukleolus je Instanz und drei Experimente (Kern über Instanzen, wachsende Spediteurszahl, Suche nach einem leeren Kern)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import kn_constants as C
import kn_core as K
import kn_game as G
import kn_scenario as S


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    layout: str = "uniform"
    seed: int = C.DEFAULT_SEED


@lru_cache(maxsize=256)
def instance(n, layout, seed):
    return S.generate(n, layout, seed)


@lru_cache(maxsize=128)
def game(n, layout, seed):
    inst = instance(n, layout, seed)
    dist = inst.dist()
    c, parent, dp = G.tsp_values(dist)
    return inst, dist, c, parent, dp


METHODS = ("nucleolus", "shapley", "proportional", "equal")
METHOD_LABELS = {"nucleolus": "Nukleolus", "shapley": "Shapley-Wert", "proportional": "Proportional zu den Alleinkosten", "equal": "Gleiche Ersparnis für alle"}


def allocations(c, n):
    x, levels = K.nucleolus(c, n)
    return {"nucleolus": x, "shapley": G.shapley(c, n), "proportional": G.proportional(c, n), "equal": G.equal_savings(c, n)}, levels


@dataclass
class Analysis:
    settings: Settings
    inst: object
    dist: np.ndarray
    c: np.ndarray
    parent: np.ndarray
    dp: np.ndarray
    alloc: dict
    levels: list             # Überschuss-Niveaus der Nukleolus-Berechnung (eine lineare Optimierung je Stufe)
    eps: float               # Least-Core-Wert
    intervals: object        # (min, max) je Spediteur im Kern oder None
    stability: dict          # je Verfahren: (größter Überschuss, Maske, im Kern?)

    @property
    def n(self):
        return self.inst.n

    @property
    def alone(self):
        return G.stand_alone(self.c, self.n)

    @property
    def grand(self):
        return float(self.c[(1 << self.n) - 1])

    @property
    def savings(self):
        return float(self.alone.sum() - self.grand)

    @property
    def core_nonempty(self):
        return self.eps <= C.TOL

    def grand_tour(self):
        return G.tour(self.dist, self.parent, self.dp, (1 << self.n) - 1)


@lru_cache(maxsize=32)
def analyse(settings):
    inst, dist, c, parent, dp = game(settings.n, settings.layout, settings.seed)
    n = inst.n
    alloc, levels = allocations(c, n)
    eps, _ = K.least_core(c, n)
    intervals = K.core_intervals(c, n)
    stab = {}
    for k, x in alloc.items():
        ex, mask = G.core_excess(x, c, n)
        stab[k] = (ex, mask, bool(G.in_core(x, c, n, tol=C.TOL)))
    return Analysis(settings, inst, dist, c, parent, dp, alloc, levels, eps, intervals, stab)


# --- Kern in der Ebene für drei Spediteure ------------------------------------------------------------------------------------------------------


def core_polygon_3(c3):
    """Ecken des Kerns eines Drei-Personen-Kostenspiels in den Koordinaten (x1, x2) (x3 = c(N) - x1 - x2), gegen den Uhrzeigersinn; leere Liste, wenn der Kern leer ist."""
    grand = c3[7]
    rows = []                                   # a1 x1 + a2 x2 <= b
    for mask in range(1, 7):
        a = [(mask >> 0) & 1, (mask >> 1) & 1]
        x3_in = (mask >> 2) & 1
        # x(S) = a1 x1 + a2 x2 + x3_in * (grand - x1 - x2)
        rows.append((np.array([a[0] - x3_in, a[1] - x3_in], dtype=float), c3[mask] - x3_in * grand))
    pts = []
    for (a1, b1), (a2, b2) in [(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]:
        det = a1[0] * a2[1] - a1[1] * a2[0]
        if abs(det) < 1e-12:
            continue
        p = np.linalg.solve(np.array([a1, a2]), np.array([b1, b2]))
        if all(a @ p <= b + 1e-7 for a, b in rows):
            pts.append(p)
    if not pts:
        return []
    pts = np.unique(np.round(np.array(pts), 9), axis=0)
    centre = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))
    return [tuple(map(float, pts[i])) for i in order]


# --- Experiment 1: Kern über Instanzen ---------------------------------------------------------------------------------------------------------


def _instance_stats(c, n):
    alone = G.stand_alone(c, n)
    x, levels = K.nucleolus(c, n)
    phi = G.shapley(c, n)
    eps, _ = K.least_core(c, n)
    iv = K.core_intervals(c, n)
    grand = c[(1 << n) - 1]
    ex_phi = G.core_excess(phi, c, n)[0]
    corr = float(np.corrcoef(alone, x - phi)[0, 1]) if np.std(alone) > 0 and np.std(x - phi) > 1e-12 else 0.0
    return {"nonempty": eps <= C.TOL, "eps_rel": eps / grand, "width": float(np.mean([hi - lo for lo, hi in iv]) / grand) if iv else float("nan"),
            "shapley_out": ex_phi > C.TOL, "shapley_excess_rel": max(ex_phi, 0.0) / grand, "nuc_in_core": bool(G.in_core(x, c, n, tol=C.TOL)), "l1": float(np.abs(x - phi).sum() / grand),
            "corr": corr, "stages": len(levels)}


def core_experiment(n=None, layouts=None, seeds=None):
    n = C.CORE_N if n is None else n
    layouts = C.LAYOUTS if layouts is None else layouts
    seeds = C.CORE_SEEDS if seeds is None else seeds
    out = {}
    for layout in layouts:
        rows = []
        for s in seeds:
            _, _, c, _, _ = game(n, layout, s)
            rows.append(_instance_stats(c, n))
        out[layout] = {"n_inst": len(rows), "nonempty": float(np.mean([r["nonempty"] for r in rows])), "eps_rel": float(np.mean([r["eps_rel"] for r in rows])),
                       "eps_rel_max": float(np.max([r["eps_rel"] for r in rows])), "width": float(np.nanmean([r["width"] for r in rows])),
                       "shapley_out": float(np.mean([r["shapley_out"] for r in rows])), "shapley_excess_rel": float(np.mean([r["shapley_excess_rel"] for r in rows])),
                       "nuc_in_core": float(np.mean([r["nuc_in_core"] for r in rows])), "l1": float(np.mean([r["l1"] for r in rows])), "corr": float(np.mean([r["corr"] for r in rows])),
                       "stages": float(np.mean([r["stages"] for r in rows]))}
    return out


# --- Experiment 2: wachsende Spediteurszahl -----------------------------------------------------------------------------------------------------


def scaling_experiment(ns=None, layout="uniform", seeds=None):
    ns = C.SCALING_NS if ns is None else ns
    seeds = C.SCALING_SEEDS if seeds is None else seeds
    rows = []
    for n in ns:
        stats = [_instance_stats(game(n, layout, s)[2], n) for s in seeds]
        rows.append({"n": n, "nonempty": float(np.mean([r["nonempty"] for r in stats])), "eps_rel": float(np.mean([r["eps_rel"] for r in stats])), "width": float(np.nanmean([r["width"] for r in stats])),
                     "shapley_out": float(np.mean([r["shapley_out"] for r in stats])), "l1": float(np.mean([r["l1"] for r in stats])), "stages": float(np.mean([r["stages"] for r in stats]))})
    return rows


# --- Experiment 3: Suche nach einem leeren Kern ------------------------------------------------------------------------------------------------


def _eps_of_xy(xy, n):
    c, _, _ = G.tsp_values(S.Instance(xy, 0, "uniform").dist())
    return K.least_core(c, n)[0] / c[(1 << n) - 1]


def empty_core_search(n, restarts=3, steps=250, seed=1):
    """Hill Climbing über die Stopp-Koordinaten (Depot fest in der Mitte) mit dem Ziel, den Least-Core-Wert eps*/c(N) möglichst weit über 0 zu treiben (leerer Kern: eps* > 0).
    Rückgabe: bester Verlauf je Restart (Liste von Listen) und der beste je erreichte Wert."""
    rng = np.random.default_rng(seed)
    histories, best = [], -np.inf
    for _ in range(restarts):
        xy = np.vstack([[[C.AREA / 2, C.AREA / 2]], rng.random((n, 2)) * C.AREA])
        e = _eps_of_xy(xy, n)
        hist = [e]
        for _ in range(steps):
            cand = xy.copy()
            i = int(rng.integers(1, n + 1))
            cand[i] = np.clip(cand[i] + rng.normal(0, 8, 2), 0, C.AREA)
            e2 = _eps_of_xy(cand, n)
            if e2 >= e:
                xy, e = cand, e2
            hist.append(e)
        histories.append(hist)
        best = max(best, e)
    return {"n": n, "histories": histories, "best": float(best)}
