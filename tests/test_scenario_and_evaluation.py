"""Vehikel (Reproduzierbarkeit, Lage der Stopps) und Auswertung (Analyse, drei Experimente) - schnelle Parameter über Funktionsargumente."""

import numpy as np
import pytest

import kn_constants as C
import kn_evaluation as E
import kn_game as G
import kn_scenario as S


def test_generate_is_reproducible_and_shaped():
    a, b = S.generate(8, "uniform", 5), S.generate(8, "uniform", 5)
    assert np.array_equal(a.xy, b.xy) and a.xy.shape == (9, 2) and a.n == 8
    assert np.allclose(a.xy[0], [C.AREA / 2, C.AREA / 2]) and (a.xy >= 0).all() and (a.xy <= C.AREA).all()
    assert not np.array_equal(a.xy, S.generate(8, "uniform", 6).xy)
    with pytest.raises(ValueError):
        S.generate(4, "bogus", 0)


def test_clustered_stops_are_closer_together_than_uniform_ones():
    def mean_nn(inst):
        d = inst.dist()[1:, 1:] + np.eye(inst.n) * 1e9
        return d.min(axis=1).mean()
    uniform = np.mean([mean_nn(S.generate(10, "uniform", s)) for s in range(20)])
    clustered = np.mean([mean_nn(S.generate(10, "clustered", s)) for s in range(20)])
    assert clustered < uniform


def test_analyse_default_is_consistent():
    a = E.analyse(E.Settings(n=6))
    assert a.n == 6 and a.grand == pytest.approx(a.c[-1]) and a.savings == pytest.approx(a.alone.sum() - a.grand) and a.savings > 0
    for k in E.METHODS:
        assert a.alloc[k].sum() == pytest.approx(a.grand)
        ex, mask, ok = a.stability[k]
        assert ok == (ex <= 1e-7) and 1 <= mask < 63
    assert a.core_nonempty == (a.intervals is not None) and len(a.intervals) == 6
    assert a.stability["nucleolus"][2] and len(a.levels) >= 1 and a.stability["nucleolus"][0] == pytest.approx(a.eps, abs=1e-6)
    assert a.eps == pytest.approx(a.levels[0], abs=1e-6)
    assert sorted(a.grand_tour()) == list(range(6))


def test_large_n_runs():
    a = E.analyse(E.Settings(n=C.N_MAX))
    assert a.n == C.N_MAX and len(a.grand_tour()) == C.N_MAX and a.stability["nucleolus"][2]


def test_game_cache_returns_the_same_values_as_direct_computation():
    inst, dist, c, parent, dp = E.game(6, "uniform", 4)
    c2, _, _ = G.tsp_values(S.generate(6, "uniform", 4).dist())
    assert np.array_equal(c, c2)


def test_core_experiment_shape_and_invariants():
    r = E.core_experiment(n=5, seeds=range(900000, 900008))
    for layout in C.LAYOUTS:
        v = r[layout]
        assert v["n_inst"] == 8 and 0 <= v["shapley_out"] <= 1 and v["nuc_in_core"] == v["nonempty"] and v["eps_rel_max"] >= v["eps_rel"] and v["l1"] > 0 and v["stages"] >= 1 and -1 <= v["corr"] <= 1


def test_scaling_experiment_shape():
    rows = E.scaling_experiment(ns=(4, 5), seeds=range(910000, 910006))
    assert [r["n"] for r in rows] == [4, 5]
    assert all(0 <= r["shapley_out"] <= 1 and r["width"] > 0 and r["stages"] >= 1 for r in rows)


def test_empty_core_search_is_reproducible_and_monotone():
    a = E.empty_core_search(5, restarts=2, steps=15, seed=3)
    b = E.empty_core_search(5, restarts=2, steps=15, seed=3)
    assert a == b and len(a["histories"]) == 2 and all(len(h) == 16 for h in a["histories"])
    for h in a["histories"]:
        assert all(h[i + 1] >= h[i] - 1e-12 for i in range(len(h) - 1))                    # Hill Climbing: nie schlechter
    assert a["best"] == max(h[-1] for h in a["histories"])
