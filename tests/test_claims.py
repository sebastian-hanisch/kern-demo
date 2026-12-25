"""Jede Zahl aus PRESET_HELP und README: Presets exakt (deterministische LPs, auf die gezeigte Rundung), Mehr-Instanz-Befunde mit großzügigen Bändern
(CI installiert die neueste numpy/scipy - keine Aussage hängt an einem einzelnen chaotischen Lauf)."""

import numpy as np
import pytest

import kn_constants as C
import kn_core as K
import kn_evaluation as E
import kn_game as G
import kn_presets as P
import kn_scenario as S


def analyse_preset(name):
    p = P.PRESETS[name]
    return E.analyse(E.Settings(p["n"], p["layout"], p["seed"]))


# --- Presets ----------------------------------------------------------------------------------------------------------------------------------


def test_preset_standard():
    a = analyse_preset("Standardfall (8 Spediteure)")
    assert a.grand == pytest.approx(328.7, abs=0.05) and a.eps == pytest.approx(-15.45, abs=0.005) and -a.eps / a.grand == pytest.approx(0.047, abs=0.0005)
    assert len(a.levels) == 22 and a.core_nonempty
    assert np.abs(a.alloc["nucleolus"] - a.alloc["shapley"]).sum() / a.grand == pytest.approx(0.138, abs=0.0005)
    assert a.alone.sum() == pytest.approx(797.9, abs=0.05)
    assert a.alloc["nucleolus"] == pytest.approx([18.0, 43.1, 49.0, 53.9, 28.6, 37.6, 39.0, 59.4], abs=0.05)
    assert a.alloc["shapley"] == pytest.approx([11.5, 51.9, 53.8, 41.3, 34.3, 34.7, 38.4, 62.9], abs=0.05)
    assert a.stability["nucleolus"][2] and a.stability["shapley"][2]


def test_preset_clustered():
    a = analyse_preset("Zwei Ballungszentren")
    assert a.grand == pytest.approx(152.0, abs=0.05) and a.eps == pytest.approx(-4.96, abs=0.005) and -a.eps / a.grand == pytest.approx(0.033, abs=0.0005) and len(a.levels) == 72
    assert np.abs(a.alloc["nucleolus"] - a.alloc["shapley"]).sum() / a.grand == pytest.approx(0.11, abs=0.005)
    assert a.alloc["nucleolus"][2] == pytest.approx(67.3, abs=0.05) and a.alloc["shapley"][2] == pytest.approx(66.7, abs=0.05) and a.alloc["nucleolus"][7] == pytest.approx(38.9, abs=0.05) and a.alloc["shapley"][7] == pytest.approx(37.8, abs=0.05)
    assert not a.stability["proportional"][2] and a.stability["proportional"][0] == pytest.approx(26.2, abs=0.05)


def test_preset_six_carriers():
    a = analyse_preset("Sechs Spediteure")
    assert a.grand == pytest.approx(311.2, abs=0.05) and a.eps == pytest.approx(-14.51, abs=0.005) and -a.eps / a.grand == pytest.approx(0.047, abs=0.0005)
    assert a.stability["nucleolus"][2] and a.stability["shapley"][2]
    assert np.abs(a.alloc["nucleolus"] - a.alloc["shapley"]).sum() / a.grand == pytest.approx(0.108, abs=0.0005)


def test_preset_shapley_not_in_core():
    a = analyse_preset("Shapley nicht im Kern")
    assert a.stability["shapley"][0] == pytest.approx(2.95, abs=0.005) and not a.stability["shapley"][2]
    assert a.core_nonempty and a.eps == pytest.approx(-4.66, abs=0.005) and a.stability["nucleolus"][2]
    assert a.grand == pytest.approx(310.4, abs=0.05) and np.abs(a.alloc["nucleolus"] - a.alloc["shapley"]).sum() / a.grand == pytest.approx(0.143, abs=0.0005)
    assert a.stability["nucleolus"][0] == pytest.approx(a.eps, abs=1e-6)                     # größter Überschuss des Nukleolus = Least-Core-Wert


def test_preset_four_carriers():
    a = analyse_preset("Vier Spediteure")
    assert a.grand == pytest.approx(273.0, abs=0.05) and a.alone.sum() == pytest.approx(368.7, abs=0.05) and a.eps == pytest.approx(-5.69, abs=0.005) and len(a.levels) == 5
    assert -a.eps / a.grand == pytest.approx(0.021, abs=0.0005)
    assert a.alloc["nucleolus"] == pytest.approx([14.2, 97.2, 112.7, 48.9], abs=0.05)
    assert np.abs(a.alloc["nucleolus"] - a.alloc["shapley"]).sum() / a.grand == pytest.approx(0.009, abs=0.0005) and a.intervals[1] == pytest.approx((69.6, 124.7), abs=0.05)
    assert a.alloc["shapley"] == pytest.approx([15.5, 96.8, 112.4, 48.3], abs=0.05)
    assert not a.stability["proportional"][2] and not a.stability["equal"][2]


def test_preset_three_carriers_polygon():
    a = analyse_preset("Drei Spediteure (Kern-Dreieck)")
    assert a.grand == pytest.approx(123.3, abs=0.05) and a.alone.sum() == pytest.approx(184.6, abs=0.05) and a.eps == pytest.approx(-12.63, abs=0.005)
    assert a.alloc["nucleolus"] == pytest.approx([19.3, 44.7, 59.3], abs=0.05) and a.alloc["shapley"] == pytest.approx([17.3, 48.7, 57.3], abs=0.05)
    poly = E.core_polygon_3(a.c)
    assert len(poly) == 5
    got = sorted((round(p[0], 1), round(p[1], 1)) for p in poly)
    assert got == sorted([(25.3, 26.0), (37.4, 26.0), (37.4, 39.2), (1.3, 75.3), (1.3, 50.1)])


def test_default_triangle_of_the_first_three_carriers_has_nucleolus_close_to_shapley():
    """Standardfall, Spediteure 1-3 (= Vehikel n=3, Seed 35): Nukleolus und Shapley-Wert liegen unter 0,05 km auseinander (beide 17,9 / 123,7 / 113,7 gerundet)."""
    a = E.analyse(E.Settings(3, "uniform", 35))
    assert a.alloc["nucleolus"] == pytest.approx(a.alloc["shapley"], abs=0.05)
    assert a.alloc["nucleolus"] == pytest.approx([17.9, 123.7, 113.7], abs=0.05)


# --- Experimente --------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def core_res():
    return E.core_experiment()


def test_core_is_never_empty_and_nucleolus_always_in_it(core_res):
    for lay in C.LAYOUTS:
        r = core_res[lay]
        assert r["n_inst"] == 40 and r["nonempty"] == 1.0 and r["nuc_in_core"] == 1.0 and r["eps_rel_max"] < 0


def test_core_slack_and_width(core_res):
    u, c = core_res["uniform"], core_res["clustered"]
    assert -0.045 < u["eps_rel"] < -0.025 and -0.07 < c["eps_rel"] < -0.04                  # gemessen -3,4 % / -5,2 %
    assert 0.18 < u["width"] < 0.28 and 0.32 < c["width"] < 0.44                            # gemessen 23 % / 38 %


def test_shapley_outside_the_core_is_rare_and_layout_dependent(core_res):
    u, c = core_res["uniform"], core_res["clustered"]
    assert 0.05 < u["shapley_out"] < 0.30 and c["shapley_out"] < 0.10                       # gemessen 15 % / 0 %


def test_nucleolus_and_shapley_differ_systematically(core_res):
    u, c = core_res["uniform"], core_res["clustered"]
    assert 0.08 < u["l1"] < 0.15 and 0.11 < c["l1"] < 0.20                                  # gemessen 11 % / 15 %
    assert u["corr"] < -0.25 and c["corr"] < -0.25                                          # gemessen -0,57 / -0,72


def test_scaling_trends():
    rows = E.scaling_experiment()
    assert [r["n"] for r in rows] == [4, 5, 6, 7, 8] and all(r["nonempty"] == 1.0 for r in rows)
    assert rows[-1]["l1"] > 2.5 * rows[0]["l1"] and rows[-1]["stages"] > 2 * rows[0]["stages"]
    assert rows[0]["shapley_out"] < 0.10 and rows[-1]["shapley_out"] > rows[0]["shapley_out"]
    assert rows[-1]["width"] < rows[0]["width"]                                             # gemessen 26 % -> 21 %


def test_empty_core_search_does_not_find_an_empty_core_but_approaches_zero():
    for n in C.SEARCH_NS:
        r = E.empty_core_search(n, C.SEARCH_RESTARTS, C.SEARCH_STEPS, C.SEARCH_SEED)
        assert r["best"] <= 1e-7                                                            # keine Instanz mit leerem Kern gefunden
        assert r["best"] > -0.005                                                           # aber die Suche kommt bis auf 0,5 % der Gesamtkosten an 0 heran
        assert np.mean([h[0] for h in r["histories"]]) < -0.01                              # Zufallsstarts liegen deutlich tiefer


def test_readme_scaling_numbers():
    rows = {r["n"]: r for r in E.scaling_experiment()}
    lo, hi = rows[4], rows[8]
    assert lo["shapley_out"] == 0.0 and hi["shapley_out"] == pytest.approx(0.20, abs=0.101)          # 0 % -> 20 % (bei 20 Instanzen je Zahl Schritte von 5 %)
    assert lo["l1"] == pytest.approx(0.041, abs=0.01) and hi["l1"] == pytest.approx(0.117, abs=0.03)
    assert lo["width"] == pytest.approx(0.26, abs=0.04) and hi["width"] == pytest.approx(0.21, abs=0.04)
    assert lo["stages"] == pytest.approx(4.0, abs=0.8) and hi["stages"] == pytest.approx(15.1, abs=1.5)


def test_readme_search_numbers():
    r5 = E.empty_core_search(5, C.SEARCH_RESTARTS, C.SEARCH_STEPS, C.SEARCH_SEED)
    r6 = E.empty_core_search(6, C.SEARCH_RESTARTS, C.SEARCH_STEPS, C.SEARCH_SEED)
    assert -0.0008 < r5["best"] < 0 and -0.0015 < r6["best"] < 0                                     # gemessen -0,035 % und -0,056 %
    starts = np.mean([h[0] for r in (r5, r6) for h in r["histories"]])
    assert -0.06 < starts < -0.03                                                                    # gemessen -4,2 %


def test_readme_core_stages_and_shapley_excess(core_res):
    assert core_res["uniform"]["stages"] == pytest.approx(13.0, abs=2.0) and core_res["clustered"]["stages"] == pytest.approx(12.6, abs=2.0)
    assert core_res["uniform"]["eps_rel_max"] == pytest.approx(-0.0038, abs=0.002) and core_res["clustered"]["eps_rel_max"] == pytest.approx(-0.0033, abs=0.002)


def test_hand_placed_six_stops_have_an_empty_core():
    """README/App: im Modell der Demo (Depot in der Mitte, euklidisch) hat eine von Hand gesetzte Lage mit sechs Stopps einen leeren Kern (Beispiel 2.1 bei Faigle u. a. 1998)."""
    centre = C.AREA / 2
    angles = [np.pi / 2 + 2 * np.pi * k / 3 for k in range(3)]
    xy = np.array([[centre, centre]] + [[centre + r * np.cos(a), centre + r * np.sin(a)] for r in (40.0, 10.0) for a in angles])
    c, _, _ = G.tsp_values(S.Instance(xy, 0, "uniform").dist())
    eps, _ = K.least_core(c, 6)
    assert c[-1] == pytest.approx(225.1, abs=0.05) and eps == pytest.approx(0.79, abs=0.005) and not K.core_nonempty(c, 6)
