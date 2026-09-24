"""Least Core, Kern-Spielraum und Nukleolus: Handrechnungen, Gegenproben durch Gitter-/Zufallssuche, Struktureigenschaften."""

import itertools

import numpy as np
import pytest

import kn_constants as C
import kn_core as K
import kn_game as G
import kn_evaluation as E
import kn_scenario as S


def game3(a, b, c_, ab, ac, bc, abc):
    c = np.zeros(8)
    c[1], c[2], c[4] = a, b, c_
    c[3], c[5], c[6], c[7] = ab, ac, bc, abc
    return c


def tsp_game(n, layout, seed):
    return G.tsp_values(S.generate(n, layout, seed).dist())[0]


def max_excess(x, c, n):
    return max(sum(x[i] for i in range(n) if (m >> i) & 1) - c[m] for m in range(1, (1 << n) - 1))


def test_symmetric_game_by_hand():
    """Jeder allein 10, jedes Paar 15, alle drei 18: Nukleolus = Shapley = (6,6,6); größter Überschuss bei (6,6,6): Paar 12-15 = -3, einzeln 6-10 = -4 -> eps* = -3."""
    c = game3(10, 10, 10, 15, 15, 15, 18)
    eps, _ = K.least_core(c, 3)
    x, levels = K.nucleolus(c, 3)
    assert eps == pytest.approx(-3.0)
    assert x == pytest.approx([6, 6, 6])
    assert levels[0] == pytest.approx(-3.0)
    assert K.core_nonempty(c, 3)
    assert np.array(K.core_intervals(c, 3)) == pytest.approx(np.array([(3.0, 10.0)] * 3), abs=1e-6)      # x_i <= 10 (allein), x_j + x_k <= 15 -> x_i >= 3


def test_empty_core_by_hand():
    """Jedes Paar 10, alle drei 16, allein 10: Paare zahlen zusammen höchstens 10, also 2(x1+x2+x3) <= 30 < 32 -> leer; eps* = 2/3 (Summe der drei Paar-Bedingungen: 32 <= 30 + 3 eps)."""
    c = game3(10, 10, 10, 10, 10, 10, 16)
    eps, _ = K.least_core(c, 3)
    assert eps == pytest.approx(2 / 3, abs=1e-6)
    assert not K.core_nonempty(c, 3) and K.core_intervals(c, 3) is None
    x, _ = K.nucleolus(c, 3)
    assert x == pytest.approx([16 / 3] * 3, abs=1e-6)


def test_least_core_value_by_hand_for_an_asymmetric_game():
    """c(1)=4, c(2)=6, c(3)=8, c(12)=9, c(13)=10, c(23)=11, c(123)=12 (aus dem Shapley-Test). Alle Pareto-Ränder: die Paar-Bedingungen x1+x2 <= 9, x1+x3 <= 10, x2+x3 <= 11 sind bei
    Summe 12 gleichbedeutend mit x3 >= 3, x2 >= 2, x1 >= 1; dazu x1 <= 4, x2 <= 6, x3 <= 8: Kern = Quader-Schnitt, nicht leer."""
    c = game3(4, 6, 8, 9, 10, 11, 12)
    eps, x = K.least_core(c, 3)
    assert eps <= 0 and K.core_nonempty(c, 3)
    iv = K.core_intervals(c, 3)
    assert np.array(iv) == pytest.approx(np.array([(1.0, 4.0), (2.0, 6.0), (3.0, 8.0)]), abs=1e-6)


def test_nucleolus_by_hand_for_a_game_with_one_dominant_player():
    """Zwei Spieler, c(1)=4, c(2)=6, c(12)=8: Ersparnis 2, Nukleolus teilt sie gleich: (3, 5)."""
    c = np.zeros(4)
    c[1], c[2], c[3] = 4.0, 6.0, 8.0
    x, _ = K.nucleolus(c, 2)
    assert x == pytest.approx([3.0, 5.0])
    assert K.least_core(c, 2)[0] == pytest.approx(-1.0)


def test_least_core_agrees_with_a_grid_search_for_three_players():
    for seed in range(4):
        c = tsp_game(3, "uniform", seed)
        grand = c[7]
        best = np.inf
        for x1 in np.linspace(-20, grand + 20, 241):
            for x2 in np.linspace(-20, grand + 20, 241):
                best = min(best, max_excess(np.array([x1, x2, grand - x1 - x2]), c, 3))
        eps, x = K.least_core(c, 3)
        assert eps <= best + 1e-9                           # LP nie schlechter als das Gitter
        assert eps >= best - 0.6                            # und nicht meilenweit besser (Gitterweite ~0,5 km)
        assert max_excess(x, c, 3) == pytest.approx(eps, abs=1e-7) and x.sum() == pytest.approx(grand)


def test_nucleolus_is_lexicographically_minimal_against_a_random_search():
    rng = np.random.default_rng(5)
    for n, seed in ((4, 1), (5, 2), (6, 3)):
        c = tsp_game(n, "uniform", seed)
        x, _ = K.nucleolus(c, n)
        mine = K.sorted_excess(x, c, n)
        grand = c[(1 << n) - 1]
        for _ in range(4000):
            y = x + rng.normal(0, 3.0, n)
            y += (grand - y.sum()) / n                       # wieder effizient
            other = K.sorted_excess(y, c, n)
            diff = other - mine
            nz = np.flatnonzero(np.abs(diff) > 1e-7)
            assert len(nz) == 0 or diff[nz[0]] > 0           # erste abweichende Stelle ist bei der Zufallsaufteilung größer


def test_nucleolus_agrees_with_a_grid_search_for_three_players():
    for seed in (57, 35, 3):
        c = tsp_game(3, "uniform", seed)
        grand = c[7]
        x, _ = K.nucleolus(c, 3)
        mine = K.sorted_excess(x, c, 3)
        for x1 in np.linspace(0, grand, 121):
            for x2 in np.linspace(0, grand - x1, 61):
                other = K.sorted_excess(np.array([x1, x2, grand - x1 - x2]), c, 3)
                diff = other - mine
                nz = np.flatnonzero(np.abs(diff) > 1e-7)
                assert len(nz) == 0 or diff[nz[0]] > -1e-9


def test_nucleolus_is_efficient_unique_and_in_the_core_whenever_the_core_is_not_empty():
    for n in (3, 4, 5, 6, 7):
        for seed in range(4):
            c = tsp_game(n, "uniform" if seed % 2 == 0 else "clustered", seed)
            x, levels = K.nucleolus(c, n)
            assert x.sum() == pytest.approx(c[(1 << n) - 1], abs=1e-7)
            assert all(levels[i] >= levels[i + 1] - 1e-9 for i in range(len(levels) - 1))          # Niveaus fallen
            if K.core_nonempty(c, n):
                assert G.in_core(x, c, n, tol=1e-6)
                assert max_excess(x, c, n) == pytest.approx(K.least_core(c, n)[0], abs=1e-6)         # erste Stufe = Least-Core-Wert


def test_nucleolus_is_invariant_to_relabeling_of_the_carriers():
    c = tsp_game(5, "uniform", 8)
    x, _ = K.nucleolus(c, 5)
    perm = [3, 0, 4, 1, 2]
    c2 = np.zeros_like(c)
    for m in range(1 << 5):
        m2 = sum(1 << perm[i] for i in range(5) if (m >> i) & 1)
        c2[m2] = c[m]
    x2, _ = K.nucleolus(c2, 5)
    assert x2[perm] == pytest.approx(x, abs=1e-6)


def test_core_intervals_bound_every_core_allocation():
    c = tsp_game(5, "uniform", 4)
    iv = K.core_intervals(c, 5)
    eps, x_lc = K.least_core(c, 5)
    for k in E.METHODS:
        x = E.allocations(c, 5)[0][k]
        if G.in_core(x, c, 5, tol=1e-6):
            assert all(lo - 1e-6 <= x[i] <= hi + 1e-6 for i, (lo, hi) in enumerate(iv))
    assert all(lo <= hi + 1e-9 for lo, hi in iv) and sum(lo for lo, _ in iv) <= c[-1] + 1e-6 <= sum(hi for _, hi in iv) + 2e-6


def test_core_intervals_agree_with_random_core_points():
    c = tsp_game(4, "uniform", 6)
    iv = K.core_intervals(c, 4)
    rng = np.random.default_rng(1)
    grand = c[-1]
    found = 0
    for _ in range(20000):
        x = rng.dirichlet(np.ones(4)) * grand
        if G.in_core(x, c, 4, tol=1e-9):
            found += 1
            assert all(lo - 1e-6 <= x[i] <= hi + 1e-6 for i, (lo, hi) in enumerate(iv))
    assert found > 0


def test_core_polygon_3_has_the_stated_vertices_and_contains_exactly_the_core_points():
    c = tsp_game(3, "uniform", 57)
    poly = E.core_polygon_3(c)
    assert len(poly) == 5
    for v in poly:
        x = np.array([v[0], v[1], c[7] - v[0] - v[1]])
        assert G.in_core(x, c, 3, tol=1e-6)
    rng = np.random.default_rng(3)
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    for _ in range(3000):
        x = rng.dirichlet(np.ones(3)) * c[7]
        inside = G.in_core(x, c, 3, tol=1e-9)
        # Punkt-in-Konvexes-Polygon über Kreuzprodukte
        signs = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            signs.append((b[0] - a[0]) * (x[1] - a[1]) - (b[1] - a[1]) * (x[0] - a[0]))
        in_poly = all(s >= -1e-9 for s in signs) or all(s <= 1e-9 for s in signs)
        assert inside == in_poly


def test_core_polygon_3_is_empty_for_an_empty_core():
    assert E.core_polygon_3(game3(10, 10, 10, 10, 10, 10, 16)) == []


def test_nucleolus_and_shapley_coincide_for_symmetric_games_but_not_in_general():
    c = game3(10, 10, 10, 15, 15, 15, 18)
    assert K.nucleolus(c, 3)[0] == pytest.approx(G.shapley(c, 3))
    c = tsp_game(3, "uniform", 57)
    assert np.abs(K.nucleolus(c, 3)[0] - G.shapley(c, 3)).sum() > 1.0


def test_coalition_matrix_and_excess_by_hand():
    M, masks = K.coalition_matrix(3)
    assert list(masks) == [1, 2, 3, 4, 5, 6] and M[2].tolist() == [1, 1, 0]
    c = game3(4, 6, 8, 9, 10, 11, 12)
    e = K.excess(np.array([2.5, 4.0, 5.5]), c, 3)
    assert e[3] == pytest.approx(6.5 - 9) and e[1] == pytest.approx(2.5 - 4) and e[0] == -np.inf
    assert list(K.sorted_excess(np.array([2.5, 4.0, 5.5]), c, 3)) == sorted((e[1:7]).tolist(), reverse=True)
