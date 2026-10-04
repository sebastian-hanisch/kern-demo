"""Unabhängiges Orakel für den Nukleolus: das Kohlberg-Kriterium (1971). x ist der (Prä-)Nukleolus genau dann, wenn für jedes alpha die Menge D(alpha) = {S : e(S, x) >= alpha}
ausgeglichen ist (es gibt positive Gewichte w_S mit Summe w_S * 1_S = 1_N). Das ist ein Zertifikat mit eigenem Rechenweg (ein LP je Niveau), unabhängig von der Folge
fixierender LPs in kn_core.nucleolus. Dazu die Stufenzahl nach ihrer Definition: kleinste Zahl absteigender Überschuss-Niveaus, deren Koalitionen den ganzen Raum aufspannen."""

import random

import numpy as np
import pytest

import kn_core as K
import kn_game as G
import kn_scenario as S

linprog = pytest.importorskip("scipy.optimize").linprog


def excesses(x, c, n):
    return {m: sum(x[i] for i in range(n) if (m >> i) & 1) - c[m] for m in range(1, (1 << n) - 1)}


def balanced(coalitions, n):
    k = len(coalitions)
    A = np.zeros((n, k + 1))
    for j, m in enumerate(coalitions):
        A[:, j] = [(m >> i) & 1 for i in range(n)]
    A_ub = np.hstack([-np.eye(k), np.ones((k, 1))])                     # t <= w_j
    cost = np.zeros(k + 1)
    cost[-1] = -1.0                                                     # maximiere t
    res = linprog(cost, A_ub=A_ub, b_ub=np.zeros(k), A_eq=A, b_eq=np.ones(n), bounds=[(0, None)] * k + [(None, 1.0)], method="highs")
    return res.status == 0 and -res.fun > 1e-9


def kohlberg_holds(x, c, n):
    e = excesses(x, c, n)
    levels = []
    for v in sorted(e.values(), reverse=True):
        if not levels or abs(v - levels[-1]) > 1e-6:
            levels.append(v)
    return all(balanced([m for m, v in e.items() if v >= a - 1e-6], n) for a in levels), levels


def stage_count_by_definition(x, c, n):
    e = excesses(x, c, n)
    _, levels = kohlberg_holds(x, c, n)
    for j, a in enumerate(levels, start=1):
        rows = [[1.0] * n] + [[(m >> i) & 1 for i in range(n)] for m, v in e.items() if v >= a - 1e-6]
        if np.linalg.matrix_rank(np.array(rows, dtype=float), tol=1e-8) >= n:
            return j
    return len(levels)


def test_hand_example_with_a_coalition_tight_at_the_first_level_but_not_on_the_whole_face():
    """Drei Spediteure, Seed 1038: {1}, {1,2} und {3} haben im ersten LP denselben Überschuss eps, aber nur {1,2} und {3} sind auf der ganzen optimalen Fläche fest
    (x1 + x2 = c({1,2}) + eps, x3 = c({3}) + eps). Danach sinkt der Überschuss von {1}, bis er den von {2,3} erreicht (die Aufteilung {1} | {2,3} ist ausgeglichen):
    x1 - c({1}) = x2 + x3 - c({2,3}), also x1 = (c(N) - c({2,3}) + c({1})) / 2. Der Nukleolus muss dort liegen, nicht bei e({1}) = eps."""
    c = G.tsp_values(S.generate(3, "uniform", 1038).dist())[0]
    x, levels = K.nucleolus(c, 3)
    eps = levels[0]
    assert kohlberg_holds(x, c, 3)[0]
    assert x[2] == pytest.approx(c[4] + eps, abs=1e-6)
    assert x[0] + x[1] == pytest.approx(c[3] + eps, abs=1e-6)
    assert x[0] == pytest.approx((c[7] - c[6] + c[1]) / 2, abs=1e-6)
    assert x[0] - c[1] < eps - 1.0                                  # e({1}) liegt weit unter dem ersten Niveau


@pytest.mark.parametrize("n, layout, seed", [(8, "uniform", 35), (8, "clustered", 35), (8, "uniform", 12), (4, "uniform", 35), (6, "clustered", 930001)])
def test_nucleolus_of_tsp_games_satisfies_kohlberg_and_the_stage_count_definition(n, layout, seed):
    c = G.tsp_values(S.generate(n, layout, seed).dist())[0]
    x, levels = K.nucleolus(c, n)
    assert abs(x.sum() - c[(1 << n) - 1]) < 1e-6
    assert kohlberg_holds(x, c, n)[0]
    assert len(levels) == stage_count_by_definition(x, c, n)
    assert all(levels[i] > levels[i + 1] + 1e-6 for i in range(len(levels) - 1))


def test_nucleolus_of_random_games_satisfies_kohlberg():
    rng = random.Random(5)
    for t in range(36):
        n = rng.choice([3, 4, 5])
        c = np.zeros(1 << n)
        for m in range(1, 1 << n):
            pc = bin(m).count("1")
            c[m] = (rng.random() * 5 * pc ** 0.8, rng.randint(1, 5) * pc, 10 * pc ** 0.5)[t % 3]
        x, _ = K.nucleolus(c, n)
        assert abs(x.sum() - c[-1]) < 1e-6
        assert kohlberg_holds(x, c, n)[0], (n, t)
