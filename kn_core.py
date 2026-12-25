"""Kern, Least-Core und Nukleolus des Kostenspiels der Spediteurs-Kooperation (c(S) = kürzeste Rundtour der Koalition S).

Überschuss einer Koalition S bei der Aufteilung x: e(S, x) = Summe_{i in S} x_i - c(S). Positiv heißt: die Koalition zahlt mehr, als sie allein führe (sie würde sich abspalten).
- Kern: alle Überschüsse <= 0 (und Summe x = c(N)). Kann leer sein (Faigle u. a. 1998: euklidisches Beispiel mit sechs Spielern).
- Least-Core-Wert eps*: kleinstes eps, für das alle Überschüsse <= eps zulässig sind. eps* <= 0 <=> der Kern ist nicht leer (Shoham/Leyton-Brown, Abschnitt 12.2.3).
- Nukleolus (Schmeidler 1969): die Aufteilung, die den größten Überschuss minimiert, dann den zweitgrößten, usw. (lexikografisch). Er ist eindeutig, liegt im Kern, wenn der Kern nicht leer ist,
  und wird hier mit einer Folge linearer Programme berechnet (ohne die Bedingung, dass keiner mehr zahlt als allein: streng genommen der Prenukleolus, bei nicht leerem Kern dasselbe)."""

import numpy as np
from scipy.optimize import linprog

import kn_constants as C


def coalition_matrix(n):
    """(M, masks): Zeile k = Inzidenzvektor der Koalition masks[k]; alle echten, nichtleeren Teilmengen (ohne die große Koalition)."""
    full = 1 << n
    masks = np.arange(1, full - 1)
    M = np.array([[(m >> i) & 1 for i in range(n)] for m in masks], dtype=float)
    return M, masks


def excess(x, c, n):
    """Überschüsse aller nichtleeren Koalitionen (Index = Maske)."""
    full = 1 << n
    sums = np.zeros(full)
    masks = np.arange(full)
    for i in range(n):
        sums += ((masks >> i) & 1) * x[i]
    e = sums - c
    e[0] = -np.inf
    return e


def sorted_excess(x, c, n):
    """Überschüsse der echten Koalitionen, absteigend sortiert (der Vektor, den der Nukleolus lexikografisch minimiert)."""
    e = excess(x, c, n)[1:(1 << n) - 1]
    return np.sort(e)[::-1]


def least_core(c, n):
    """Least-Core-Wert eps* und eine zugehörige Aufteilung: min eps s.t. x(S) - c(S) <= eps für alle echten Koalitionen, Summe x = c(N)."""
    M, masks = coalition_matrix(n)
    A_ub = np.hstack([M, -np.ones((len(M), 1))])
    b_ub = c[masks]
    A_eq = np.append(np.ones(n), 0.0)[None, :]
    res = linprog(np.append(np.zeros(n), 1.0), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[c[(1 << n) - 1]], bounds=[(None, None)] * (n + 1), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.x[-1]), res.x[:n]


def core_nonempty(c, n):
    return least_core(c, n)[0] <= C.TOL


def core_intervals(c, n):
    """Kleinster und größter Anteil jedes Spediteurs im Kern (2n LPs); None, wenn der Kern leer ist."""
    if not core_nonempty(c, n):
        return None
    M, masks = coalition_matrix(n)
    A_eq = np.ones((1, n))
    b_eq = [c[(1 << n) - 1]]
    out = []
    for i in range(n):
        vals = []
        for sign in (1.0, -1.0):
            cost = np.zeros(n)
            cost[i] = sign
            res = linprog(cost, A_ub=M, b_ub=c[masks] + C.TOL, A_eq=A_eq, b_eq=b_eq, bounds=[(None, None)] * n, method="highs")
            vals.append(sign * res.fun)
        out.append((vals[0], vals[1]))
    return out


def nucleolus(c, n):
    """Nukleolus per Folge linearer Programme (Maschler/Peleg/Shapley 1979). Rückgabe: (x, Stufen), Stufen = Liste der Überschuss-Niveaus eps_1 > eps_2 > ... der fixierten Koalitionen."""
    M, masks = coalition_matrix(n)
    rhs = c[masks]
    grand = c[(1 << n) - 1]
    remaining = np.ones(len(masks), dtype=bool)
    fixed_rows, fixed_vals = [], []
    levels = []
    x = None
    for _ in range(len(masks) + 1):
        idx = np.flatnonzero(remaining)
        if len(idx) == 0:
            break
        A_eq = [np.append(np.ones(n), 0.0)]
        b_eq = [grand]
        for row, val in zip(fixed_rows, fixed_vals):
            A_eq.append(np.append(row, 0.0))
            b_eq.append(val)
        A_ub = np.hstack([M[idx], -np.ones((len(idx), 1))])
        res = linprog(np.append(np.zeros(n), 1.0), A_ub=A_ub, b_ub=rhs[idx], A_eq=np.array(A_eq), b_eq=b_eq, bounds=[(None, None)] * (n + 1), method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        eps, x = float(res.x[-1]), res.x[:n]
        slack = M[idx] @ x - rhs[idx]
        candidates = [k for k, s in zip(idx, slack) if s >= eps - C.TOL]
        newly = []
        A_ub_face = M[idx]
        b_ub_face = rhs[idx] + eps + C.TOL
        A_eq_face = np.array([np.ones(n)] + [r for r in fixed_rows]) if fixed_rows else np.ones((1, n))
        b_eq_face = np.array([grand] + list(fixed_vals))
        for k in candidates:
            res_k = linprog(M[k], A_ub=A_ub_face, b_ub=b_ub_face, A_eq=A_eq_face, b_eq=b_eq_face, bounds=[(None, None)] * n, method="highs")
            # Die Fläche ist um TOL aufgeweitet: eine auf ihr feste Koalition kann bis etwa eps - (Zahl der Fesseln) * TOL absinken; ein Vergleich mit genau eps - TOL scheiterte an Rundung
            if res_k.success and M[k] @ res_k.x - rhs[k] >= eps - 10 * C.TOL:
                newly.append(k)
        if not newly:
            newly = candidates[:1]
        for k in newly:
            # Nur linear unabhängige Fesseln kommen in die Gleichungen: abhängige sind schon durch die früheren festgelegt, und redundante Gleichungen ließen HiGHS
            # die Fläche fälschlich als unzulässig melden (dann wurde irgendeine Koalition fixiert und der Nukleolus war falsch)
            if np.linalg.matrix_rank(np.array([np.ones(n)] + fixed_rows + [M[k]]), tol=1e-9) > len(fixed_rows) + 1:
                fixed_rows.append(M[k])
                fixed_vals.append(rhs[k] + eps)
            remaining[k] = False
        levels.append(eps)
        if np.linalg.matrix_rank(np.array([np.ones(n)] + fixed_rows), tol=1e-9) >= n:
            A = np.array([np.ones(n)] + fixed_rows)
            b = np.array([grand] + fixed_vals)
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            break
    return x, levels
