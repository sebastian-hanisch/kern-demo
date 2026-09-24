"""Plotly-Abbildungen der Kern-&-Nukleolus-Demo. Achsen sind gesperrt (fixedrange)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import kn_constants as C
import kn_core as K
import kn_evaluation as E

LINE_COLOR = "#4c78a8"
REF_COLOR = "#7f7f7f"
GOOD = "#54a24b"
BAD = "#e45756"
WARN = "#f58518"
PURPLE = "#b279a2"
METHOD_COLORS = {"nucleolus": PURPLE, "shapley": GOOD, "proportional": LINE_COLOR, "equal": WARN}
METHOD_SYMBOLS = {"nucleolus": "diamond", "shapley": "circle", "proportional": "square", "equal": "triangle-up"}


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_core_intervals(analysis):
    """Für jeden Spediteur der kleinste und größte Anteil, den der Kern zulässt (Balken), und die Aufteilungen als Punkte."""
    n = analysis.n
    names = [f"Spediteur {i + 1}" for i in range(n)]
    fig = go.Figure()
    if analysis.intervals is not None:
        lo = [a for a, _ in analysis.intervals]
        hi = [b for _, b in analysis.intervals]
        fig.add_trace(go.Bar(y=names, x=[h - l for l, h in zip(lo, hi)], base=lo, orientation="h", marker_color="#dbe6f2", name="Spielraum im Kern", hovertemplate="%{base:.1f} bis %{x:.1f} km (Breite)<extra></extra>"))
    for k in E.METHODS:
        fig.add_trace(go.Scatter(y=names, x=analysis.alloc[k], mode="markers", marker=dict(size=11, color=METHOD_COLORS[k], symbol=METHOD_SYMBOLS[k], line=dict(color="white", width=1)),
                                 name=E.METHOD_LABELS[k], hovertemplate="%{x:.1f} km<extra></extra>"))
    fig.update_xaxes(title_text="Kostenanteil (km Tourlänge)")
    fig.update_yaxes(autorange="reversed")
    return _base(fig, 110 + 38 * n).update_layout(margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))


def build_excess(analysis, top=25):
    """Die größten Überschüsse jeder Aufteilung, absteigend sortiert: der Nukleolus drückt zuerst den größten, dann den zweitgrößten usw."""
    fig = go.Figure()
    for k in E.METHODS:
        ex = K.sorted_excess(analysis.alloc[k], analysis.c, analysis.n)[:top]
        fig.add_trace(go.Scatter(x=list(range(1, len(ex) + 1)), y=ex, mode="lines+markers", name=E.METHOD_LABELS[k], line=dict(color=METHOD_COLORS[k], width=2.5 if k == "nucleolus" else 1.8)))
    fig.add_hline(y=0, line=dict(color=REF_COLOR, dash="dot"), annotation_text="Kern: alle Überschüsse ≤ 0", annotation_position="top right")
    fig.update_xaxes(title_text="Koalitionen, nach Überschuss geordnet (größter zuerst)")
    fig.update_yaxes(title_text="Überschuss (km)")
    return _base(fig, 340)


def build_triangle(polygon, points, names):
    """Kern von drei Spediteuren in den Koordinaten (Anteil 1, Anteil 2); der Anteil von Spediteur 3 ist der Rest. `points` = {Verfahren: (x1, x2)}."""
    fig = go.Figure()
    if polygon:
        xs = [p[0] for p in polygon] + [polygon[0][0]]
        ys = [p[1] for p in polygon] + [polygon[0][1]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor="rgba(76,120,168,0.18)", line=dict(color=LINE_COLOR, width=2), name="Kern"))
    for k, (x1, x2) in points.items():
        fig.add_trace(go.Scatter(x=[x1], y=[x2], mode="markers", marker=dict(size=13, color=METHOD_COLORS[k], symbol=METHOD_SYMBOLS[k], line=dict(color="white", width=1)), name=E.METHOD_LABELS[k]))
    fig.update_xaxes(title_text=f"Anteil {names[0]} (km)")
    fig.update_yaxes(title_text=f"Anteil {names[1]} (km)")
    return _base(fig, 420)


def build_core_experiment(res):
    """Links: Anteil der Instanzen, in denen Shapley bzw. Nukleolus im Kern liegen; rechts: mittlerer Abstand Nukleolus - Shapley in Prozent der Gesamtkosten."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Aufteilung im Kern (% der Instanzen)", "Abstand Nukleolus – Shapley (% der Gesamtkosten)"), horizontal_spacing=0.14)
    names = [C.LAYOUT_LABELS[lay] for lay in C.LAYOUTS]
    fig.add_trace(go.Bar(x=names, y=[100 * (1 - res[lay]["shapley_out"]) for lay in C.LAYOUTS], name="Shapley-Wert", marker_color=GOOD,
                         text=[f"{100 * (1 - res[lay]['shapley_out']):.0f}" for lay in C.LAYOUTS], textposition="outside"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=[100 * res[lay]["nuc_in_core"] for lay in C.LAYOUTS], name="Nukleolus", marker_color=PURPLE, text=[f"{100 * res[lay]['nuc_in_core']:.0f}" for lay in C.LAYOUTS], textposition="outside"), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=[100 * res[lay]["l1"] for lay in C.LAYOUTS], name="Abstand", marker_color=REF_COLOR, showlegend=False, text=[f"{100 * res[lay]['l1']:.0f}" for lay in C.LAYOUTS], textposition="outside"), row=1, col=2)
    fig.update_yaxes(range=[0, 118], row=1, col=1)
    fig.update_yaxes(range=[0, 30], row=1, col=2)
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_scaling(rows):
    """Über der Spediteurszahl: Anteil der Instanzen mit Shapley außerhalb des Kerns, Abstand Nukleolus - Shapley und mittlere Breite des Kerns (alles in Prozent)."""
    xs = [r["n"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[100 * r["shapley_out"] for r in rows], mode="lines+markers", name="Shapley außerhalb des Kerns (% der Instanzen)", line=dict(color=BAD, width=2.5)))
    fig.add_trace(go.Scatter(x=xs, y=[100 * r["l1"] for r in rows], mode="lines+markers", name="Abstand Nukleolus – Shapley (% der Gesamtkosten)", line=dict(color=PURPLE, width=2.5)))
    fig.add_trace(go.Scatter(x=xs, y=[100 * r["width"] for r in rows], mode="lines+markers", name="Breite des Kerns je Spediteur (% der Gesamtkosten)", line=dict(color=LINE_COLOR, width=2.5)))
    fig.update_xaxes(title_text="Spediteure", dtick=1)
    fig.update_yaxes(title_text="Prozent")
    return _base(fig, 340).update_layout(legend=dict(orientation="h", y=-0.3))


def build_search(results):
    """Der Least-Core-Wert eps*/c(N) (in Prozent) während der Suche nach einem leeren Kern; ein leerer Kern hätte eps* > 0."""
    fig = go.Figure()
    palette = [LINE_COLOR, GOOD, WARN, BAD, PURPLE]
    for k, res in enumerate(results):
        for r, hist in enumerate(res["histories"]):
            fig.add_trace(go.Scatter(y=[100 * h for h in hist], mode="lines", name=f"{res['n']} Spediteure" if r == 0 else None, showlegend=r == 0, line=dict(color=palette[k % len(palette)], width=1.8)))
    fig.add_hline(y=0, line=dict(color=BAD, dash="dash"), annotation_text="ab hier wäre der Kern leer", annotation_position="top right")
    fig.update_xaxes(title_text="Suchschritte")
    fig.update_yaxes(title_text="Least-Core-Wert ε* (% der Gesamtkosten)", range=[None, 0.5])
    return _base(fig, 340)
