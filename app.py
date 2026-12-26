"""Kern und Nukleolus - wann ist eine Kostenaufteilung stabil, und welche ist die stabilste? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Achtes Stück der Linie "Spieltheorie & Mechanism Design" der "Konzepte"-Reihe (Nachfolger von shapley-demo, kooperativer Ast): Der Kern beschreibt alle stabilen Aufteilungen, der Nukleolus wählt aus ihnen
die eine, die die am schlechtesten gestellte Koalition am besten stellt.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import kn_constants as C
import kn_core as K
import kn_evaluation as E
import kn_game as G
from kn_evaluation import Settings, analyse, core_experiment, core_polygon_3, empty_core_search, scaling_experiment
from kn_presets import PRESET_HELP, PRESETS, apply_preset, bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sync_query_params
from kn_visualization import build_core_experiment, build_core_intervals, build_excess, build_scaling, build_search, build_triangle

st.set_page_config(page_title="Kern und Nukleolus – Sebastian Hanisch", layout="wide")


def de(x, digits=1):
    """Deutsche Zahlenschreibweise: Punkt als Tausendertrenner, Komma als Dezimalzeichen."""
    return f"{x:,.{digits}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def pct(x, digits=0):
    return f"{de(100 * x, digits)} %"


def names_of(mask, n):
    members = G.coalition_members(mask, n)
    return "Spediteure " + ", ".join(str(i + 1) for i in members) if len(members) > 1 else f"Spediteur {members[0] + 1}"


@st.cache_data(show_spinner=False)
def _core(n, seeds):
    return core_experiment(n=n, seeds=seeds)


@st.cache_data(show_spinner=False)
def _scaling(ns, seeds):
    return scaling_experiment(ns=ns, seeds=seeds)


@st.cache_data(show_spinner=False)
def _search(ns, restarts, steps, seed):
    return [empty_core_search(n, restarts, steps, seed) for n in ns]


st.title("🧮 Kern und Nukleolus – wann ist eine Kostenaufteilung stabil, und welche ist die stabilste?")
st.markdown(
    """
Der Shapley-Wert der Vorgänger-Demo ist fair im Sinne seiner Axiome - aber er kann eine Gruppe von Spediteuren benachteiligen, die allein günstiger führe. Der **Kern** sammelt alle Aufteilungen, bei denen das nie passiert:
keine Gruppe zahlt mehr, als sie allein bräuchte. Er kann groß, klein - oder leer sein. Der **Nukleolus** (Schmeidler 1969) wählt aus dem Kern die eine Aufteilung, bei der die am schlechtesten gestellte Gruppe
so gut wie möglich gestellt ist, danach die zweitschlechteste, und so weiter. Die Demo berechnet beides exakt (lineare Programme über alle $2^n - 1$ Koalitionen) für die Spediteurs-Kooperation, fragt, ob der
Kern leer sein kann, und vergleicht den Nukleolus mit dem Shapley-Wert.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kosten-der-sammeltour-teilen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Mehrere Spediteure beliefern je einen Kunden ab demselben Depot. Fahren sie **gemeinsam eine Tour**, müssen sie deren Kosten aufteilen. Eine Aufteilung ist **stabil**, wenn keine Gruppe zusammen mehr zahlt, als ihre eigene Tour kosten würde. Alle stabilen Aufteilungen zusammen heißen **Kern**. Er kann leer sein.

Der **Nukleolus** wählt eine Aufteilung aus: die, bei der die Gruppe mit dem kleinsten Spielraum so viel Spielraum wie möglich hat. Die Demo berechnet ihn, vergleicht ihn mit dem Shapley-Wert und zwei einfachen Regeln. Die Aussagen gelten für das Modell der Demo, nicht für echte Spediteure.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/kosten-der-sammeltour-teilen-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.caption(
    "Achtes Stück der Linie \"Spieltheorie & Mechanism Design\" der \"Konzepte\"-Reihe, Nachfolger von **shapley-demo** (dasselbe Vehikel: Spediteure teilen die Tour). Die Kosten einer Koalition sind die "
    "Länge ihrer kürzesten Rundtour; wer wie viel zahlt, ist die Frage."
)

with st.expander("So funktionieren Kern und Nukleolus", expanded=True):
    st.markdown(
        """
1. **Überschuss.** Bei einer Aufteilung *x* ist der Überschuss einer Koalition *S* der Betrag, den sie zusammen zahlt, minus die Kosten *c(S)*, die sie allein hätte. Positiv heißt: die Koalition zahlt mehr als allein
   und würde sich abspalten.
2. **Kern.** Alle Aufteilungen mit Überschuss $\\le 0$ für jede Koalition (und Summe = Gesamtkosten). Ob er leer ist, entscheidet ein lineares Programm: der **Least-Core-Wert** $\\varepsilon^*$ ist der kleinste größte
   Überschuss, den irgendeine Aufteilung erreichen kann. $\\varepsilon^* \\le 0$ heißt: der Kern ist nicht leer (Bondareva-Shapley: der Kern ist genau dann nicht leer, wenn das Spiel "balanciert" ist).
3. **Nukleolus.** Erst wird der größte Überschuss so klein wie möglich gemacht; alle Koalitionen, die dabei immer genau diesen Überschuss haben, werden festgehalten; mit dem Rest wiederholt sich das für den
   nächstgrößten Überschuss. Eine Folge linearer Programme (Maschler/Peleg/Shapley 1979, zitiert nach Benedek u. a. 2020), bis die Aufteilung eindeutig ist. Der Nukleolus ist immer eindeutig und liegt im Kern, sobald der Kern nicht leer ist.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
preset_names = list(PRESETS.keys())
for row in (preset_names[:3], preset_names[3:]):
    cols = st.columns(len(row))
    for col, name in zip(cols, row):
        with col:
            st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=PRESET_HELP[name], key=f"preset_{name}")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    n_carriers = st.slider("Spediteure", *bounds("n_slider"), key="n_slider", step=C.N_STEP, help="Anzahl der Spediteure mit je einem Stopp. Die Rechnung wächst mit 2^n Koalitionen; auch bei 10 Spediteuren (dem Maximum) dauert die Analyse einschließlich Nukleolus meist unter einer Sekunde, in ungünstigen Fällen einige Sekunden (je nach Rechner).")
    layout = st.selectbox("Lage der Stopps", C.LAYOUTS, key="layout_select", format_func=lambda k: C.LAYOUT_LABELS[k], help="Gleichmäßig im Gebiet verteilt oder um zwei Ballungszentren gruppiert.")
    seed = st.number_input("Zufalls-Seed des Vehikels", *bounds("seed_input"), key="seed_input", step=1, help="Legt die Lage der Stopps fest.")
    st.button("🎲 Neues Vehikel generieren", width="stretch", on_click=randomize_seed)

sync_query_params({"n_slider": int(n_carriers), "layout_select": layout, "seed_input": int(seed)})

settings = Settings(int(n_carriers), layout, int(seed))
with st.spinner("Löse die linearen Programme..."):
    a = analyse(settings)
n = a.n
nuc, phi = a.alloc["nucleolus"], a.alloc["shapley"]

# --- Der Kern ---------------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Der Kern")
m1, m2, m3 = st.columns(3)
m1.metric("Gemeinsame Tour", f"{de(a.grand)} km", help=f"Kürzeste Rundtour durch alle {n} Stopps (Held-Karp, exakt). Alle allein: {de(a.alone.sum())} km.")
m2.metric("Least-Core-Wert ε*", f"{de(a.eps, 2)} km", delta=f"{pct(a.eps / a.grand, 1)} der Gesamtkosten", delta_color="off",
          help="Der kleinste größte Überschuss, den irgendeine Aufteilung erreichen kann. Negativ: alle Koalitionen können mit Luft zufriedengestellt werden.")
m3.metric("Kern", "nicht leer" if a.core_nonempty else "leer", help="Nicht leer, wenn ε* ≤ 0.")
if a.core_nonempty:
    st.plotly_chart(build_core_intervals(a), width="stretch", key="intervals_chart")
    widths = [(hi - lo) / a.grand for lo, hi in a.intervals]
    st.caption(f"Hellblau: der Spielraum, den der Kern jedem Spediteur lässt (kleinster bis größter Anteil in einer stabilen Aufteilung); im Mittel {pct(float(np.mean(widths)))} der Gesamtkosten breit. "
               "Die Punkte zeigen, wo die vier Aufteilungsverfahren liegen: liegt ein Punkt außerhalb des blauen Balkens, verletzt das Verfahren eine Stabilitätsbedingung. "
               "(Die gleiche Ersparnis kann sogar negative Anteile ergeben: wer allein wenig kostet, zahlt dann weniger als nichts.)")
    st.success(f"✅ Der Kern ist nicht leer: jede Koalition kann mit mindestens {de(-a.eps, 2)} km ({pct(-a.eps / a.grand, 1)} der Gesamtkosten) Luft zufriedengestellt werden.")
else:
    st.warning(f"⚠️ Der Kern ist leer: keine Aufteilung stellt alle Koalitionen zufrieden, der kleinste erreichbare größte Überschuss beträgt {de(a.eps, 2)} km. Der Nukleolus wählt dann die Aufteilung, die den "
               "größten Überschuss am kleinsten hält (Least Core).")

st.markdown("---")

# --- Nukleolus gegen Shapley -------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Nukleolus gegen Shapley-Wert")
st.dataframe(
    {"Spediteur": [f"Spediteur {i + 1}" for i in range(n)], "Alleinfahrt (km)": [de(x) for x in a.alone], "Nukleolus (km)": [de(x) for x in nuc], "Shapley-Wert (km)": [de(x) for x in phi],
     "Nukleolus − Shapley (km)": [de(x, 1) for x in nuc - phi], "Proportional (km)": [de(x) for x in a.alloc["proportional"]], "Gleiche Ersparnis (km)": [de(x) for x in a.alloc["equal"]]},
    hide_index=True,
)
dist_rel = float(np.abs(nuc - phi).sum() / a.grand)
st.caption(f"Die vier Aufteilungen (Nukleolus, Shapley, proportional, gleiche Ersparnis) summieren sich je zu {de(a.grand)} km. Der Nukleolus weicht vom Shapley-Wert um {pct(dist_rel, 1)} der Gesamtkosten ab (Summe der Beträge der Differenzen). "
           f"Seine Berechnung durchlief {len(a.levels)} Stufen (Überschuss-Niveaus); jede Stufe löst ein lineares Programm für das Niveau und je eines pro Kandidaten-Koalition.")
rows_stab = []
for k in E.METHODS:
    ex, mask, ok = a.stability[k]
    rows_stab.append({"Verfahren": E.METHOD_LABELS[k], "Im Kern": "ja" if ok else "nein", "Größter Überschuss (km)": de(ex, 2), "Betroffene Koalition": names_of(mask, n)})
st.dataframe(rows_stab, hide_index=True)
ex_s, mask_s, ok_s = a.stability["shapley"]
if a.stability["nucleolus"][2] and not ok_s:
    st.warning(f"⚠️ Hier verletzt der Shapley-Wert die Stabilität: {names_of(mask_s, n)} zahlen zusammen {de(ex_s, 2)} km mehr, als sie allein führen. Der Nukleolus liegt im Kern und vermeidet das.")
elif a.stability["nucleolus"][2]:
    st.info("Hier liegen sowohl der Nukleolus als auch der Shapley-Wert im Kern - sie wählen nur verschiedene stabile Aufteilungen.")
st.plotly_chart(build_excess(a), width="stretch", key="excess_chart")
st.caption("Die größten Überschüsse jeder Aufteilung, absteigend geordnet. Der Nukleolus minimiert diesen Vektor lexikografisch: seine Kurve liegt am linken Rand am tiefsten. "
           "Im Kern liegt die Kurve überall auf oder unter der Null-Linie.")

st.markdown("---")

# --- Kern in der Ebene ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Der Kern von drei Spediteuren in der Ebene")
st.caption("Für drei Spediteure lässt sich der Kern zeichnen: Die Aufteilungen mit Summe = Gesamtkosten bilden eine Ebene, die Stabilitätsbedingungen schneiden ein Vieleck heraus. Wählen Sie drei Spediteure; "
           "es wird das Teilspiel mit nur diesen dreien betrachtet (mit ihren Koalitionswerten allein).")
if "tri_pick" not in st.session_state:
    st.session_state["tri_pick"] = [1, 2, 3]
st.session_state["tri_pick"] = [p for p in st.session_state["tri_pick"] if p <= n]
pick = st.multiselect("Spediteure", list(range(1, n + 1)), max_selections=3, format_func=lambda i: f"Spediteur {i}", key="tri_pick")
if len(pick) != 3:
    st.info("Bitte genau drei Spediteure wählen.")
else:
    ids = [p - 1 for p in pick]
    sub_c = np.zeros(8)
    for m_local in range(1, 8):
        sub_c[m_local] = a.c[sum(1 << ids[j] for j in range(3) if (m_local >> j) & 1)]
    poly = core_polygon_3(sub_c)
    x_nuc, _ = K.nucleolus(sub_c, 3)
    pts = {"nucleolus": tuple(x_nuc[:2]), "shapley": tuple(G.shapley(sub_c, 3)[:2]), "proportional": tuple(G.proportional(sub_c, 3)[:2]), "equal": tuple(G.equal_savings(sub_c, 3)[:2])}
    st.plotly_chart(build_triangle(poly, pts, [f"Spediteur {i}" for i in pick]), width="stretch", key="triangle_chart")
    sub_eps, _ = K.least_core(sub_c, 3)
    if poly:
        shape = {1: "ein Punkt", 2: "eine Strecke"}.get(len(poly), f"ein {len(poly)}-Eck")
        st.caption(f"Der Kern ist {shape} (Anteil von Spediteur {pick[2]} = Gesamtkosten der drei {de(sub_c[7])} km minus die beiden gezeigten Anteile). Least-Core-Wert des Teilspiels: {de(sub_eps, 2)} km. "
                   f"Nukleolus: {' / '.join(de(x) for x in x_nuc)} km, Shapley-Wert: {' / '.join(de(x) for x in G.shapley(sub_c, 3))} km.")
        if float(np.abs(x_nuc - G.shapley(sub_c, 3)).sum()) < 0.01 * sub_c[7]:
            st.caption("Bei dieser Auswahl fallen Nukleolus und Shapley-Wert (fast) zusammen - andere Auswahlen oder das Preset \"Drei Spediteure (Kern-Dreieck)\" zeigen Fälle, in denen sie auseinanderliegen.")
    else:
        st.warning("Der Kern dieses Teilspiels ist leer.")

st.markdown("---")

# --- Experiment 1: Kern über Instanzen -----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Ist der Kern immer nicht leer - und liegt der Nukleolus darin?")
st.caption(f"{C.CORE_N} Spediteure, {len(C.CORE_SEEDS)} feste Instanzen je Lage der Stopps; Least Core, Kern-Spielraum und Nukleolus (je etwa eine Sekunde).")
if st.button("Kern messen (dauert etwa 20 Sekunden)", key="core_start"):
    st.session_state["core_on"] = True
if st.session_state.get("core_on"):
    with st.spinner("Löse 80 Kern-Probleme..."):
        res_c = _core(C.CORE_N, C.CORE_SEEDS)
    st.plotly_chart(build_core_experiment(res_c), width="stretch", key="core_chart")
    u, c = res_c["uniform"], res_c["clustered"]
    st.warning(
        f"**Befund:** Der Kern ist in {'allen' if u['nonempty'] == c['nonempty'] == 1 else pct((u['nonempty'] + c['nonempty']) / 2) + ' der'} {u['n_inst'] + c['n_inst']} Instanzen nicht leer (größter Least-Core-Wert {pct(max(u['eps_rel_max'], c['eps_rel_max']), 1)} der Gesamtkosten); im Mittel bleibt "
        f"{pct(-u['eps_rel'], 1)} (gleichmäßig) bzw. {pct(-c['eps_rel'], 1)} (Ballung) Luft. Der Nukleolus liegt in {pct(u['nuc_in_core'])} bzw. {pct(c['nuc_in_core'])} der Fälle im Kern, der Shapley-Wert in {pct(1 - u['shapley_out'])} bzw. "
        f"{pct(1 - c['shapley_out'])}. Die beiden unterscheiden sich im Mittel um {pct(u['l1'], 0)} bzw. {pct(c['l1'], 0)} der Gesamtkosten. Bei {C.CORE_N} Spediteuren hat der Unterschied System: der Nukleolus belastet Spediteure mit hohen "
        f"Alleinkosten weniger und Spediteure mit niedrigen mehr als der Shapley-Wert (mittlere Korrelation zwischen Alleinkosten und Nukleolus − Shapley: {de(u['corr'], 2)} bzw. {de(c['corr'], 2)}). Der Kern ist breit: im Mittel "
        f"{pct(u['width'])} bzw. {pct(c['width'])} der Gesamtkosten je Spediteur."
    )

st.markdown("---")

# --- Experiment 2: Skalierung -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was ändert sich mit mehr Spediteuren?")
st.caption(f"{len(C.SCALING_SEEDS)} feste Instanzen je Spediteurszahl von {C.SCALING_NS[0]} bis {C.SCALING_NS[-1]}, gleichmäßig verteilte Stopps.")
if st.button("Skalierung messen (dauert etwa 15 Sekunden)", key="scaling_start"):
    st.session_state["scaling_on"] = True
if st.session_state.get("scaling_on"):
    with st.spinner("Rechne..."):
        rows_s = _scaling(C.SCALING_NS, C.SCALING_SEEDS)
    st.plotly_chart(build_scaling(rows_s), width="stretch", key="scaling_chart")
    lo, hi = rows_s[0], rows_s[-1]
    st.warning(
        f"**Befund:** Von {lo['n']} auf {hi['n']} Spediteure steigt der Anteil der Instanzen, in denen der Shapley-Wert außerhalb des Kerns liegt, von {pct(lo['shapley_out'])} auf {pct(hi['shapley_out'])} (bei nur {len(C.SCALING_SEEDS)} Instanzen je Zahl eine grobe Schätzung), und der Abstand "
        f"zwischen Nukleolus und Shapley-Wert von {pct(lo['l1'], 1)} auf {pct(hi['l1'], 1)} der Gesamtkosten. {"Der Kern bleibt in allen Instanzen nicht leer" if all(r["nonempty"] == 1 for r in rows_s) else "Der Kern ist nicht immer nicht leer"}; seine Breite je Spediteur sinkt von {pct(lo['width'])} auf "
        f"{pct(hi['width'])}, und der Nukleolus braucht mehr Stufen (im Mittel {de(hi['stages'], 1)} statt {de(lo['stages'], 1)})."
    )

st.markdown("---")

# --- Experiment 3: Suche nach einem leeren Kern ---------------------------------------------------------------------------------------------------------

st.subheader("🔬 Kann der Kern leer sein? Eine gezielte Suche")
st.caption("Der Kern eines Traveling-Salesman-Spiels kann leer sein: Faigle u. a. (1998) geben dafür ein euklidisches Beispiel mit sechs Spielern an; mit bis zu fünf Spielern ist er nach Kuipers (zitiert nach Faigle u. a.) "
           "nie leer. Hier: Hill Climbing über die Stopp-Koordinaten (Depot fest in der Mitte) mit dem Ziel, den Least-Core-Wert "
           f"möglichst weit über 0 zu treiben; {C.SEARCH_RESTARTS} Neustarts à {C.SEARCH_STEPS} Schritte für {' und '.join(str(x) for x in C.SEARCH_NS)} Spediteure.")
if st.button("Nach leerem Kern suchen (dauert etwa 10 Sekunden)", key="search_start"):
    st.session_state["search_on"] = True
if st.session_state.get("search_on"):
    with st.spinner("Suche..."):
        res_se = _search(C.SEARCH_NS, C.SEARCH_RESTARTS, C.SEARCH_STEPS, C.SEARCH_SEED)
    st.plotly_chart(build_search(res_se), width="stretch", key="search_chart")
    best = max(r["best"] for r in res_se)
    start = float(np.mean([h[0] for r in res_se for h in r["histories"]]))
    if best > C.TOL:
        st.error(f"**Befund:** Die Suche hat einen Least-Core-Wert von {de(100 * best, 3)} % der Gesamtkosten erreicht - über 0: ein leerer Kern.")
    else:
        st.warning(
            f"**Befund:** Die Suche hebt den Least-Core-Wert von im Mittel {de(100 * start, 1)} % der Gesamtkosten (Zufallsstart) auf höchstens {de(100 * best, 3)} % - "
            "aber nie über 0: ein leerer Kern wurde nicht gefunden. Bei 5 Spediteuren kann es keinen geben (Kuipers nach Faigle u. a.), bei 6 gibt es Anordnungen mit leerem Kern, die die Suche hier nicht trifft. "
            "Ein Lauf ohne Treffer ist also kein Beweis, dass der Kern nie leer ist."
        )

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Stabil heißt: keine Gruppe würde sich abspalten** | Das ist eine Bedingung an alle $2^n - 1$ Koalitionen; bei 30 Spediteuren gibt es über eine Milliarde davon, und jeder Koalitionswert ist ein Tourenproblem. | Stichprobe/Approximation ([shapley-demo](https://sebastianhanisch-shapley-demo.streamlit.app/)) |
| **Der Nukleolus ist die beste Aufteilung** | Er stellt die schlechtestgestellte Koalition am besten - das ist eine Fairness-Idee unter vielen und weicht deutlich vom Shapley-Wert ab (Experiment oben). Welche gilt, ist eine Wertfrage. | - |
| **Alle melden ihre Kosten ehrlich** | Die Koalitionswerte kennt in der Praxis niemand vollständig; wer sie meldet, kann sie verzerren. | Kostenteilung mit Anreizen (Moulin-Shenker, nächstes Stück) |
| **Zufällige Lagen der Stopps** | In den zufälligen Instanzen und in der Suche oben trat kein leerer Kern auf. Gezielt gesetzt gibt es ihn im selben Modell: sechs Stopps (drei 40 km, drei 10 km vom Depot, je im Dreieck, nach Faigle u. a.) haben ε* = +0,8 km. | Least Core (kleinster größter Überschuss) |
| **Die Kooperation ist einmalig und vertraglich fest** | Über Zeit ändern sich Aufträge und damit die Koalitionswerte; jede Aufteilung müsste neu gerechnet werden. | - |
"""
)
st.caption(
    "Verwandt: [shapley-demo](https://sebastianhanisch-shapley-demo.streamlit.app/) (Vorgänger: der Shapley-Wert), [maut-demo](https://sebastianhanisch-maut-demo.streamlit.app/) "
    "(Preise, die Externalitäten einpreisen - der Zwilling der Kostenteilung)."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kosten-der-sammeltour-teilen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Spediteure mit je einem Kunden und die Kosten $c(S)$ der kürzesten gemeinsamen Rundtour jeder Gruppe $S$. Gesucht ist eine Aufteilung der Gesamtkosten $c(N)$, bei der die Gruppen mit dem kleinsten Spielraum möglichst viel davon haben.

| Symbol | Bedeutung |
|---|---|
| $N$, $n$ | Menge bzw. Zahl der Spediteure |
| $S$ | eine Gruppe (Koalition) von Spediteuren |
| $c(S)$ | Länge der kürzesten Rundtour ab Depot durch alle Stopps der Gruppe $S$ |
| $x_i$ | Anteil von Spediteur $i$ an den Gesamtkosten |
| $e(S, x)$ | Überschuss: was $S$ bei $x$ zahlt, minus $c(S)$; positiv heißt, die Gruppe zahlt mehr als allein |
| $\varepsilon^*$ | Least-Core-Wert: der kleinste größte Überschuss, den eine Aufteilung erreichen kann |
| $\theta(x)$ | alle Überschüsse, absteigend geordnet |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/kosten-der-sammeltour-teilen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Kostenspiel.** Spediteure $N = \{1,\dots,n\}$, Koalitionswert $c(S)$ = Länge der kürzesten Rundtour ab Depot durch alle Stopps in $S$. Überschuss der Koalition $S$ bei der Aufteilung $x$:
$e(S, x) = \sum_{i \in S} x_i - c(S)$.

**Kern.** $\{x : \sum_{i \in N} x_i = c(N),\ e(S, x) \le 0\ \forall S \subsetneq N, S \ne \emptyset\}$.

**Least-Core-Wert.** $\varepsilon^* = \min \{\varepsilon : \sum_i x_i = c(N),\ e(S, x) \le \varepsilon\ \forall S \subsetneq N, S \ne \emptyset\}$ - ein lineares Programm mit $n + 1$ Variablen und $2^n - 2$ Ungleichungen. Der Kern ist genau dann nicht leer,
wenn $\varepsilon^* \le 0$.

**Nukleolus** (Schmeidler 1969). Ordne die Überschüsse $\theta(x) = (e(S_1, x) \ge e(S_2, x) \ge \dots)$; der Nukleolus ist die Aufteilung, die $\theta(x)$ lexikografisch minimiert. Die Demo rechnet ohne die
Bedingung, dass keiner mehr zahlt als allein (streng genommen der Prenukleolus); ist der Kern nicht leer, fallen beide zusammen. Berechnung als Folge linearer Programme: Stufe $k$ löst $\min \varepsilon$ unter $e(S, x) \le \varepsilon$ für die noch freien Koalitionen und $e(S, x) = \varepsilon_j$ für die bereits fixierten. Koalitionen, deren Überschuss auf der
gesamten Lösungsmenge gleich $\varepsilon_k$ ist, werden fixiert (dafür ein LP je Kandidat: ist ihr Überschuss auf der Lösungsmenge nach unten beschränkt durch $\varepsilon_k$?). Wenn die fixierten Gleichungen den Rang $n$ haben,
ist der Nukleolus eindeutig bestimmt.

**Kern von drei Spediteuren.** In den Koordinaten $(x_1, x_2)$ mit $x_3 = c(N) - x_1 - x_2$ ist jede Koalitionsbedingung eine Halbebene; die Ecken sind die zulässigen Schnittpunkte je zweier Randgeraden.

Implementiert in `kn_core.py` (Least Core, Kern-Spielraum, Nukleolus), `kn_game.py` (Held-Karp, Shapley, Vergleichs-Aufteilungen), `kn_evaluation.py` (Analyse, Experimente).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html)."
)
