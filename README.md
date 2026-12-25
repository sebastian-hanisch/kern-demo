# 🧮 Kern und Nukleolus – wann ist eine Kostenaufteilung stabil, und welche ist die stabilste?

**[→ Demo live ausprobieren](https://sebastianhanisch-kern-demo.streamlit.app/)**

Achtes Stück der **Spieltheorie-&-Mechanism-Design-Linie** der "Konzepte"-Reihe im Portfolio von
[Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning, und Nachfolger von [shapley-demo](https://sebastianhanisch-shapley-demo.streamlit.app/) im
zweiten Ast (kooperative Spieltheorie). Dort zeigte sich: der Shapley-Wert kann eine Gruppe von Spediteuren benachteiligen, die allein günstiger führe. Hier wird gefragt, ob es dann
überhaupt eine Aufteilung ohne diesen Makel gibt – und welche man wählt.

## Warum dieses Problem

Spediteure teilen die Tour eines gemeinsamen Depots. Der **Kern** ist die Menge aller Aufteilungen, bei denen **keine Gruppe** mehr zahlt, als sie allein bräuchte. Er kann groß, klein oder leer sein.
Der **Nukleolus** (Schmeidler 1969) wählt aus ihm die Aufteilung, die die am schlechtesten gestellte Gruppe so gut wie möglich stellt, danach die zweitschlechteste, und so weiter. Die Demo berechnet
beides exakt, prüft, wie groß der Kern in dieser Vehikelfamilie ist, sucht gezielt nach einem leeren Kern und vergleicht den Nukleolus mit dem Shapley-Wert.

## Modell

**Vehikel B "Spediteurs-Kooperation"** (`kn_scenario.py`, wie in shapley-demo): $n$ Spediteure mit je einem Kunden-Stopp in einem 100 × 100 km großen Gebiet (gleichmäßig verteilt oder um zwei
Ballungszentren), gemeinsames Depot in der Mitte, euklidische Entfernungen, keine Kapazitäten. **Kostenspiel** (`kn_game.py`): $c(S)$ = Länge der kürzesten Rundtour der Koalition $S$ (Held-Karp).

**Überschuss** einer Koalition $S$ bei der Aufteilung $x$: $e(S,x) = \sum_{i \in S} x_i - c(S)$. **Kern:** $\{x : \sum_i x_i = c(N),\ e(S,x) \le 0\ \forall S\}$. **Least-Core-Wert**
$\varepsilon^* = \min\{\varepsilon : e(S,x) \le \varepsilon\ \forall S \subsetneq N, S \ne \emptyset,\ \sum_i x_i = c(N)\}$ (ein lineares Programm); der Kern ist genau dann nicht leer, wenn $\varepsilon^* \le 0$.
**Nukleolus:** die Aufteilung, die den nach Größe geordneten Vektor der Überschüsse lexikografisch minimiert; berechnet mit einer Folge linearer Programme (`kn_core.py`). Gerechnet wird ohne die Bedingung, dass keiner mehr zahlt als allein
(streng genommen der Prenukleolus); ist der Kern nicht leer, fallen beide zusammen.
Vergleichs-Aufteilungen: Shapley-Wert, proportional zu den Alleinkosten, gleiche Ersparnis für alle.

## Methodik

- Alles ist exakt gelöst (scipy/HiGHS), nichts geschätzt. **Least Core** gegen eine Gittersuche über alle Aufteilungen dreier Spediteure, **Nukleolus** gegen eine Gittersuche (lexikografischer Vergleich der
  sortierten Überschüsse) und gegen 4 000 zufällige Aufteilungen je Instanz bei 4 bis 6 Spediteuren, außerdem per **Kohlberg-Kriterium** als unabhängiges Zertifikat (für jedes Überschuss-Niveau muss die Menge der Koalitionen mit mindestens diesem Überschuss ausgeglichen sein, je ein LP; `tests/test_oracle_nucleolus.py`); **Kern-Spielraum** je Spediteur (2n LPs) gegen Zufallspunkte im Kern; **Kern-Vieleck** für drei
  Spediteure gegen die Definition (Ecken im Kern, Zufallspunkte innen/außen).
- **Handrechnungen:** symmetrisches Drei-Spieler-Spiel (allein 10, Paare 15, alle 18: $\varepsilon^* = -3$, Nukleolus = Shapley = 6/6/6, Kern-Spielraum 3 bis 10 je Spieler), Spiel mit **leerem Kern**
  (Paare 10, alle 18 → $\varepsilon^* = 2/3$), asymmetrisches Spiel (Kern-Spielraum 1–4 / 2–6 / 3–8), Zwei-Spieler-Spiel (3 / 5).
- **Struktureigenschaften** getestet: Nukleolus effizient, Niveaus fallen, im Kern, sobald der Kern nicht leer ist, erste Stufe = Least-Core-Wert, unabhängig von der Nummerierung der Spediteure.
- **Suche nach einem leeren Kern:** Hill Climbing über die Stopp-Koordinaten mit dem Ziel, $\varepsilon^*/c(N)$ über 0 zu treiben (feste Seeds, 3 Neustarts à 250 Schritte, 5 und 6 Spediteure).
- **Literatur.** Gelesen: Shoham/Leyton-Brown, *Multiagent Systems* (2009), Abschnitt 12.2 (Kern, Least Core, Nukleolus, Satz von Bondareva-Shapley: Kern nicht leer genau dann, wenn das Spiel balanciert ist); Benedek/Fliege/Nguyen,
  "Finding and verifying the nucleolus of cooperative games", *Mathematical Programming* (2020; Nukleolus, Prenukleolus, Kohlberg-Kriterium, Folgen linearer Programme); Faigle/Fekete/Hochstättler/Kern, "On approximately fair cost
  allocation in Euclidean TSP games", *OR Spektrum* 20 (1998; leerer Kern). Nicht selbst gelesen, nach diesen Arbeiten zitiert: Schmeidler 1969, Kohlberg 1971, Maschler/Peleg/Shapley 1979, Potters/Curiel/Tijs 1992 (Einführung
  des Traveling-Salesman-Spiels), Tamir 1989, Kuipers 1991.

## Befunde (gemessen, keine Behauptungen)

| Frage | Befund | Test |
|---|---|---|
| Wie groß ist der Kern im Standardfall? | 8 Spediteure, Seed 35: gemeinsam 328,7 km, alle allein 797,9 km. $\varepsilon^* = -15{,}45$ km (4,7 % der Gesamtkosten): jede Koalition kann mit mindestens so viel Luft zufriedengestellt werden. Die Berechnung des Nukleolus durchläuft 22 Stufen (Überschuss-Niveaus; je Stufe ein LP für das Niveau und Prüf-LPs je Kandidaten-Koalition). | `test_preset_standard` |
| Ist der Kern in dieser Vehikelfamilie leer? | In keiner von 80 Instanzen (je 40, 8 Spediteure, gleichmäßig/Ballung). Größter Least-Core-Wert: −0,4 % bzw. −0,3 % der Gesamtkosten; im Mittel −3,4 % bzw. −5,2 %. Der Kern ist breit: im Mittel 23 % bzw. 38 % der Gesamtkosten je Spediteur. | `test_core_is_never_empty_and_nucleolus_always_in_it`, `test_core_slack_and_width`, `test_readme_core_stages_and_shapley_excess` |
| Findet eine gezielte Suche einen leeren Kern? | Nein. Hill Climbing hebt den Least-Core-Wert von im Mittel −4,2 % (Zufallsstart) auf −0,035 % (5 Spediteure) bzw. −0,056 % (6) der Gesamtkosten – nah an 0, aber nie darüber. Das ist **kein Beweis**: mit 5 Spediteuren kann es keinen leeren Kern geben (Kuipers, zitiert nach Faigle u. a.), mit 6 gibt es Anordnungen mit leerem Kern, die die Suche nicht trifft. | `test_empty_core_search_does_not_find_an_empty_core_but_approaches_zero`, `test_readme_search_numbers` |
| Gibt es im Modell der Demo überhaupt einen leeren Kern? | Ja, bei von Hand gesetzten Stopps: sechs Spediteure, drei 40 km und drei 10 km vom Depot, jeweils im gleichseitigen Dreieck (Beispiel 2.1 bei Faigle u. a.): gemeinsam 225,1 km, $\varepsilon^* = +0{,}8$ km, der Kern ist leer. | `test_hand_placed_six_stops_have_an_empty_core` |
| Liegt der Nukleolus im Kern? | Ja, in allen 80 Instanzen (Kern nicht leer ⇒ der Nukleolus liegt darin; hier gemessen, nicht nur zitiert). | `test_core_is_never_empty_and_nucleolus_always_in_it` |
| Ist der Shapley-Wert im Kern? | Meist: bei 8 Spediteuren in 85 % (gleichmäßig) bzw. 100 % (Ballung) der Instanzen (40 je Lage). Wo nicht, ist die Überschreitung klein. Beispiel: Seed 12 – die Spediteure 1 bis 7 zahlen zusammen 2,95 km mehr, als sie allein führen, der Kern ist trotzdem nicht leer (Luft 4,66 km), der Nukleolus liegt in ihm (gemeinsam 310,4 km). | `test_shapley_outside_the_core_is_rare_and_layout_dependent`, `test_preset_shapley_not_in_core` |
| Wie weit liegen Nukleolus und Shapley-Wert auseinander? | Bei 8 Spediteuren im Mittel 11 % (gleichmäßig) bzw. 15 % (Ballung) der Gesamtkosten (Summe der Beträge der Differenzen). Bei 8 Spediteuren systematisch: die Korrelation zwischen Alleinkosten und (Nukleolus − Shapley) ist im Mittel −0,57 bzw. −0,72 – der Nukleolus belastet Spediteure mit hohen Alleinkosten weniger, mit niedrigen mehr. Standardfall: 13,8 %, Ballung (Seed 35): 11 %. | `test_nucleolus_and_shapley_differ_systematically`, `test_preset_standard`, `test_preset_clustered` |
| Sind die naheliegenden Aufteilungen stabil? | Nein: bei 4 Spediteuren (Seed 35) liegen proportional und gleiche Ersparnis außerhalb des Kerns; im Ballungs-Standardfall verletzt die proportionale Aufteilung eine Koalition um 26,2 km. | `test_preset_four_carriers`, `test_preset_clustered` |
| Was ändert sich mit mehr Spediteuren? | Von 4 auf 8 (je 20 Instanzen, gleichmäßig): der Anteil mit Shapley außerhalb des Kerns steigt von 0 % auf 20 % (grobe Schätzung bei 20 Instanzen), der Abstand Nukleolus–Shapley von 4,1 % auf 11,7 %, die Kern-Breite je Spediteur sinkt von 26 % auf 21 %, der Nukleolus braucht 15,1 statt 4,0 Stufen. Der Kern bleibt in diesen Instanzen nicht leer. | `test_scaling_trends`, `test_readme_scaling_numbers` |
| Kern von drei Spediteuren | Seed 57: ein Fünfeck in der Ebene der Anteile (Ecken 25,3/26,0, 37,4/26,0, 37,4/39,2, 1,3/75,3, 1,3/50,1); Nukleolus 19,3 / 44,7 / 59,3 km, Shapley 17,3 / 48,7 / 57,3 km, gemeinsam 123,3 km. | `test_preset_three_carriers_polygon` |

## Ehrliche Grenzen

| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Stabil heißt: keine Gruppe würde sich abspalten** | Bedingung an alle $2^n - 1$ Koalitionen; bei 30 Spediteuren über eine Milliarde, und jeder Koalitionswert ist ein Tourenproblem. | Stichprobe/Approximation (shapley-demo) |
| **Der Nukleolus ist die beste Aufteilung** | Er ist eine Fairness-Idee unter vielen und weicht deutlich vom Shapley-Wert ab; welche gilt, ist eine Wertfrage. | – |
| **Alle melden ihre Kosten ehrlich** | Die Koalitionswerte kennt in der Praxis niemand vollständig. | Kostenteilung mit Anreizen (nächstes Stück) |
| **Zufällige Lagen der Stopps** | In den 80 zufälligen Instanzen und in der Suche trat kein leerer Kern auf; von Hand gesetzte Stopps (siehe Befunde) haben im selben Modell einen. | Least Core (kleinster größter Überschuss) |
| **Die Kooperation ist einmalig und fest** | Über Zeit ändern sich Aufträge und damit die Koalitionswerte; jede Aufteilung müsste neu gerechnet werden. | – |

Die Messreihen gelten für diese Vehikelfamilie und die genannten Größen (bis 10 Spediteure in der App, 8 in den Experimenten). Dass in 80 Instanzen und in der Suche kein leerer Kern auftrat, ist ein
Befund über diese Familie – keine Aussage über alle Traveling-Salesman-Spiele.

Verwandt: [shapley-demo](https://sebastianhanisch-shapley-demo.streamlit.app/) (Vorgänger), [maut-demo](https://sebastianhanisch-maut-demo.streamlit.app/) (Preise, die Externalitäten einpreisen – der Zwilling der
Kostenteilung).

## Tests

Pytest-Suite (`pytest tests/ -v`): Held-Karp gegen Brute-Force, Shapley und Axiome (aus shapley-demo übernommen), Least Core / Kern-Spielraum / Nukleolus per Handrechnung und gegen Gitter- und
Zufallssuche, Struktureigenschaften, Kern-Vieleck, Vehikel und Experimente (Form, Reproduzierbarkeit), AppTest-Rauchtests (jedes Preset, Kern-Dreieck-Auswahl, Permalink-Grenzen, Extremwerte, drei
Experimente auf Abruf) und `test_claims.py` (jede Zahl aus diesem README; Einzelinstanzen exakt auf die gezeigte Rundung, Mehr-Instanz-Zahlen mit großzügigen Bändern).

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Einstiegspunkt |
| `kn_constants.py` | Vehikel-Konstanten, Regler-Grenzen, Experiment-Seeds |
| `kn_presets.py` | Permalink/Presets-Mechanik |
| `kn_scenario.py` | Vehikel B (Depot, Stopps, Entfernungen) |
| `kn_game.py` | Held-Karp, Shapley, Kern-Prüfung, Vergleichs-Aufteilungen |
| `kn_core.py` | Least Core, Kern-Spielraum, Nukleolus (LP-Folge) |
| `kn_evaluation.py` | Analyse einer Instanz, Kern-Vieleck, drei Experimente |
| `kn_visualization.py` | Plotly-Abbildungen |

## Bewusst nicht umgesetzt

- Der Kern bei mehr als 10 Spediteuren (2^n Nebenbedingungen; Held-Karp in Python) und bei Kapazitäten/Mehr-Stopp-Spediteuren.
- Weitere Lösungskonzepte (Kernel, τ-Wert) und der Nukleolus mit der Bedingung „keiner zahlt mehr als allein“ für Spiele mit leerem Kern: die Demo rechnet ohne sie (Prenukleolus).
- Ein PDF-Export – wie bei den anderen Konzepte-Demos dieses Portfolios nicht Teil der Linie.

## Lokal ausführen

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Gebaut mit Streamlit, Plotly, numpy und scipy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html).
