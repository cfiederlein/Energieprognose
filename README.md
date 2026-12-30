# Energieprognose für einen Prosumer-Haushalt

**Begleitmaterial zur Hausarbeit**  
Modul MMLNEN · Machine Learning – Neuronale Netze und Deep Learning · Alternative A

Wie viel Strom erzeugt die Photovoltaikanlage in den nächsten 24 Stunden, wie viel verbraucht der Haushalt und wann entsteht ein Überschuss? Die Modelle erstellen zu jeder vollen Stunde eine Prognose für die nächsten 24 Einzelstunden. Als Historie dienen jeweils die vergangenen 168 Stunden.

Die **Residuallast** ergibt sich aus dem Stromverbrauch abzüglich der PV-Erzeugung, jeweils vor dem Laden oder Entladen des Speichers. Ein negativer Wert zeigt einen PV-Überschuss an.

## Ergebnisse direkt prüfen

Beide Notebooks enthalten die Ausgaben des ausgewerteten Laufs. Zum Nachlesen ist kein neues Training erforderlich.

| Datei | Inhalt |
| --- | --- |
| [01_Datenaufbereitung.ipynb](01_Datenaufbereitung.ipynb) | Energiebilanz, Zeitumstellungen, Zusammenführung mit dem Wetter, Merkmalsbildung und explorative Analyse |
| [02_Modellierung.ipynb](02_Modellierung.ipynb) | Prognosefenster, Modellwahl und Training, Testjahr, Residuallast, Merkmalsbedeutung und Robustheit |
| [Daten](Daten/) | Elf Eingabedateien für beide Notebooks |
| [Referenz](Referenz/) | Gesicherter Lauf der Hausarbeit mit [Tabellen](Referenz/tabellen/), [Abbildungen](Referenz/abbildungen/) und [Laufbericht](Referenz/Laufbericht.txt) |

### Zentrales Ergebnis

Bei der Residuallast senkt die Kombination aus einem mehrschichtigen Perzeptron (MLP) und Gradient Boosting (GBM) den mittleren absoluten Fehler gegenüber der Vortagspersistenz um 38,4 %. Gegenüber dem GBM allein ist der Vorteil mit 2,6 % kleiner. Beide Verfahren erkennen rund 94 % der tatsächlichen Überschussstunden.

| Modell | MAE der Residuallast in kWh | RMSE in kWh | Erkannte Überschüsse |
| --- | ---: | ---: | ---: |
| Vortagspersistenz | 0,940 | 1,429 | 86,0 % |
| GBM | 0,595 | 0,883 | 94,0 % |
| MLP + GBM | 0,579 | 0,862 | 94,0 % |

Die Angaben beziehen sich auf die [Auswertung mit angereicherten Vortagsprognosen (PE)](Referenz/tabellen/residuallast_PE.csv). Die Erkennungsrate beschreibt den Anteil der tatsächlichen Überschüsse, den das Modell erkennt. Wie oft angekündigte Überschüsse ausbleiben, lässt sich daraus allein nicht ablesen.

![Vergleich der stündlichen Prognosen mit den gemessenen Werten an zwei PV-Beispieltagen und einem kalten Wintertag](Referenz/abbildungen/beispiele_PE.png)

*Abbildung 6 der Hausarbeit. Die drei Tage veranschaulichen einzelne Prognoseverläufe. Die Kennzahlen beruhen auf dem gesamten Testjahr.*

### Zuordnung zur Hausarbeit

| Stelle | Ergebnisse des dokumentierten Laufs |
| --- | --- |
| Tabelle 3 · Netze und Training | [Rastersuche in M](Referenz/tabellen/rastersuche_M.csv) und [Epochen und Parameter in PE](Referenz/tabellen/epochen_PE.csv) |
| Tabelle 4 · Prognosefehler | [PV-Erzeugung](Referenz/tabellen/ergebnisse_PE_PV-Erzeugung.csv) und [Verbrauch](Referenz/tabellen/ergebnisse_PE_Verbrauch.csv) |
| Tabelle 5 · Diebold-Mariano-Tests | [Vergleiche in PE](Referenz/tabellen/dm_tests_PE.csv) und [ergänzende Vergleiche](Referenz/tabellen/dm_tests_zusatz.csv) |
| Tabelle 6 · Residuallast | [Fehler und Überschusserkennung](Referenz/tabellen/residuallast_PE.csv) |
| Abschnitt 4.4 · Robustheit | Notebook 2, Abschnitt 11, u. a. [Bootstrap](Referenz/tabellen/bootstrap_PE.csv), [Wettervorlauf](Referenz/tabellen/vorlauf_PE.csv) und [Sperrzone](Referenz/tabellen/sperrzone.csv) |

## Versuchsaufbau

Die Messreihe reicht vom 07.07.2023 bis zum 06.07.2026 und umfasst nach der Aufbereitung 26.304 Stunden. Das Testjahr beginnt am 07.07.2025. Wegen des Heizungswechsels werden für die Verbrauchsprognose nur Fenster verwendet, die vollständig ab dem 14.12.2023 liegen. Vor dem Testjahr bilden die Kalenderwochen mit einer durch vier teilbaren ISO-Wochennummer den Validierungssatz.

Die Modelle MLP, LSTM und GRU werden mit naiven Verfahren, Ridge-Regression und GBM verglichen. Die [Fehlertabellen](Referenz/tabellen/ueberblick.csv) berücksichtigen 8.737 stündliche Prognosestarts. Die statistischen Tests verwenden die 365 Starts um Mitternacht in Ortszeit. Die p-Werte werden je Testfamilie nach Holm korrigiert.

| Satz | Wetterinformationen für die Zielstunden |
| --- | --- |
| K | Keine Wetterdaten, nur Kalender und berechnete Sonnenmerkmale als Zukunftsinformationen |
| M | Gemessene Wetterwerte als rückblickender Vergleich |
| P | ICON-Vorhersagen |
| PE | ICON-Vorhersagen, Einstrahlung auf Ost- und Westdach und Mittelwerte der verfügbaren Wettermodelle |

In P und PE dienen Kurzfristprognosen dem Training und der Validierung. Im Test werden archivierte Vortagswerte verwendet. Der Vorlauf bezieht sich auf die jeweilige Zielstunde. Notebook 2 untersucht in Abschnitt 11.3 zusätzlich längere Vorläufe. Die Ergebnisse beziehen sich auf einen Haushalt und ein Testjahr.

## Notebooks erneut ausführen

Für den dokumentierten Lauf kamen Windows 11, Python 3.14.3 (64 Bit), Keras 3.16.0 und TensorFlow 2.22.1 auf der CPU zum Einsatz. Die [Paketliste](requirements.txt) enthält die verwendeten Versionen der direkt benötigten Pakete sowie JupyterLab.

1. Das Repository vollständig herunterladen und entpacken oder klonen. Eine PowerShell im Ordner mit den beiden Notebooks und dem Unterordner `Daten` öffnen.
2. Mit Python 3.14 eine eigene Umgebung anlegen und JupyterLab starten.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:KERAS_BACKEND = "tensorflow"
.\.venv\Scripts\python.exe -m jupyterlab
```

3. In JupyterLab zuerst **Notebook 1** mit neuem Python-Kernel vollständig ausführen. Es erstellt `Ergebnisse/daten_stuendlich.csv` und `Ergebnisse/laufzeit_aufbereitung.csv`.
4. Danach **Notebook 2** mit einem eigenen neuen Kernel von oben nach unten ausführen. Die Modellierung liest die beiden Exporte sowie die neun Wetterprognosedateien. Alle Eingaben liegen lokal vor. Ein erneuter Abruf der Wetterdaten ist nicht erforderlich.

**Bei wiederholter Ausführung** vor einem vollständigen Neutraining den bestehenden Ordner `Ergebnisse` umbenennen und mit Notebook 1 beginnen. Andernfalls kann Notebook 2 gespeicherte Modelle wiederverwenden und Zeitmessungen an bestehende Protokolle anhängen. Der Ordner `Referenz` bleibt bei einer Neuberechnung unverändert.

Die Aufbereitung dauerte rund 33 Sekunden, die Modellierung etwa 3 Stunden und 6 Minuten auf einem Intel Core i7-9700F mit 15,9 GiB nutzbarem RAM. Die [160 Keras-Trainingsaufrufe](Referenz/trainingszeiten.csv) einschließlich Validierung sind in dieser Zeit enthalten. Bei erneutem Training können die Ergebnisse trotz festgelegter Seeds abweichen. Für die Zahlen der Hausarbeit ist der gespeicherte Lauf maßgeblich.

## Datenherkunft und Verwendung

| Eingaben in `Daten/` | Herkunft und Verarbeitung |
| --- | --- |
| `Anlage.xlsx` | Privater Export des Energiemanagementsystems in Fünf-Minuten-Intervallen. Notebook 1 bildet stündliche Energiesummen und berücksichtigt die Zeitumstellungen. |
| `Wetter.xlsx` | Stündliche Messwerte für Mannheim von [Meteostat](https://meteostat.net/) und seinen [Datenanbietern](https://meteostat.net/docs/providers). Notebook 1 ordnet die Wettergrößen zeitlich zu und behandelt fehlende Schneehöhen. |
| `ICON_*.csv`, `Mehrmodell_*.csv`, `Strahlung_*.csv` | Wettervorhersagen von [Open-Meteo](https://open-meteo.com/) über die [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) und die [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api). Verwendet werden Modelle von DWD, Météo-France, NOAA und ECMWF. Notebook 2 ordnet die Stunden zu und berechnet die Einstrahlung auf die Dachflächen sowie Modellmittel. |

Für die Wetterdaten gelten die Quellenhinweise von [Meteostat](https://meteostat.net/docs/license) und [Open-Meteo](https://open-meteo.com/en/terms) sowie [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Die Bearbeitungsschritte sind in den Notebooks dokumentiert.
