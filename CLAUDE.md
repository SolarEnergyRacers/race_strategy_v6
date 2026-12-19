# race_strategy_v6 – Hinweise für Claude

Strategie-Software für die Sasol Solar Challenge (8 Tage, Johannesburg → Kapstadt).
Jeder Tag: Start → Kontrollstopp (Pflichthalt) → beliebig viele Loops →
Ziel. Ziel des Teams: möglichst viele Kilometer. Die Software beantwortet, wie
schnell gefahren und wie viele Loops gefahren werden sollen, und vergleicht im
Rennen Plan und Telemetrie.

## Zwei Repos

- `race_strategy_v6` (dieses, öffentlich): nur Code.
- `race_strategy_private_v6` (privat, daneben ausgecheckt): Routen-geojson,
  `race_config.json`, kompilierte Routen, Valhalla-Cache, Regressionsreferenz.
  **Nichts aus dem privaten Repo und keine Routenkoordinaten hier committen.**
- Verzeichnisse nur über `ser_strategy.paths`, nie über `Path(__file__).parents[n]`
  oder `sys.path`.

## Befehle

- Installieren: `pip install -e ".[dev,plots]"`
- Tests: `pytest` (Regression läuft ~1 min, braucht das private Repo)
- Neue Referenz nur nach einer **gewollten** Änderung der Zahlen:
  `python tests/regression/make_reference.py ../race_strategy_private_v6/regression/reference`,
  danach als `reference.zip` packen (so liegt sie im privaten Repo)

## Arbeitsweise

- Reine Umbauten (Verschieben, Umbenennen, Aufräumen) müssen die Regression
  unverändert bestehen. Ändern sich Zahlen, ist es kein reiner Umbau: im Commit
  sagen, welche Zahlen sich warum ändern, und die Referenz erst dann neu
  schreiben.
- Ein Thema pro Commit.
- Code und Kommentare auf Englisch, Anleitungen in `docs/` auf Deutsch.
- Wetter wird in der Planung **nur aus dem Cache** gelesen
  (`scripts/cache_weather.py` holt es). Das bleibt so: gleiche Eingaben,
  gleiche Zahlen.

## Fachliche Konventionen

- Tag über Energie rechnen, Spannung nur zum Nachjustieren (OCV-Plateau, siehe
  `model/battery.py`).
- Strom-Vorzeichen: Telemetrie negativ = Entladen; `model/battery.py` rechnet
  intern positiv = Entladen. Umrechnung nur in `TelemetrySigns.batt_power()`.
- Zeiten im Rennen: SAST (`Africa/Johannesburg`); naive Eingaben gelten als SAST.
- Solarleistung kommt pro MPPT von der Ausgangsseite (`live/ser_client.py`).
