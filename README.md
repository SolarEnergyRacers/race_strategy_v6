# race_strategy_v6

Strategie-Software der Solar Energy Racers für die Sasol Solar Challenge 2026:
Energiemodell des Autos, Wetter entlang der Route, Tagesplanung (Tempo, Loops,
Stopps) und die Live-Anzeige im Begleitfahrzeug.

Die Routen und die Rennkonfiguration liegen im privaten Repo
`race_strategy_private_v6`, das neben diesem Repo ausgecheckt sein muss.

## Einrichten

```
GitHub/
  race_strategy_v6/            dieses Repo
  race_strategy_private_v6/    Routen, race_config.json, Caches (privat)
```

```
cd race_strategy_v6
pip install -e ".[dev,plots]"
```

Liegt das private Repo woanders: `SSC_ROUTE_DIR` auf dessen `route_geojson/`
setzen. Alle Pfade und ihre Umgebungsvariablen stehen in
`src/ser_strategy/paths.py`.

## Benutzen

| Aufgabe | Befehl | Doku |
|---|---|---|
| Wetter für einen Renntag holen | `python scripts/cache_weather.py 3` | Docstring im Skript |
| Strategie ab einem Punkt rechnen | `python scripts/point_strategy.py` | [docs/point_strategy.md](docs/point_strategy.md) |
| Live-Anzeige im Begleitfahrzeug | `python scripts/live_strategy.py --host …` | [docs/live_strategy.md](docs/live_strategy.md) |
| Telemetrie-API prüfen | `python scripts/check_telemetry_api.py` | Docstring im Skript |
| Route kompilieren (braucht SRTM) | `python scripts/routes/compile_one.py dayN_loop.geojson` | Docstring im Skript |

## Aufbau

```
src/ser_strategy/
  paths.py     alle Verzeichnisse an einem Ort
  model/       Fahrzeug- und Batterieparameter (coeffs), Fahr- und Batteriemodell
  weather/     Open-Meteo-Abruf mit Cache, Sonnenstand
  route/       Routen lesen/kompilieren, Valhalla-Strassendaten, Rennkonfiguration
  plan/        Tagesplan rechnen, Plandateien, Ausgabe, Plots
  live/        Live-Vergleich Plan gegen Telemetrie, Client für live_monitoring
scripts/       Einstiegspunkte (siehe oben), scripts/routes/ für die Routen
tests/         pytest; tests/regression/ rechnet Rennszenarien nach
docs/          Anleitungen
```

Nicht versioniert: `cache/` (Wetter) und `plans/` (Plandateien).

## Testen

```
pytest
```

`tests/test_regression.py` rechnet 28 Szenarien aus dem Rennen nach und
vergleicht sie exakt mit der Referenz in
`race_strategy_private_v6/regression/reference.zip` (oder dem entpackten
Ordner `reference/`). Ohne privates Repo wird er
übersprungen.
