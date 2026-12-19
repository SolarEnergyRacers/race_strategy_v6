"""Referenzlauf fuer point_strategy.py, unabhaengig vom heutigen Datum.

Das Rennen liegt in der Vergangenheit. openmeteo._is_archive_date() schaltet
deshalb auf das Open-Meteo-Archiv um und findet die Prognosen aus dem Rennen
nicht mehr. Fuer die Referenz wird diese Entscheidung auf "Prognose" fixiert,
damit die '_latest'-Dateien aus dem Rennen gelesen werden.

Aufruf:  python run_ref.py <scripts-dir> <point_strategy-Argumente...>
"""
import runpy
import sys
from pathlib import Path

scripts_dir = Path(sys.argv[1]).resolve()
args = sys.argv[2:]

sys.path.insert(0, str(scripts_dir))

from ser_strategy.plan import inputs
from ser_strategy.weather import openmeteo


def never_archive(day):
    return False


openmeteo._is_archive_date = never_archive
inputs._is_archive_date = never_archive   # per Name importiert

sys.argv = ["point_strategy.py", *args]
runpy.run_path(str(scripts_dir / "point_strategy.py"), run_name="__main__")
