"""Regression: point_strategy.py rechnet die Rennszenarien wie die Referenz.

Die Referenz enthaelt Routenkoordinaten und liegt deshalb im privaten Repo:

    race_strategy_private_v6/regression/reference/<szenario>/...

(oder $SSC_REGRESSION_REF). Fehlt sie, wird der Test uebersprungen.
Neue Referenz nach einer GEWOLLTEN Aenderung der Zahlen:

    python tests/regression/make_reference.py <private-repo>/regression/reference

Laufzeit etwa eine Minute.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ser_strategy import paths

HERE = Path(__file__).resolve().parent / "regression"


def _reference_dir() -> Path | None:
    if env := os.environ.get("SSC_REGRESSION_REF"):
        return Path(env) if Path(env).is_dir() else None
    try:
        d = paths.route_dir().parent / "regression" / "reference"
    except FileNotFoundError:
        return None
    return d if d.is_dir() else None


def test_reference_scenarios(tmp_path):
    ref = _reference_dir()
    if ref is None:
        pytest.skip("keine Referenz gefunden (privates Repo oder "
                    "SSC_REGRESSION_REF)")
    subprocess.run([sys.executable, str(HERE / "make_reference.py"),
                    str(tmp_path)], check=True, stdout=subprocess.DEVNULL)
    r = subprocess.run([sys.executable, str(HERE / "compare.py"),
                        str(ref), str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
