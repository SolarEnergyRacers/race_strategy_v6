"""Regression: point_strategy.py rechnet die Rennszenarien wie die Referenz.

Die Referenz enthaelt Routenkoordinaten und liegt deshalb im privaten Repo,
als ein Ordner oder als ZIP desselben Ordners:

    race_strategy_private_v6/regression/reference/<szenario>/...
    race_strategy_private_v6/regression/reference.zip

(oder $SSC_REGRESSION_REF). Fehlt sie, wird der Test uebersprungen.
Neue Referenz nach einer GEWOLLTEN Aenderung der Zahlen:

    python tests/regression/make_reference.py <private-repo>/regression/reference
    (danach den Ordner wieder als reference.zip packen, falls so abgelegt)

Laufzeit etwa eine Minute.
"""
import os
import subprocess
import zipfile
import sys
from pathlib import Path

import pytest

from ser_strategy import paths

HERE = Path(__file__).resolve().parent / "regression"


def _reference() -> Path | None:
    """Ordner oder ZIP der Referenz, None wenn keine da ist."""
    if env := os.environ.get("SSC_REGRESSION_REF"):
        cands = [Path(env)]
    else:
        try:
            base = paths.route_dir().parent / "regression"
        except FileNotFoundError:
            return None
        cands = [base / "reference", base / "reference.zip"]
    for c in cands:
        if c.is_dir() or (c.is_file() and c.suffix == ".zip"):
            return c
    return None


def test_reference_scenarios(tmp_path):
    ref = _reference()
    if ref is None:
        pytest.skip("keine Referenz gefunden (privates Repo oder "
                    "SSC_REGRESSION_REF)")
    if ref.is_file():
        with zipfile.ZipFile(ref) as z:
            z.extractall(tmp_path / "ref")
        inner = [p for p in (tmp_path / "ref").iterdir() if p.is_dir()]
        # ZIP mit oder ohne den Ordner 'reference' als oberste Ebene
        ref = (inner[0] if len(inner) == 1 and inner[0].name == "reference"
               else tmp_path / "ref")
    new = tmp_path / "new"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    subprocess.run([sys.executable, str(HERE / "make_reference.py"),
                    str(new)], check=True, stdout=subprocess.DEVNULL, env=env)
    r = subprocess.run([sys.executable, str(HERE / "compare.py"),
                        str(ref), str(new)],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env)
    assert r.returncode == 0, r.stdout[-3000:]
