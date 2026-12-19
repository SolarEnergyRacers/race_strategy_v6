"""Rechnet alle Referenz-Szenarien mit einem Code-Stand und legt die Ergebnisse ab.

    python tests/regression/make_reference.py <ausgabe-dir> [<scripts-dir>]

Die Szenarien sind aus Plandateien abgeleitet, die waehrend des Rennens
entstanden sind (Tag, Uhrzeit, Streckenteil, km, Packstand, Modus).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

out_root = Path(sys.argv[1]).resolve()
scripts_dir = (Path(sys.argv[2]) if len(sys.argv) > 2
               else HERE.parents[1] / "scripts").resolve()
scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))

# UTF-8 fest: unter Windows waere die Pipe sonst cp1252, und Zeichen wie
# "\u2192" in der Ausgabe von point_strategy.py brechen den Lauf ab.
env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0",
           PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

for sc in scenarios:
    d = out_root / sc["name"]
    plans = d / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    for f in plans.glob("*.json"):
        f.unlink()
    cmd = [sys.executable, str(HERE / "run_ref.py"), str(scripts_dir),
           *sc["args"], "--plans-dir", str(plans)]
    r = subprocess.run(cmd, cwd=scripts_dir, env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, encoding="utf-8",
                       timeout=900)
    (d / "stdout.txt").write_text(r.stdout, encoding="utf-8")
    (d / "stderr.txt").write_text(r.stderr, encoding="utf-8")
    (d / "returncode.txt").write_text(str(r.returncode), encoding="utf-8")
    n = len(list(plans.glob("*.json")))
    print(f"{sc['name']:45s} rc={r.returncode} plans={n}", flush=True)
