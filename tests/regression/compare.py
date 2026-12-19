"""Vergleicht zwei Referenzlaeufe (Ordner von make_reference.py).

    python compare.py <referenz-dir> <neu-dir>

Ignoriert nur, was sich von Lauf zu Lauf aendern MUSS: Erstellzeit der
Plandatei, deren Zeitstempel im Dateinamen, das Alter des Wetter-Caches
("geholt vor ...") und Pfade. Zahlen muessen exakt gleich sein.
Exit-Code 0 = identisch.
"""
import json
import re
import sys
from pathlib import Path

ref, new = Path(sys.argv[1]), Path(sys.argv[2])

VOLATILE_KEYS = {"created_utc", "reading_age_s"}
TS_IN_NAME = re.compile(r"_\d{8}T\d{6}(?=\.json)")


def norm_text(s: str) -> str:
    s = re.sub(r"geholt vor [\d:]+", "geholt vor X", s)
    s = TS_IN_NAME.sub("_TS", s)
    s = re.sub(r"_\d{8}T\d{6}\.json", "_TS.json", s)
    s = re.sub(r"\(/[^)]*\)", "(PFAD)", s)
    s = re.sub(r"/home/claude/\S+", "PFAD", s)
    return s


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in VOLATILE_KEYS}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def first_diff(a, b, path="$"):
    if type(a) is not type(b):
        return f"{path}: Typ {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: nur in {'neu' if k not in a else 'ref'}"
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: Laenge {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


bad = 0
for sc in sorted(p.name for p in ref.iterdir() if p.is_dir()):
    r, n = ref / sc, new / sc
    problems = []
    if not n.is_dir():
        problems.append("fehlt im neuen Lauf")
    else:
        for f in ("returncode.txt", "stdout.txt"):
            a = norm_text((r / f).read_text(encoding="utf-8"))
            b = norm_text((n / f).read_text(encoding="utf-8"))
            if a != b:
                al, bl = a.splitlines(), b.splitlines()
                for i, (x, y) in enumerate(zip(al, bl)):
                    if x != y:
                        problems.append(f"{f} Zeile {i+1}:\n    ref: {x}\n    neu: {y}")
                        break
                else:
                    problems.append(f"{f}: Laenge {len(al)} != {len(bl)}")
        rp = {TS_IN_NAME.sub("", p.name): p for p in (r / "plans").glob("*.json")}
        np_ = {TS_IN_NAME.sub("", p.name): p for p in (n / "plans").glob("*.json")}
        if set(rp) != set(np_):
            problems.append(f"Plandateien verschieden: {sorted(set(rp) ^ set(np_))}")
        for k in sorted(set(rp) & set(np_)):
            d = first_diff(strip(json.loads(rp[k].read_text(encoding="utf-8"))),
                           strip(json.loads(np_[k].read_text(encoding="utf-8"))))
            if d:
                problems.append(f"{k}: {d}")
    if problems:
        bad += 1
        print(f"ABWEICHUNG {sc}")
        for p in problems[:2]:
            print("   ", p)
    else:
        print(f"ok         {sc}")

print(f"\n{bad} von {len(list(ref.iterdir()))} Szenarien weichen ab")
sys.exit(1 if bad else 0)
