"""Recompile selected routes into compiled/*.pkl without plotting or prompting.

Reads and writes route_geojson/ of the private repository (ser_strategy.paths):

    python recompile_routes.py                 # the six stale loops
    python recompile_routes.py day5_loop       # a subset
    python recompile_routes.py --all           # every *.geojson in the folder
    python recompile_routes.py --check         # compile, compare, write nothing

Requires the ser_strategy package installed, localconfig.json (or
SSC_SRTM_DIR) pointing at the SRTM tiles, and a populated valhalla_cache/
(otherwise roadinfo goes to the network).
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig

from ser_strategy import paths
from ser_strategy.route.compile import compile_route

ROOT = paths.route_dir()
DIR_COMPILED = paths.compiled_dir()

# the six loops affected by the 2026-09-06 route rework:
# day4/5/6/8 got a new geojson source, day1/7 only corrected valhalla data
DEFAULT = [
    "day1_loop",
    "day4_loop",
    "day5_loop",
    "day6_loop",
    "day7_loop",
    "day8_loop",
]

FILT_DIST = 1000  # m
UNIT_DIST = 10    # m

lg = logging.getLogger("recompile")


def savgol_filter(altitude: np.ndarray) -> np.ndarray:
    return sig.savgol_filter(altitude, FILT_DIST // UNIT_DIST, 3)


def altitude_up_down(alt) -> tuple[float, float]:
    d = np.diff(np.asarray(alt))
    return float(d[d > 0].sum()), float(d[d < 0].sum())


def describe(df: pd.DataFrame) -> str:
    up, down = altitude_up_down(df["altitude"])
    return (f"{df.index[-1]/1000:7.3f} km, {len(df):5d} Knoten, "
            f"+{up:4.0f}/{down:5.0f} m, "
            f"speed_route NaN {int(df['speed_route'].isna().sum()):4d}, "
            f"speed_limit NaN {int(df['speed_limit'].isna().sum()):4d}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*",
                    help="route names without .geojson (default: the six loops)")
    ap.add_argument("--all", action="store_true",
                    help="compile every *.geojson in the folder")
    ap.add_argument("--check", action="store_true",
                    help="do not write, only report what would change")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if args.all:
        names = sorted(fp.stem for fp in ROOT.glob("*.geojson"))
    else:
        names = args.names or DEFAULT

    DIR_COMPILED.mkdir(exist_ok=True)
    summary, failed = [], []

    for name in names:
        fp_in = ROOT / f"{name}.geojson"
        if not fp_in.exists():
            lg.error(f"{fp_in} existiert nicht - uebersprungen")
            failed.append(name)
            continue
        fp_out = DIR_COMPILED / f"{name}.geojson.pkl"

        lg.info(f"=== {name} ===")
        try:
            route = compile_route(fp_in, UNIT_DIST, savgol_filter)
        except Exception as e:                      # noqa: BLE001
            lg.error(f"{name}: compile_route() fehlgeschlagen: {e!r}")
            failed.append(name)
            continue

        before = None
        if fp_out.exists():
            try:
                before = pd.read_pickle(fp_out)
            except Exception as e:                  # noqa: BLE001
                lg.warning(f"{fp_out.name} nicht lesbar ({e!r}) - wird ersetzt")

        summary.append((
            name,
            describe(before) if before is not None else "(bisher nicht kompiliert)",
            describe(route),
        ))

        if args.check:
            lg.info(f"{name}: --check, nichts geschrieben")
            continue
        route.to_pickle(fp_out)
        lg.info(f"{name}: geschrieben nach {fp_out}")

    print("\n" + "=" * 78)
    for name, old, new in summary:
        print(f"{name}")
        print(f"   vorher: {old}")
        print(f"   nachher:{new}")
    if failed:
        print(f"\nFEHLGESCHLAGEN: {', '.join(failed)}")
    print("=" * 78)
    print("Danach zur Kontrolle: python -m ser_strategy.route.raceconfig "
          "(prueft die Laengen gegen official_km)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
