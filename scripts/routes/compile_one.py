"""Compile one route geojson into compiled/<name>.pkl, non-interactively.

Same thing route/compile.py's __main__ block does, minus the plots and the
overwrite prompt, so it can be run the evening the Golden Envelope arrives:

    (aus race_strategy_v6/scripts/routes, Daten in race_strategy_private_v6)
    python compile_one.py day2_loop.geojson

Needs, in this order:
  * internet - roadinfo.get_info() POSTs the LineString to
    valhalla1.openstreetmap.de and writes the answer to
    route_geojson/valhalla_cache/<sha256 of the geojson file>. That file IS
    the "valhalla cache" - it appears by itself on the first successful
    run, there is nothing to build by hand.
  * the SRTM tile(s) the route crosses, in the directory named by
    localconfig.json. kmz_to_geojson.py prints which ones.

Watch the log for two things:
  * 'failed to match point ...' - Valhalla could not snap a node to a road.
    Sparse nodes in town are the usual cause; the affected segments end up
    with NaN speed.
  * 'routing speed is NaN for N segments' - same problem, counted.
"""

import argparse
import logging as lg
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig

from ser_strategy import paths
from ser_strategy.route.compile import compile_route

ROOT = paths.route_dir()
DIR_COMPILED = paths.compiled_dir()

UNIT_DIST = 10     # m, resampling grid for the altitude filter
FILT_DIST = 1000   # m, altitude filter length


def savgol(altitude):
    return sig.savgol_filter(altitude, FILT_DIST // UNIT_DIST, 3)


def fill_speed_gaps(route: pd.DataFrame,
                    column: str = "speed_route") -> pd.DataFrame:
    """Fill NaN routing speeds from the nearest node that has one.

    Valhalla returns 'unmatched' for nodes it cannot snap to a road - a
    node inside a school yard or on an unmapped driveway, typically the
    first one or two of a loop that starts at the control stop. The
    resulting NaN is not cosmetic: apply_speed_limit() in driving.py
    raises ValueError on any NaN, so a single unmatched node makes the
    whole route unusable for the energy calculation.

    Every filled value is INVENTED and logged as a warning. Check that
    the affected nodes are where you expect (start/finish yard, not the
    open road) before trusting the result.
    """
    s = route[column].to_numpy(dtype=float)
    bad = np.isnan(s)
    if not bad.any():
        return route

    good = np.flatnonzero(~bad)
    if not len(good):
        raise ValueError(
            f"every node lacks '{column}' - nothing to interpolate from. "
            f"Did Valhalla match anything at all?")

    along = route.index.to_numpy(dtype=float)
    pos = np.flatnonzero(bad)
    src = good[np.argmin(np.abs(along[pos][:, None] - along[good][None, :]),
                         axis=1)]

    out = route.copy()
    filled = s.copy()
    filled[pos] = s[src]
    out[column] = filled
    for p, n in zip(pos, src):
        lg.warning(
            f"{column}: node at {along[p]:7.0f} m was unmatched - filled "
            f"with {filled[p]:.1f} km/h taken from the node at "
            f"{along[n]:.0f} m ({abs(along[p]-along[n]):.0f} m away)")
    lg.warning(f"{column}: {len(pos)} of {len(s)} values are interpolated, "
               f"not from Valhalla")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("geojson", type=Path, help="route file, e.g. day2_loop.geojson")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing pickle")
    ap.add_argument("--official-km", type=float, default=None,
                    help="organiser's figure to check against. For a loop "
                         "give the ONE WAY distance, i.e. half of the "
                         "published loop distance")
    ap.add_argument("--fill-speed-gaps", action="store_true",
                    help="fill NaN speed_route from the nearest matched "
                         "node. Needed when Valhalla leaves a node "
                         "unmatched, because apply_speed_limit() raises on "
                         "NaN. Every filled value is logged.")
    args = ap.parse_args()

    lg.basicConfig(level=lg.INFO, format="%(levelname)-7s %(message)s")

    fp = args.geojson if args.geojson.is_absolute() else ROOT / args.geojson
    if not fp.is_file():
        raise FileNotFoundError(fp)

    fp_out = DIR_COMPILED / f"{fp.name}.pkl"
    if fp_out.exists() and not args.force:
        raise FileExistsError(
            f"{fp_out} exists - pass --force to overwrite. Note that the "
            f"Valhalla cache is keyed by the geojson's hash, so a changed "
            f"geojson means a new API query and an orphaned cache file "
            f"(roadinfo.scan_cache() lists those).")
    DIR_COMPILED.mkdir(exist_ok=True)

    route = compile_route(fp, UNIT_DIST, savgol)

    n_gaps = int(route["speed_route"].isna().sum())
    if n_gaps and args.fill_speed_gaps:
        route = fill_speed_gaps(route)
    elif n_gaps:
        lg.error(
            f"{n_gaps} node(s) have no routing speed (Valhalla left them "
            f"unmatched). apply_speed_limit() in driving.py raises "
            f"ValueError on NaN, so this route cannot be used for the "
            f"energy calculation yet. Re-run with --fill-speed-gaps (uses "
            f"the cached Valhalla answer, no new API call), or move the "
            f"affected nodes onto a mapped road and re-export.")

    length_km = route.index[-1] / 1000
    lg.info(f"compiled {len(route)} nodes, {length_km:.3f} km one way "
            f"({2*length_km:.2f} km out and back)")
    if args.official_km is not None:
        delta = length_km - args.official_km
        level = lg.warning if abs(delta) > 0.75 else lg.info
        level(f"vs official {args.official_km:.1f} km one way: {delta:+.3f} km")

    route.to_pickle(fp_out)
    lg.info(f"wrote {fp_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
