"""Build the Day 6 Unlimited Loop route from Valhalla instead of drawing it.

    (aus race_strategy_v6/scripts/routes, Daten in race_strategy_private_v6)
    python make_unlimited_route.py
    python compile_one.py day6_unlimited_loop.geojson --fill-speed-gaps \
           --official-km 110

The Special Stage has no KML/KMZ from the organisers (Team Notice, section
"Navigation"). Drawing 110 km of R355 by hand is not just slow, it is worse:
the compiled route takes its NODES straight from the geojson - Valhalla's
map matching answers point i for point i - so the node spacing of the drawn
line IS the resolution of the altitude profile. day6_route1 has 114 nodes on
310 km, i.e. 2.7 km between nodes, and on a stage that drops a kilometre to
the coast the altitude profile is the whole calculation.

So the line is generated instead: one routing request Springbok control stop
-> Kleinsee, the answer's shape resampled to a fixed spacing. The road is the
road Valhalla would drive, at whatever resolution we ask for.

WHAT TO CHECK IN THE OUTPUT, before compiling:
  * the street names printed from the maneuvers say R355. If they do not,
    the router took another road - pass --via LAT,LON to force it back.
  * the routed length is comfortably over --max-km. If Kleinsee turns out to
    be closer than 110 km by road, the cap is the road and not the rule.
  * the SRTM tiles listed are present in the directory localconfig.json
    names, otherwise compile_one.py stops at the altitude step.

The 110 km limit itself is NOT baked in here. The file is cut a little
longer (--max-km, default 112) and the regulation cap lives in
race_config.json as max_turnaround_m - one number, in the data, next to the
rest of the race rules.
"""

from   pathlib import Path
import argparse
import json
import logging as lg
import sys

import numpy as np

from ser_strategy import paths

ROOT = paths.route_dir()
DIR_COMPILED = paths.compiled_dir()

VALHALLA_ROUTE = "https://valhalla1.openstreetmap.de/route"

# Namakwa High School, Springbok: the control stop, and the point the 110 km
# are measured from. Taken from the last node of the compiled day 6 stage
# rather than typed in, so it is the same place the rest of the day ends at.
START_FROM_STAGE = ("day6_route1.geojson.pkl", -1)
START_FALLBACK = (-29.661304, 17.888988)

# Kleinsee. The Competition Vehicle may not enter the town; it is only the
# routing destination, and the line is cut long before it.
DEST_DEFAULT = (-29.6847, 17.0847)

R_EARTH = 6371008.8


# ------------------------------------------------------------------ geodesy --

def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Metres between consecutive points. Same convention as
    geojson.lonlat2angular(), which is what compile_route() will use."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2)**2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def decode_polyline(encoded: str, precision: int = 6) -> np.ndarray:
    """Google/Valhalla encoded polyline -> (N,2) array of [lat, lon].

    Valhalla encodes at precision 6, OSRM and Google at 5. Written out
    rather than pulled from a package: this script has to run on a laptop
    in a chase car, where `pip install` may not be an option.
    """
    factor = float(10 ** precision)
    out, i, lat, lon = [], 0, 0, 0
    n = len(encoded)
    while i < n:
        for axis in (0, 1):
            shift, result = 0, 0
            while True:
                if i >= n:
                    raise ValueError("truncated polyline")
                b = ord(encoded[i]) - 63
                i += 1
                result |= (b & 0x1f) << shift
                shift += 5
                if b < 0x20:
                    break
            d = ~(result >> 1) if (result & 1) else (result >> 1)
            if axis == 0:
                lat += d
            else:
                lon += d
        out.append((lat / factor, lon / factor))
    return np.asarray(out, dtype=float)


def resample(latlon: np.ndarray, spacing_m: float) -> np.ndarray:
    """Resample a polyline to a fixed spacing, keeping both end points.

    Linear along the line, which is right here: the input is already a
    road-following polyline with a few metres between points, so this only
    thins it out. compile_route() does its own cubic resampling at 10 m for
    the altitude filter anyway - what matters is only that the node spacing
    is fine enough to carry the gradient.
    """
    seg = haversine(latlon[:-1, 0], latlon[:-1, 1],
                    latlon[1:, 0], latlon[1:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    # drop duplicate points, otherwise np.interp sees a non-increasing axis
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    s, latlon = s[keep], latlon[keep]
    n = max(int(round(s[-1] / spacing_m)), 1)
    grid = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(grid, s, latlon[:, 0]),
                            np.interp(grid, s, latlon[:, 1])]), s[-1]


def cut_at(latlon: np.ndarray, max_m: float) -> tuple:
    """Keep the head of the line up to max_m, with an interpolated last node."""
    seg = haversine(latlon[:-1, 0], latlon[:-1, 1],
                    latlon[1:, 0], latlon[1:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= max_m:
        return latlon, s[-1]
    i = int(np.searchsorted(s, max_m))
    frac = (max_m - s[i - 1]) / (s[i] - s[i - 1])
    last = latlon[i - 1] + frac * (latlon[i] - latlon[i - 1])
    return np.vstack([latlon[:i], last]), max_m


# ------------------------------------------------------------------- inputs --

def start_point(explicit: str = None) -> tuple:
    if explicit:
        lat, lon = (float(x) for x in explicit.split(","))
        return lat, lon, "--start"
    name, idx = START_FROM_STAGE
    fp = DIR_COMPILED / name
    try:
        import pandas as pd
        row = pd.read_pickle(fp).iloc[idx]
        return float(row["latitude"]), float(row["longitude"]), fp.name
    except Exception as e:                    # missing pickle, no pandas, ...
        lg.warning("%s nicht lesbar (%s) - benutze die fest hinterlegten "
                   "Koordinaten des Kontrollstopps", fp.name,
                   type(e).__name__)
        return START_FALLBACK[0], START_FALLBACK[1], "fallback"


def route_request(start: tuple, dest: tuple, via: list) -> dict:
    import requests

    locs = [{"lat": start[0], "lon": start[1], "type": "break"}]
    for lat, lon in via:
        locs.append({"lat": lat, "lon": lon, "type": "through"})
    locs.append({"lat": dest[0], "lon": dest[1], "type": "break"})

    payload = {
        "locations": locs,
        "costing": "auto",
        # No shortcuts through farm tracks: the Special Stage is an
        # out-and-back on one road, and a router that finds a "faster"
        # gravel bypass would put the convoy somewhere the notice does not
        # allow it.
        "costing_options": {"auto": {"use_tracks": 0.0, "use_living_streets": 0.0}},
        "directions_options": {"units": "kilometers"},
    }
    lg.info("POST %s", VALHALLA_ROUTE)
    r = requests.post(VALHALLA_ROUTE, json=payload, timeout=60)
    if r.status_code >= 300:
        raise SystemExit(f"Valhalla HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def srtm_tiles(latlon: np.ndarray) -> list:
    """Tile names route.srtm.get_height() will look for."""
    out = set()
    for lat, lon in latlon:
        out.add(f"S{int(np.floor(abs(lat))) + 1:02d}"
                f"E{int(np.floor(lon)):03d}")
    return sorted(out)


# --------------------------------------------------------------------- main --

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="'lat,lon'; Default: letzter Knoten von "
                                    "compiled/day6_route1.geojson.pkl")
    ap.add_argument("--to", default=f"{DEST_DEFAULT[0]},{DEST_DEFAULT[1]}",
                    help="Ziel der Routenabfrage, 'lat,lon' (Default "
                         "Kleinsee). Wird nie erreicht - die Linie wird "
                         "vorher abgeschnitten")
    ap.add_argument("--via", action="append", default=[], metavar="LAT,LON",
                    help="Zwischenpunkt erzwingen, mehrfach erlaubt. Nur "
                         "noetig, wenn die Strassennamen unten nicht R355 "
                         "sagen")
    ap.add_argument("--max-km", type=float, default=112.0,
                    help="Laenge der Einwegdatei in km (Default 112). Etwas "
                         "mehr als die 110 km der Regel, damit der Deckel in "
                         "race_config.json sitzt und nicht in dieser Datei")
    ap.add_argument("--spacing-m", type=float, default=200.0,
                    help="Knotenabstand in m (Default 200). Der "
                         "Hoehenfilter in compile_route glaettet ohnehin "
                         "ueber 1000 m, feiner bringt nichts und macht die "
                         "Valhalla-Abfrage unnoetig gross")
    ap.add_argument("--out", default="day6_unlimited_loop.geojson",
                    help="Zieldatei. Der Name MUSS 'loop' enthalten - "
                         "cache_weather.py erkennt Loops am Namen und wuerde "
                         "sonst das Nachtquartier fuer Tag 7 an die Kueste "
                         "legen")
    ap.add_argument("--force", action="store_true",
                    help="bestehende Datei ueberschreiben")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    lg.basicConfig(level=lg.INFO if args.verbose else lg.INFO,
                   format="%(levelname)-7s %(message)s")

    if "loop" not in args.out:
        raise SystemExit(
            f"--out {args.out!r} enthaelt kein 'loop'. cache_weather.py "
            f"filtert Loopdateien am Namen; ohne das wird das Ende dieser "
            f"Route als Nachtquartier fuer Tag 7 genommen.")
    fp_out = ROOT / args.out
    if fp_out.exists() and not args.force:
        raise SystemExit(f"{fp_out} existiert - --force zum Ueberschreiben. "
                         f"Achtung: der Valhalla-Cache haengt am Hash der "
                         f"geojson-Datei, eine neue Datei heisst eine neue "
                         f"Abfrage in compile_one.py.")

    lat0, lon0, src = start_point(args.start)
    dest = tuple(float(x) for x in args.to.split(","))
    via = [tuple(float(x) for x in v.split(",")) for v in args.via]
    lg.info("Start   %.6f, %.6f  (%s)", lat0, lon0, src)
    lg.info("Ziel    %.6f, %.6f", *dest)

    trip = route_request((lat0, lon0), dest, via).get("trip", {})
    if trip.get("status") not in (0, None):
        raise SystemExit(f"Valhalla: {trip.get('status_message')}")

    shape, names = [], []
    for leg in trip["legs"]:
        pts = decode_polyline(leg["shape"], 6)
        if shape:                       # drop the duplicated joint node
            pts = pts[1:]
        shape.append(pts)
        for m in leg.get("maneuvers", []):
            for nm in m.get("street_names", []) or []:
                if nm not in names:
                    names.append(nm)
    shape = np.vstack(shape)

    lg.info("Valhalla: %d Punkte, %.2f km, %.0f min",
            len(shape), trip["summary"]["length"], trip["summary"]["time"] / 60)
    lg.info("Strassen: %s", ", ".join(names) if names else "(keine Namen)")
    if not any("355" in n for n in names):
        lg.warning("KEIN R355 in den Strassennamen - pruefen, ob die Route "
                   "wirklich Richtung Kleinsee geht (--via setzen)")

    cut, cut_m = cut_at(shape, args.max_km * 1e3)
    if cut_m < args.max_km * 1e3 - 1.0:
        lg.warning("die geroutete Strecke ist nur %.2f km lang, gewuenscht "
                   "waren %.1f km - das Ziel liegt naeher als der Deckel. "
                   "Weiter entferntes --to waehlen, sonst ist die Strasse "
                   "die Grenze und nicht die Regel", cut_m / 1e3, args.max_km)
    nodes, total_m = resample(cut, args.spacing_m)

    lg.info("Datei:   %d Knoten, %.3f km, %.0f m Knotenabstand",
            len(nodes), total_m / 1e3, total_m / max(len(nodes) - 1, 1))
    lg.info("SRTM-Kacheln: %s", ", ".join(srtm_tiles(nodes)))

    # third coordinate REQUIRED: compile_route() writes the SRTM altitudes
    # back into path[:, 2] and would raise IndexError on a 2D LineString.
    # The value itself is thrown away.
    coords = [[round(float(lon), 6), round(float(lat), 6), 0.0]
              for lat, lon in nodes]
    geo = {
        "type": "Feature",
        "properties": {
            "name": "Day 6 Unlimited Loop (one way)",
            "source": "valhalla1.openstreetmap.de/route, resampled",
            "note": ("Einwegstrecke ab Kontrollstopp Springbok Richtung "
                     "Kleinsee. Der 110-km-Deckel der Team Notice steht in "
                     "race_config.json als max_turnaround_m, nicht hier."),
        },
        "geometry": {"type": "LineString", "coordinates": coords},
    }
    with fp_out.open("w", encoding="utf-8") as f:
        json.dump(geo, f)
    lg.info("geschrieben: %s", fp_out)
    print(f"\nweiter mit:\n  python compile_one.py {fp_out.name} "
          f"--fill-speed-gaps --official-km {args.max_km:.0f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
