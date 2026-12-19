"""Load the race configuration and the compiled routes it refers to.

Both live in the private repository (see ser_strategy.paths); this module
only reads them. Moved here from strategy-private/route_geojson/raceconfig.py.
"""

from   datetime import datetime, time
import json
import logging as lg
from   zoneinfo import ZoneInfo

import pandas as pd

from ser_strategy import paths
from ser_strategy.route.compile import (reverse_route, stitch_routes,
                                        truncate_route)


FP_CONFIG = paths.race_config_file()
DIR_COMPILED = paths.compiled_dir()

KM_TOLERANCE = 0.75  # km, allowed deviation from the organiser's figure

# Shortest turnaround worth building. Below this, truncate_route() and the
# stitching produce a route of two or three nodes, and every downstream
# consumer (apply_speed_limit, route_from, the trace) has to cope with a
# degenerate frame for no useful answer.
MIN_TURNAROUND_M = 500.0


with open(FP_CONFIG, 'r', encoding="utf-8") as _file:
    config = json.load(_file)

TZ = ZoneInfo(config["timezone"])


def _load(name: str) -> pd.DataFrame:
    fp = DIR_COMPILED / name
    if not fp.exists():
        raise FileNotFoundError(
            f"{fp} not found - has this route been compiled yet?")
    return pd.read_pickle(fp)


def _check_km(what: str, got_m: float, official_km: float):
    if official_km is None:
        return
    delta = got_m/1000 - official_km
    msg = (f"{what}: compiled {got_m/1000:.2f}km vs official "
           f"{official_km:.1f}km ({delta:+.2f}km)")
    if abs(delta) > KM_TOLERANCE:
        lg.warning(msg)
    else:
        lg.info(msg)


def day_window(day: int) -> tuple[datetime, datetime]:
    """official start and finish time of a competition day, race-local tz"""
    d = config["days"][str(day)]
    date = datetime.strptime(d["date"], "%Y-%m-%d").date()
    out = []
    for key in ("start_time", "finish_time"):
        h, m = (int(x) for x in d[key].split(':'))
        out.append(datetime.combine(date, time(h, m), tzinfo=TZ))
    return tuple(out)


def stage(day: int, which: str) -> pd.DataFrame:
    """compiled route of a stage. which: 'to_control' or 'to_finish'"""
    d = config["days"][str(day)]
    if which not in d["stages"]:
        if d.get("stages_pending"):
            raise KeyError(
                f"day {day} is a blind stage - routes are not published yet. "
                f"Add them to race_config.json once the Golden Envelope "
                f"arrives.")
        raise KeyError(
            f"day {day} has no stage '{which}' "
            f"(available: {sorted(d['stages'])})")
    spec  = d["stages"][which]
    parts = [_load(n) for n in spec["routes"]]
    route = parts[0] if len(parts) == 1 else stitch_routes(*parts)
    _check_km(f"day {day} {which}", route.index[-1], spec.get("official_km"))
    return route


# ------------------------------------------------------------------- loops ----
#
# A loop is an out-and-back on one road: the compiled file is the ONE WAY
# leg, and the driven route is that leg plus itself reversed. Three kinds
# live side by side in race_config.json, and they differ only in where the
# turnaround sits:
#
#   fixed        the whole compiled file            (day 1, 6, 7, 8)
#   short        'turnaround_m', a marked turning place further back (4, 5)
#   variable     'max_turnaround_m' and nothing else: the turnaround is a
#                DECISION, not a datum - the day 6 Unlimited Loop, where the
#                Team Notice caps the outbound leg at 110 km and leaves the
#                rest to the team
#
# Everything below treats the first two as the special case of the third
# with the decision already made, so the strategy code has one shape to
# handle instead of three.

def loop_specs(day: int) -> list:
    """The day's loop entries from race_config.json, unmodified."""
    return list(config["days"][str(day)].get("loops") or [])


def loop_names(day: int) -> list:
    return [s["name"] for s in loop_specs(day)]


def loop_spec(day: int, name: str = None) -> dict:
    """One loop entry by name; the first one if no name is given.

    Named lookup is what lets a day carry two genuinely different options -
    the published 18.2 km loop and the Unlimited Loop on day 6 - without
    the caller having to know the order they happen to sit in the file.
    """
    specs = loop_specs(day)
    if not specs:
        raise KeyError(f"day {day} has no loop configured")
    if name is None:
        return specs[0]
    for s in specs:
        if s["name"] == name:
            return s
    raise KeyError(f"day {day} has no loop named {name!r} "
                   f"(available: {[s['name'] for s in specs]})")


def turnaround_range(day: int, name: str = None) -> tuple[float, float]:
    """(min, max) turnaround in metres for a loop, as the rules allow it.

    The maximum is the smaller of the regulation cap and the compiled
    road - a cap the road cannot reach is not a cap. Both numbers come out
    of the config and the route file, never out of the strategy code:
    the 110 km of the Team Notice are a race rule and belong next to the
    other race rules.
    """
    spec = loop_spec(day, name)
    road_m = float(_load(spec["route"]).index[-1])
    cap = spec.get("max_turnaround_m", spec.get("turnaround_m", road_m))
    return MIN_TURNAROUND_M, min(float(cap), road_m)


def is_variable(day: int, name: str = None) -> bool:
    """True if the turnaround of this loop is chosen, not published."""
    return bool(loop_spec(day, name).get("variable_turnaround"))


def is_exclusive(day: int, name: str = None) -> bool:
    """True if electing this loop rules out the day's other loops.

    Day 6: 'Teams electing the Unlimited Loop will replace the published
    18.2 km loop with the Special Stage.' One or the other, never both,
    and the strategy has to refuse to add them up.
    """
    return bool(loop_spec(day, name).get("exclusive"))


def turnaround_hold(day: int, name: str = None) -> float:
    """Mandatory halt AT the turnaround, in minutes, 0 if there is none.

    Day 6 has five, during which nobody may touch the vehicle. It is not
    the loop stop: that one is served back at the control stop, this one
    happens 110 km away in the veld, and leaving it out of the plan buys
    a turnaround about six kilometres too far out.
    """
    return float(loop_spec(day, name).get("turnaround_hold_min", 0.0))


def loop_variant(day: int, name: str = None,
                 turnaround_m: float = None,
                 back_m: float = None) -> pd.DataFrame:
    """One loop as the route that actually gets driven.

    `turnaround_m` overrides the configured turnaround. Out of range it is
    clamped rather than refused, and the clamp is logged: the caller is
    usually a search that walks towards the limit, and a hard error there
    turns a perfectly good "you can go as far as the rule allows" into a
    traceback.

    `back_m` shortens the RETURN leg, giving a route that ends somewhere
    out on the road instead of back at the control stop. That is the shape
    of a day where the car is loaded onto the trailer before it gets home:
    every kilometre driven still counts, the rest is transported. Default
    (None) is the symmetric out-and-back.
    """
    spec = loop_spec(day, name)
    one_way = _load(spec["route"])
    road_m = float(one_way.index[-1])

    if turnaround_m is None:
        turnaround_m = spec.get("turnaround_m",
                                spec.get("max_turnaround_m", road_m))
    turnaround_m = float(turnaround_m)

    lo, hi = MIN_TURNAROUND_M, min(
        float(spec.get("max_turnaround_m", road_m)), road_m)
    if turnaround_m > hi:
        lg.warning("day %d loop '%s': turnaround %.0f m is past the limit "
                   "%.0f m - clamped", day, spec["name"], turnaround_m, hi)
        turnaround_m = hi
    if turnaround_m < lo:
        lg.warning("day %d loop '%s': turnaround %.0f m is shorter than the "
                   "%.0f m minimum - clamped", day, spec["name"],
                   turnaround_m, lo)
        turnaround_m = lo

    if turnaround_m < road_m:
        one_way = truncate_route(one_way, turnaround_m)

    back = reverse_route(one_way)
    if back_m is not None and back_m < float(back.index[-1]):
        if back_m <= 0.0:
            # Nothing driven back at all: the route ends at the turnaround.
            # reverse_route() already dropped the shared node, so there is
            # simply no return leg to append.
            return one_way
        back = truncate_route(back, float(back_m))

    full = stitch_routes(one_way, back,
                         max_gap=one_way["distance"].max() + 1.0)
    # Only check against the organiser's figure when the turnaround is the
    # configured one. A variable turnaround has no official length to
    # differ from, and warning on every step of a search would bury the
    # warnings that mean something.
    if turnaround_m >= road_m or "turnaround_m" in spec:
        _check_km(f"day {day} loop '{spec['name']}'",
                  full.index[-1], spec.get("official_km"))
    return full


def loops(day: int) -> dict:
    """all loop options of a day as full out-and-back routes, by name.
    Empty if the day's loop has not been published yet - check
    loops_pending() before treating an empty result as 'no loop possible'.

    A variant whose pickle is missing is SKIPPED with a warning instead of
    taking the whole day down. Day 6 carries the published loop and the
    Unlimited Loop side by side; if the Unlimited route has not been
    compiled yet, the published one must still be plannable.
    """
    d = config["days"][str(day)]
    if not d["loops"] and d.get("loops_pending"):
        lg.warning(
            f"day {day} has a loop, but it is not published yet - "
            f"treating it as 0 loop options would understate the day")
    out = {}
    for spec in d["loops"]:
        try:
            out[spec["name"]] = loop_variant(day, spec["name"])
        except FileNotFoundError as e:
            lg.warning(f"day {day} loop '{spec['name']}': {e} - skipped")
    return out


def loops_pending(day: int) -> bool:
    """True if the day has a loop that is not published yet"""
    d = config["days"][str(day)]
    return bool(d.get("loops_pending")) and not d["loops"]


if __name__ == "__main__":
    lg.basicConfig(level=lg.INFO, format="%(levelname)-7s %(message)s")

    for day in sorted(config["days"], key=int):
        d = config["days"][day]
        print(f"\n--- day {day}, {d['date']}, "
              f"{d['start_time']}-{d['finish_time']}")

        total = 0.0
        for which in ("to_control", "to_finish"):
            try:
                route = stage(int(day), which)
            except KeyError as e:
                print(f"  {which:11s} {e}")
                continue
            except FileNotFoundError as e:
                print(f"  {which:11s} MISSING {e}")
                continue
            total += route.index[-1]
            print(f"  {which:11s} {route.index[-1]/1000:7.2f} km, "
                  f"{len(route):5d} nodes")
        if total:
            print(f"  {'stages':11s} {total/1000:7.2f} km mandatory")

        if loops_pending(int(day)):
            print(f"  {'loops':11s} not published yet")
            continue
        try:
            day_loops = loops(int(day))
        except FileNotFoundError as e:
            print(f"  {'loops':11s} MISSING {e}")
            continue
        if not day_loops:
            print(f"  {'loops':11s} none configured")
        for name, route in day_loops.items():
            mark = ""
            if is_variable(int(day), name):
                lo, hi = turnaround_range(int(day), name)
                mark = (f"  variable turnaround {lo/1000:.1f}..{hi/1000:.1f} km"
                        f", hold {turnaround_hold(int(day), name):.0f} min")
            if is_exclusive(int(day), name):
                mark += "  EXCLUSIVE"
            print(f"  {'loop':11s} {route.index[-1]/1000:7.2f} km, "
                  f"{len(route):5d} nodes  '{name}'{mark}")
