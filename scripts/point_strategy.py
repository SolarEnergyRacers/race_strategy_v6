"""Strategy from one point: what can still be driven from here, today.

    python scripts/point_strategy.py                    # asks everything
    python scripts/point_strategy.py --day 1 --part to_control --km 84.2 \
        --soc 62 --time 12:40                           # nothing asked
    python scripts/point_strategy.py --plan 2            # plan mode, 2 loops
    python scripts/point_strategy.py --plan 2 --stop 45:20   # +20 min at km 45
    python scripts/point_strategy.py --plan 2 --flat-panel   # panel not aimed
    python scripts/point_strategy.py --plan 2 --flat-panel --stop 45:40:aus
                                                # ... but aimed at that halt

Three inputs can each come from a measurement or from the keyboard, and the
script asks per input rather than per mode - at a control stop the pack may
be readable while the GPS is not, or the other way round.

    position   GPS from the app, or part + km by hand
    pack       telemetry from the app, or SOC/Wh by hand
    time       now, or a given time

Weather comes from the cache and is never fetched here. A fresh forecast is
a deliberate act (scripts/cache_weather.py) so that the same inputs always
give the same numbers - two people at one control stop must not get two
different answers, and the evening review has to be able to reproduce the
day's plan.
"""

from   datetime import date, datetime, timedelta
import argparse
import logging as lg
import os
import sys

import numpy as np

from ser_strategy.model.battery import capacity_wh
from ser_strategy.model.coeffs import Battery_coeffs, Car_coeffs
from ser_strategy.plan import dayplan
from ser_strategy.plan import inputs
from ser_strategy.plan import report
from ser_strategy.plan.inputs import RACE_TZ

log = lg.getLogger("point_strategy")

DEFAULT_HOST = "localhost:5240"
PART_CHOICES = ("to_control", "loop", "to_finish")

# Which geojson stem belongs to which part, per day. Mirrors
# scripts/cache_weather.py: day 1 is the odd one out because route1..3 are
# intermediate stages of the manual route.
#
# `loop_stem` overrides the loop entry. A day can carry two loops that are
# not the same road at all - day 6 has the published 18.2 km loop and the
# Unlimited Loop on the R355 - and then the weather of one says nothing
# about the other. The stem comes from the route file named in
# race_config.json, so a new variant needs no change here.
def route_stems(day: int, loop_stem: str = None) -> dict:
    if day == 1:
        out = {"to_control": "manual_day1", "loop": "day1_loop",
               "to_finish": "day1_route4"}
    else:
        out = {"to_control": f"day{day}_route1", "loop": f"day{day}_loop",
               "to_finish": f"day{day}_route2"}
    if loop_stem:
        out["loop"] = loop_stem
    return out


# ------------------------------------------------------------------- input ----

# Warnings that are true but say nothing actionable on every single run.
# The climb/descent one names a known, quantified gap (15-45 Wh per stage,
# measured against the Valhalla edge elevations); repeating it before every
# plan only trains people to skip the header.
_MUTED = ("route has no climb/descent columns",)


class _MuteFilter(lg.Filter):
    """Drop known, already-decided warnings."""

    def filter(self, record):
        msg = record.getMessage()
        return not any(m in msg for m in _MUTED)


class _OnceFilter(lg.Filter):
    """Let each distinct log message through once.

    total_Ws_for_lap() warns per call, and one options table calls it a few
    dozen times. Ten identical warnings do not carry ten times the
    information - they bury the one line that matters.
    """

    def __init__(self):
        super().__init__()
        self._seen = set()

    def filter(self, record):
        key = (record.name, record.levelno, record.getMessage()[:120])
        if key in self._seen:
            return False
        self._seen.add(key)
        return True


def ask(prompt: str, choices: dict, default: str = None) -> str:
    """Small numbered menu. Keeps the interactive path honest: every option
    is spelled out, so nobody has to remember flag names in a hurry."""
    keys = list(choices)
    print(f"\n{prompt}")
    for i, k in enumerate(keys, 1):
        mark = " (Enter)" if k == default else ""
        print(f"  {i}) {choices[k]}{mark}")
    while True:
        raw = input("> ").strip()
        if not raw and default:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        if raw in keys:
            return raw
        print(f"bitte 1..{len(keys)}")


def ask_float(prompt: str, lo: float = None, hi: float = None) -> float:
    while True:
        raw = input(f"{prompt} > ").strip().replace(",", ".")
        try:
            v = float(raw)
        except ValueError:
            print("bitte eine Zahl")
            continue
        if lo is not None and v < lo or hi is not None and v > hi:
            print(f"bitte zwischen {lo} und {hi}")
            continue
        return v


def resolve_day(args, rc) -> int:
    if args.day:
        return args.day
    today = date.today()
    for k in sorted(rc.config["days"], key=int):
        if rc.config["days"][k]["date"] == today.isoformat():
            return int(k)
    log.warning("%s is not a race day - assuming day 1. Use --day to "
                "override.", today)
    return 1


def resolve_position(args, rc, day: int, routes: dict, state_notes: list):
    """Which part, and how far into it.

    On a loop the projection is ambiguous by construction: an out-and-back
    route passes every place twice. project_onto_route() can resolve that
    with `after` or `heading`, but a wrong guess shifts the mandatory
    remaining distance and with it the whole plan - so the leg is asked, not
    inferred, and the consequence is echoed back for checking.
    """
    part = args.part
    if part is None:
        part = ask("Wo befindet sich das Auto?", {
            "to_control": "noch vor dem Kontrollstopp",
            "loop":       "auf einem Loop",
            "to_finish":  "nach dem Kontrollstopp, auf dem Weg zum Ziel",
        }, default="to_control")
    if part not in routes:
        raise SystemExit(f"Tag {day} hat keinen Streckenteil "
                         f"'{part}' (vorhanden: {sorted(routes)})")

    route = routes[part]
    part_km = float(route.index[-1]) / 1e3

    loop_leg, loop_done = None, args.loops_done
    if part == "loop":
        if args.leg:
            loop_leg = args.leg
        else:
            loop_leg = ask("Hin- oder Rueckweg des laufenden Loops?",
                           {"out": "Hinweg", "back": "Rueckweg"})
        if loop_done is None:
            loop_done = int(ask_float("Wie viele Loops sind fertig", 0, 20))

    # --- how far in
    source, cross = "Handeingabe", None
    if args.km is not None:
        km = args.km
    elif args.at:
        lat, lon = (float(x) for x in args.at.split(","))
        km, cross = _project(route, part, loop_leg, lat, lon)
        source = f"Handeingabe {lat:.5f},{lon:.5f}"
    else:
        how = ask("Position bestimmen?", {
            "gps":  f"GPS von der App holen ({args.host})",
            "km":   "Kilometer im Streckenteil von Hand",
            "coord": "Koordinaten von Hand",
        }, default="km")
        if how == "gps":
            fix = inputs.fetch_gps(args.host)
            km, cross = _project(route, part, loop_leg, fix["lat"], fix["lon"])
            source = f"GPS {fix['lat']:.5f},{fix['lon']:.5f}"
            if fix.get("speed_kmh") is not None:
                source += f", {fix['speed_kmh']:.0f} km/h"
        elif how == "coord":
            lat = ask_float("Breite (Grad)", -90, 90)
            lon = ask_float("Laenge (Grad)", -180, 180)
            km, cross = _project(route, part, loop_leg, lat, lon)
            source = f"Handeingabe {lat:.5f},{lon:.5f}"
        else:
            km = ask_float(f"km im Teil '{part}' (0..{part_km:.1f})",
                           0, part_km)

    if cross is not None and cross > 500:
        state_notes.append(
            f"Position liegt {cross:.0f} m neben der Route - falscher "
            f"Streckenteil oder falscher Loop-Durchgang?")
    if km >= part_km - 0.05:
        raise SystemExit(
            f"km {km:.2f} liegt am Ende von '{part}' ({part_km:.2f} km) - "
            f"wahrscheinlich ist der naechste Streckenteil gemeint")

    return part, km, part_km, loop_leg, (loop_done or 0), source, cross


def _project(route, part: str, loop_leg: str, lat: float, lon: float):
    """Project a coordinate onto a part, resolving the loop ambiguity."""
    rc_mod = inputs.load_raceconfig()
    from compile_route import project_onto_route          # noqa: E402

    after = None
    if part == "loop" and loop_leg == "back":
        # the return leg is the second half of the stitched out-and-back
        after = float(route.index[-1]) / 2.0
    d, cross = project_onto_route(route, lat, lon, after=after)
    return d / 1e3, cross


def resolve_pack(args, batt) -> inputs.PackState:
    if args.soc is not None:
        return inputs.pack_state_manual(batt, soc_percent=args.soc)
    if args.wh is not None:
        return inputs.pack_state_manual(batt, wh=args.wh)
    if args.full:
        return inputs.pack_state_full(batt)

    how = ask("Batteriezustand?", {
        "api":  f"aus der Telemetrie holen ({args.host})",
        "soc":  "SOC in Prozent von Hand",
        "wh":   "verbleibende Wh von Hand",
        "full": "Pack voll (Tag-1-Start)",
    }, default="api")
    if how == "api":
        reading = inputs.fetch_pack_reading(args.host)
        settled = ask("Stand der Pack in Ruhe (Motor aus, kein Laden)?",
                      {"no": "nein - Wert nur als Plausibilitaetspruefung",
                       "yes": "ja, mehrere Minuten Ruhe - als Anker nutzen"},
                      default="no") == "yes"
        return inputs.pack_state_from_reading(batt, reading, settled=settled)
    if how == "soc":
        return inputs.pack_state_manual(
            batt, soc_percent=ask_float("SOC in Prozent", 0, 100))
    if how == "wh":
        return inputs.pack_state_manual(batt, wh=ask_float("Wh", 0, 4000))
    return inputs.pack_state_full(batt)


def resolve_start_time(args, day_date: date) -> datetime:
    spec = args.time
    if spec is None:
        spec = {"now": "now", "manual": None}[ask(
            "Startzeitpunkt der Rechnung?",
            {"now": "jetzt", "manual": "Uhrzeit eingeben"}, default="now")]
        if spec is None:
            raw = input("Uhrzeit HH:MM (SAST) > ").strip()
            spec = raw
    t = inputs.resolve_time(spec)
    if spec not in (None, "now", "jetzt") and len(str(spec)) <= 5:
        t = inputs.attach_date(t, day_date)
    return t


# ------------------------------------------------------------------- loader ----

class LoopChoice:
    """Which loop is being planned, and how to build it for a turnaround.

    Exists because a variable turnaround makes the loop route a FUNCTION of
    the decision instead of a fixed input. `build(km)` hands back the
    out-and-back for a given turnaround, so the search in dayplan can walk
    over distances without knowing anything about race_config.json.
    """

    def __init__(self, rc, day: int, name: str = None, route_dir=None):
        if not hasattr(rc, "loop_spec"):
            raise SystemExit(
                "raceconfig.py in strategy-private ist zu alt: es kennt "
                "loop_spec()/loop_variant() noch nicht. Beide Repos "
                "zusammen aktualisieren - die Loopauswahl und die freie "
                "Wende stecken dort.")
        self.rc, self.day = rc, day
        self.spec = rc.loop_spec(day, name)
        self.name = self.spec["name"]
        self.stem = str(self.spec["route"]).replace(".geojson.pkl", "")
        self.route_dir = route_dir
        self.variable = bool(rc.is_variable(day, self.name))
        self.exclusive = bool(rc.is_exclusive(day, self.name))
        self.hold_min = float(rc.turnaround_hold(day, self.name))
        self.lo_km, self.hi_km = (x / 1e3
                                  for x in rc.turnaround_range(day, self.name))

    @property
    def rules(self) -> "dayplan.LoopRules":
        return dayplan.LoopRules(hold_min=self.hold_min)

    def build2(self, turnaround_km: float, back_km: float):
        """The driven route when only part of the way back is driven.

        `back_km == turnaround_km` is the ordinary out-and-back; less means
        the car is loaded onto the trailer that far back down the road.
        """
        return self.rc.loop_variant(self.day, self.name, turnaround_km * 1e3,
                                    back_km * 1e3)

    def build(self, turnaround_km: float = None):
        """The driven out-and-back route for this turnaround."""
        m = None if turnaround_km is None else turnaround_km * 1e3
        route = self.rc.loop_variant(self.day, self.name, m)
        # road_class comes from the cached Valhalla answer for the FULL
        # one-way file, and the mapping is point-for-point. A truncated
        # variant has fewer nodes, so the mapping no longer fits and
        # attach_roadinfo() would warn on every step of a search. The
        # column is display-only (the assumed speed limit in the plots),
        # so it is simply left out there.
        full = m is None or m >= self.hi_km * 1e3 - 1.0
        if full and self.route_dir is not None:
            fp = self.route_dir / f"{self.stem}.geojson"
            if fp.is_file():
                return inputs.attach_roadinfo(route, fp, mirror_tail=True)
        return route


def load_routes(day: int, loop_name: str = None):
    """Compiled routes of a day - no weather, no network, no cache.

    Returns (raceconfig, routes, LoopChoice|None).
    """
    rc = inputs.load_raceconfig()
    routes = {}
    for which in ("to_control", "to_finish"):
        try:
            routes[which] = rc.stage(day, which)
        except (KeyError, FileNotFoundError) as e:
            log.info("Tag %d ohne '%s': %s", day, which, e)

    # road_class and the roundabout positions come from the cached Valhalla
    # answers, not from a compiled column - see attach_roadinfo(). The parts
    # have to be listed in the order raceconfig stitches them, otherwise the
    # mapping is shifted.
    route_dir = inputs.find_route_dir()

    def geos_for(which):
        spec = rc.config["days"][str(day)]["stages"].get(which)
        if not spec:
            return []
        out = []
        for n in spec["routes"]:
            g = route_dir / n.replace(".geojson.pkl", ".geojson")
            if not g.is_file():
                return []
            out.append(g)
        return out

    for which in list(routes):
        g = geos_for(which)
        if g:
            routes[which] = inputs.attach_roadinfo(routes[which], g)

    choice = None
    if rc.loops_pending(day):
        log.warning("Tag %d: Loop noch nicht veroeffentlicht - 0 Loops ist "
                    "hier keine Aussage ueber den Tag", day)
    else:
        names = rc.loop_names(day)
        if loop_name is None and len(names) > 1:
            # Until now the first variant was taken silently. On day 4 and 5
            # that is the long loop, which is at least a defensible default;
            # on day 6 the two variants are 18.2 km and up to 220 km, and
            # picking one without saying so would be a lie by omission.
            log.warning("Tag %d hat mehrere Loops %s - ohne --loop wird %r "
                        "genommen", day, names, names[0])
        try:
            choice = LoopChoice(rc, day, loop_name, route_dir)
            routes["loop"] = choice.build()
        except KeyError as e:
            raise SystemExit(str(e))
        except FileNotFoundError as e:
            log.warning("Tag %d: Loop-Route fehlt: %s", day, e)
            choice = None
    return rc, routes, choice


def parts_needed(part: str) -> tuple:
    """Which route parts still lie ahead, given where the car is.

    Loading weather for a stage already driven would be wasted work - and
    worse, under cache-only it turns a perfectly answerable question into a
    cache miss. Standing at km 20 of the run to the finish must not fail
    because nobody cached this morning's stage.
    """
    return {
        "to_control": ("to_control", "loop", "to_finish"),
        "loop":       ("loop", "to_finish"),
        "to_finish":  ("to_finish",),
    }[part]


def _morning_tracked(args) -> bool:
    """Is the panel aimed in tomorrow's morning window?

    --flat-panel is a statement about the CAR, so by default it covers the
    overnight stop as well. Deliberately the conservative direction: an
    overstated `offered` LOWERS wh_max_arrival and would advise arriving
    emptier than the morning can refill. --aim-morning takes it back for
    the case where the panel can be propped up by hand overnight, which is
    a different job from aiming it in a five-minute loop break.
    """
    return (not args.flat_panel) or args.aim_morning


def overnight_point(routes: dict):
    """Where the car spends the night: the last node of the day's route.

    Same place as the NEXT day's first route point, but known a day
    earlier - which is the whole reason to take it from here. On a blind
    stage the next day's route does not exist yet, and deriving the
    overnight stop from it made the morning window disappear exactly on
    the days where it is hardest to plan.
    """
    for which in ("to_finish", "to_control"):
        if which in routes:
            last = routes[which].iloc[-1]
            return float(last["latitude"]), float(last["longitude"])
    return None


def load_morning(day: int, rc, routes: dict, spacing_km: float, car, batt,
                 wh_end, tracked: bool = True):
    """The next morning's charge window at the overnight stop.

    Location from TODAY's route end; weather for TOMORROW's date at that
    point. Falls back to the next day's first route point where the point
    entry has not been cached, so older caches keep working.

    Returns (MorningCharge | None, note). Never raises: no morning window
    is "cannot say", not "the plan is wrong". But it says WHY - a window
    that vanishes without a word is the same failure mode as a weather
    cache that silently refuses to refresh.
    """
    from ser_strategy.plan import dayplan

    nxt = day + 1
    if str(nxt) not in rc.config["days"]:
        return None, f"Tag {day} ist der letzte Renntag"
    nxt_date = date.fromisoformat(rc.config["days"][str(nxt)]["date"])
    t_start_next, _ = rc.day_window(nxt)
    release = t_start_next.replace(hour=6, minute=0, second=0, microsecond=0)
    if release >= t_start_next:
        return None, (f"Tag {nxt} startet um "
                      f"{t_start_next.strftime('%H:%M')}, kein Fenster davor")

    here = overnight_point(routes)
    weather, why = None, ""
    if here is not None:
        try:
            weather = inputs.load_point_weather(here[0], here[1],
                                                nxt_date).weather
        except SystemExit:
            why = (f"Nachtquartier {here[0]:.4f},{here[1]:.4f} fuer "
                   f"{nxt_date} nicht im Cache "
                   f"(python scripts/cache_weather.py {day})")
        except Exception as e:
            # Anything else - a stale environment.py without
            # fetch_weather_at_point, a corrupt cache entry - must not take
            # the plan down with it. The morning window is extra
            # information; without it the day is still planned.
            why = (f"Nachtquartier nicht auswertbar "
                   f"({type(e).__name__}: {str(e)[:70]})")

    if weather is None:
        # older caches: take the next day's first route point instead
        try:
            _, nxt_routes, _ = load_routes(nxt)
            if "to_control" not in nxt_routes:
                return None, (why or f"Tag {nxt}: Route noch nicht "
                                     f"veroeffentlicht")
            w = load_weathers(nxt, nxt_date, ("to_control",), spacing_km)
            if "to_control" not in w:
                return None, why or f"Tag {nxt}: kein Wetter im Cache"
            weather = w["to_control"].weather
            first = nxt_routes["to_control"].iloc[0]
            here = (float(first["latitude"]), float(first["longitude"]))
        except SystemExit as e:
            return None, why or str(e).splitlines()[0]
        except Exception as e:
            return None, why or f"{type(e).__name__}: {str(e)[:70]}"

    try:
        return dayplan.morning_charge(weather, here[0], here[1], release,
                                      t_start_next, car, batt, wh_end,
                                      tracked=tracked), why
    except Exception as e:
        return None, f"nicht berechenbar ({type(e).__name__}: {str(e)[:70]})"


def load_weathers(day: int, day_date, which: tuple, spacing_km: float,
                  loop_stem: str = None):
    """Cached weather for the named route parts. Cache-only, see inputs."""
    route_dir = inputs.find_route_dir()
    stems = route_stems(day, loop_stem)
    out = {}
    for w in which:
        fp = route_dir / f"{stems[w]}.geojson"
        if not fp.is_file():
            log.info("keine Routendatei %s - Teil '%s' wird uebersprungen",
                     fp.name, w)
            continue
        out[w] = inputs.load_weather(fp, day_date, spacing_km=spacing_km,
                                     hint=f"--day {day}")
    return out


# --------------------------------------------------------------------- main ----

_AIM_WORDS  = {"aus", "ausgerichtet", "ausrichten", "aim", "aimed",
               "tracked", "track", "gti"}
_FLAT_WORDS = {"flach", "flat", "eben", "ghi", "none", "nein"}


def _parse_panel_mode(word: str, what: str):
    """PANEL field of --stop / --sweep-stop -> (aim, tracked_min).

    Three answers, not two: aim, flat, or a number of minutes. The number
    is there because a long charging halt is often only half supervised -
    the panel gets aimed while the crew is out anyway and goes flat again
    before the restart, and rounding that to "the whole halt" overstates a
    45-minute stop by more than the stop is worth.

    Returns (None, None) for an empty field, meaning: follow the day.
    """
    w = (word or "").strip().lower()
    if not w:
        return None, None
    if w in _AIM_WORDS:
        return True, None
    if w in _FLAT_WORDS:
        return False, None
    try:
        minutes = float(w)
    except ValueError:
        raise SystemExit(
            f"{what}: PANEL erwartet 'aus', 'flach' oder Minuten, "
            f"bekommen {word!r}")
    if minutes < 0:
        raise SystemExit(f"{what}: PANEL-Minuten duerfen nicht negativ sein")
    # 0 aimed minutes is flat, and saying it that way keeps the plan's leg
    # name honest instead of printing "(0 min ausgerichtet)"
    if minutes == 0:
        return False, None
    return True, minutes


def _env_flat_panel() -> bool:
    """Default for --flat-panel from SSC_FLAT_PANEL.

    A blocked panel is a state of the car that lasts days, not a per-run
    choice, and a flag that has to be remembered on every one of a dozen
    runs a day will be forgotten on the run that matters. Safe to have as
    an environment default only because the header PRINTS the panel state:
    the premise is visible in the output either way, so nobody can end up
    reading a flat-panel plan as a tracked one.
    """
    return os.environ.get("SSC_FLAT_PANEL", "").strip().lower() in (
        "1", "true", "yes", "ja", "on")


def _hm_min(td) -> str:
    """'1:05 h' for a timedelta, for one line of prose."""
    if td is None:
        return "0 min"
    m = int(round(td.total_seconds() / 60))
    return f"{m} min" if m < 60 else f"{m//60}:{m%60:02d} h"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--day", type=int, help="Renntag 1..8 (Default: heute)")
    p.add_argument("--host", default=DEFAULT_HOST,
                   help=f"live_monitoring host:port (Default {DEFAULT_HOST})")

    g = p.add_argument_group("Position")
    g.add_argument("--part", choices=PART_CHOICES)
    g.add_argument("--km", type=float, help="km im Streckenteil")
    g.add_argument("--at", help="'lat,lon' statt km")
    g.add_argument("--leg", choices=("out", "back"),
                   help="Hin- oder Rueckweg, nur fuer --part loop")
    g.add_argument("--loops-done", type=int, dest="loops_done",
                   help="bereits gefahrene Loops")

    g = p.add_argument_group("Batterie")
    g.add_argument("--soc", type=float, help="SOC in Prozent")
    g.add_argument("--wh", type=float, help="verbleibende Wh")
    g.add_argument("--full", action="store_true", help="Pack voll")

    g = p.add_argument_group("Zeit")
    g.add_argument("--time", help="'now', 'HH:MM' oder ISO-Zeitstempel")

    g = p.add_argument_group("Panel")
    # BooleanOptionalAction adds --no-flat-panel by itself, so that a
    # SSC_FLAT_PANEL default can be taken back for a single run
    g.add_argument("--flat-panel",
                   action=argparse.BooleanOptionalAction,
                   default=_env_flat_panel(), dest="flat_panel",
                   help="das Panel wird NICHT ausgerichtet und bleibt flach "
                        "liegen (mechanisch blockiert). Gilt fuer jeden Halt "
                        "- Kontrollstopp, Loopstopps, --stop, Restzeit vor "
                        "der Ziellinie - und fuer das Morgenfenster. Die "
                        "Standzeiten bleiben gleich lang, sie laden nur mit "
                        "GHI statt mit nachgefuehrtem GTI. Dauerhaft ueber "
                        "SSC_FLAT_PANEL=1 setzbar, einzelner Lauf dann mit "
                        "--no-flat-panel zurueck")
    g.add_argument("--aim-morning", action="store_true", dest="aim_morning",
                   help="nur mit --flat-panel: im Morgenfenster am "
                        "Nachtquartier wird das Panel doch ausgerichtet "
                        "(z. B. von Hand aufgebockt). Tagsueber bleibt es "
                        "flach")

    g = p.add_argument_group("Loop")
    g.add_argument("--loop", metavar="NAME",
                   help="welcher Loop des Tages. Tag 6 hat 'loop' (die "
                        "veroeffentlichten 18.2 km) und 'unlimited' (die "
                        "Special Stage auf der R355, bis 110 km hinaus). "
                        "Ohne Angabe der erste Eintrag, mit Warnung wenn es "
                        "mehrere gibt")
    g.add_argument("--turnaround-km", type=float, dest="turnaround_km",
                   metavar="KM",
                   help="nur fuer einen Loop mit freier Wende: so weit "
                        "hinausfahren und dort wenden. Ohne diese Angabe "
                        "sucht das Skript die weiteste machbare Wende und "
                        "zeigt die Tabelle darunter")
    g.add_argument("--trailer", action="store_true",
                   help="auch Plaene pruefen, bei denen der Rueckweg nur "
                        "teilweise gefahren und der Rest getrailert wird. "
                        "Nach 2.32.6 wird bis zur Ziellinie getrailert und "
                        "erst innerhalb 500 m abgeladen; das Sternchen nach "
                        "3.2.8 ist ohnehin gesetzt, also zaehlt jeder "
                        "gefahrene Kilometer")
    g.add_argument("--back-km", type=float, dest="back_km", metavar="KM",
                   help="zusammen mit --turnaround-km: so viele km vom "
                        "Rueckweg selbst fahren, den Rest trailern")
    g.add_argument("--trailer-kmh", type=float, default=70.0,
                   dest="trailer_kmh", metavar="KMH",
                   help="Schnitt des Haengers auf der R355 (Default 70). "
                        "Die eine Zahl, die noch nicht gemessen ist - sie "
                        "steht in jeder Ausgabe, die davon abhaengt")
    g.add_argument("--trailer-load-min", type=float, default=15.0,
                   dest="trailer_load", metavar="MIN",
                   help="Verladen des Fahrzeugs in Minuten (Default 15)")
    g.add_argument("--trailer-unload-min", type=float, default=10.0,
                   dest="trailer_unload", metavar="MIN",
                   help="Abladen am Ziel in Minuten (Default 10)")
    g.add_argument("--turnaround-steps", type=int, default=6,
                   dest="turnaround_steps", metavar="N",
                   help="wie viele Stuetzstellen die Wendetabelle zeigt "
                        "(Default 6). Die Tabelle ist die eigentliche "
                        "Ausgabe - entschieden wird unterwegs, nicht hier")

    g = p.add_argument_group("Modus")
    g.add_argument("--arrive-early", type=float, default=0.0,
                   dest="arrive_early", metavar="MIN",
                   help="so viele Minuten vor der Deadline ankommen. Beim "
                        "Unlimited Loop dringend zu empfehlen: die Wende ist "
                        "nicht rueckgaengig zu machen, und 10 Minuten Puffer "
                        "sind rund 12 km Wendedistanz")
    g.add_argument("--plan", type=int, metavar="N",
                   help="Fahrplan fuer N verbleibende Loops statt der "
                        "Optionstabelle")
    g.add_argument("--stop", action="append", default=[],
                   metavar="KM:MIN[:PANEL]",
                   help="Standladen: km ab hier und Dauer in Minuten, "
                        "mehrfach erlaubt. Negative km zaehlen vom Ziel "
                        "zurueck, dann mit Gleichheitszeichen schreiben: "
                        "--stop=-5:30 sind 30 min ab 5 km vor dem Ziel "
                        "(ohne = haelt argparse das Minus fuer eine Option). "
                        "PANEL ist optional und gilt nur fuer diesen Halt: "
                        "'aus' bzw. 'ausgerichtet' richtet aus (auch mit "
                        "--flat-panel), 'flach' laesst flach (auch ohne), "
                        "eine Zahl richtet so viele Minuten des Halts aus. "
                        "Ohne Angabe gilt die Einstellung des Tages")
    g.add_argument("--driver-change", action="append", default=[],
                   dest="driver_change", metavar="KM|@HH:MM",
                   help="Fahrerwechsel erzwingen, bei km oder zu einer "
                        "Uhrzeit (@14:30). Mehrfach erlaubt")
    g.add_argument("--no-auto-driver-change", action="store_true",
                   dest="no_auto_dc",
                   help="die automatischen Wechsel alle 2 h weglassen")
    g.add_argument("--sweep-stop", dest="sweep_stop",
                   metavar="KM[:PANEL]",
                   help="Standladen an dieser Stelle in 15-min-Schritten "
                        "durchrechnen und die Ausbeute vergleichen. "
                        "Negative km zaehlen vom Ziel zurueck, dann mit "
                        "Gleichheitszeichen: --sweep-stop=-1. PANEL wie bei "
                        "--stop, also z. B. --sweep-stop=-1:aus, um auf "
                        "einem flachen Tag die ausgerichtete Variante zu "
                        "pruefen")
    g.add_argument("--n-max", type=int, default=10, dest="n_max",
                   help="wie viele Loop-Zahlen die Optionstabelle "
                        "durchrechnet. Sie bricht ohnehin eine Zeile nach "
                        "der ersten nicht machbaren ab, der Wert greift also "
                        "nur, wenn alle machbar sind")
    g.add_argument("--plot", action="store_true",
                   help="beide Anzeigen in einem Fenster oeffnen (zoomen, "
                        "verschieben, speichern). Ohne --plan wird die beste "
                        "machbare Option geplottet")
    g.add_argument("--plot-png", nargs="?", const="strategie",
                   metavar="PREFIX", dest="plot_png",
                   help="Anzeigen zusaetzlich als PNG schreiben")
    g.add_argument("--no-save", action="store_true", dest="no_save",
                   help="keine Plandateien schreiben. Sonst landet jede "
                        "machbare Option als Datei in plans/, wo "
                        "live_strategy.py sie zur Auswahl anbietet")
    g.add_argument("--plans-dir", dest="plans_dir", metavar="DIR",
                   help="Zielordner der Plandateien (Default: "
                        "data_analysis/plans, oder $SSC_PLANS_DIR)")
    g.add_argument("--spacing-km", type=float, default=5.0,
                   dest="spacing_km",
                   help="muss dem Wert in cache_weather.py entsprechen, "
                        "sonst Cache-Miss")
    g.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    lg.basicConfig(level=lg.INFO if args.verbose else lg.WARNING,
                   format="%(levelname)-7s %(message)s")
    for h in lg.getLogger().handlers:
        h.addFilter(_OnceFilter())
        h.addFilter(_MuteFilter())

    car, batt = Car_coeffs(), Battery_coeffs()
    rc = inputs.load_raceconfig()
    day = resolve_day(args, rc)
    day_date = date.fromisoformat(rc.config["days"][str(day)]["date"])
    t_start, t_deadline = rc.day_window(day)

    rc, routes, loop = load_routes(day, args.loop)
    if not routes:
        raise SystemExit(f"Tag {day}: keine Route verfuegbar - Blind Stage "
                         f"noch nicht veroeffentlicht?")

    notes = []
    # position first, weather second: only the parts still ahead need
    # weather, and asking for the rest would fail on a cache miss for a
    # stage that has already been driven
    part, km, part_km, leg, loops_done, pos_src, cross = resolve_position(
        args, rc, day, routes, notes)

    which = tuple(w for w in parts_needed(part) if w in routes)
    weathers = load_weathers(day, day_date, which, args.spacing_km,
                             loop_stem=(loop.stem if loop else None))
    parts = {w: (routes[w], weathers[w].weather) for w in which
             if w in weathers}
    if part not in parts:
        raise SystemExit(
            f"Tag {day}: fuer '{part}' fehlt Route oder Wetter - "
            f"vorhanden: {sorted(parts)}")

    pack = resolve_pack(args, batt)
    t_now = resolve_start_time(args, day_date)

    if t_now >= t_deadline:
        raise SystemExit(f"{t_now:%H:%M} liegt nach der Deadline "
                         f"{t_deadline:%H:%M} - nichts mehr zu planen")
    if t_now < t_start:
        notes.append(f"Startzeit {t_now:%H:%M} liegt vor dem offiziellen "
                     f"Start {t_start:%H:%M}")

    state = inputs.PointState(
        day=day, day_date=day_date, t_now=t_now, t_deadline=t_deadline,
        part=part, km_in_part=km, part_km=part_km, pack=pack,
        loop_leg=leg, loop_done=loops_done, position_source=pos_src,
        cross_track_m=cross, notes=notes)

    # --stop KM:MIN[:PANEL], where a negative KM counts back from the end
    # of the day. Split from the LEFT after peeling the optional PANEL off
    # the right: "-5:30" has the minus in front of the km, and "-5:30:aus"
    # must not turn into km "-5" / min "30:aus".
    extra_stops = []
    for s in args.stop:
        f = s.split(":")
        if len(f) not in (2, 3):
            raise SystemExit(f"--stop erwartet KM:MIN[:PANEL], "
                             f"bekommen {s!r}")
        try:
            km, minutes = float(f[0]), float(f[1])
        except ValueError:
            raise SystemExit(f"--stop erwartet KM:MIN[:PANEL], "
                             f"bekommen {s!r}")
        aim, tracked_min = _parse_panel_mode(
            f[2] if len(f) == 3 else "", f"--stop {s!r}")
        if tracked_min is not None and tracked_min > minutes:
            log.warning("--stop %s: %.0f ausgerichtete Minuten sind mehr "
                        "als der Halt lang ist - auf %.0f gekuerzt",
                        s, tracked_min, minutes)
        extra_stops.append(dayplan.StopSpec(km=km, minutes=minutes,
                                            aim=aim,
                                            tracked_min=tracked_min))

    forced_dc = []
    for s in args.driver_change:
        try:
            if s.startswith("@"):
                tt = inputs.attach_date(inputs.resolve_time(s[1:]), day_date)
                forced_dc.append(dayplan.StopSpec(
                    at_time=tt,
                    minutes=dayplan.DRIVER_CHANGE.total_seconds() / 60,
                    label=dayplan.DRIVER_CHANGE_LABEL, tracked_min=0.0))
            else:
                forced_dc.append(dayplan.StopSpec(
                    km=float(s),
                    minutes=dayplan.DRIVER_CHANGE.total_seconds() / 60,
                    label=dayplan.DRIVER_CHANGE_LABEL, tracked_min=0.0))
        except ValueError:
            raise SystemExit(f"--driver-change erwartet km oder @HH:MM, "
                             f"bekommen {s!r}")

    # --sweep-stop KM[:PANEL]. Parsed here and not by argparse's type=,
    # because the km has to stay a float for report.sweep_text() while the
    # panel choice goes to a different place entirely.
    sweep_km, sweep_aim = None, None
    if args.sweep_stop is not None:
        f = str(args.sweep_stop).split(":")
        if len(f) not in (1, 2):
            raise SystemExit(f"--sweep-stop erwartet KM[:PANEL], bekommen "
                             f"{args.sweep_stop!r}")
        try:
            sweep_km = float(f[0])
        except ValueError:
            raise SystemExit(f"--sweep-stop erwartet KM[:PANEL], bekommen "
                             f"{args.sweep_stop!r}")
        sweep_aim, sweep_tracked = _parse_panel_mode(
            f[1] if len(f) == 2 else "", "--sweep-stop")
        if sweep_tracked is not None:
            # A fixed number of aimed minutes against a varying halt length
            # is two knobs fighting: at 15 min of halt it would be the whole
            # thing, at 120 an eighth, and the curve would say nothing about
            # either. Refuse rather than silently pick one reading.
            raise SystemExit("--sweep-stop: PANEL als Minutenzahl ergibt "
                             "hier keinen Sinn, weil die Haltedauer selbst "
                             "variiert wird - 'aus' oder 'flach' nehmen")

    if args.aim_morning and not args.flat_panel:
        log.warning("--aim-morning ohne --flat-panel ist ohne Wirkung - "
                    "das Morgenfenster wird ohnehin ausgerichtet gerechnet")

    # one dict for every evaluate()/options()/sweep_stop() call below, so a
    # flag cannot reach the options table but miss the plan mode
    ev = dict(extra_stops=extra_stops, driver_changes=forced_dc,
              auto_driver_change=not args.no_auto_dc,
              panel_flat=args.flat_panel,
              arrive_early=timedelta(minutes=args.arrive_early),
              loop_rules=(loop.rules if loop else None))

    if loop is not None and loop.exclusive and args.plan not in (None, 0, 1):
        log.warning("Loop %r ersetzt die anderen Loops des Tages und ist als "
                    "EIN Hin und Zurueck beschrieben - --plan %d rechnet "
                    "mehrere davon", loop.name, args.plan)
    if args.back_km is not None and args.turnaround_km is None:
        raise SystemExit("--back-km braucht --turnaround-km: wie weit selbst "
                         "zurueckgefahren wird, haengt daran, wie weit "
                         "hinausgefahren wurde")
    if args.turnaround_km is not None and (loop is None or not loop.variable):
        raise SystemExit(
            "--turnaround-km gilt nur fuer einen Loop mit freier Wende. "
            + (f"Loop {loop.name!r} hat eine feste Wende."
               if loop else "Dieser Tag hat keinen Loop."))

    print()
    print(f"=== Tag {day}, {day_date:%d.%m.%Y}, Fenster "
          f"{t_start:%H:%M}-{t_deadline:%H:%M} SAST ===")
    print(report.header(state, weathers, panel_flat=args.flat_panel,
                        aim_morning=args.aim_morning))

    plotted = None
    to_save = []        # (DayOption, mode) pairs written as plan files

    if args.sweep_stop is not None:
        # which loop count to sweep at: the one asked for, otherwise the
        # best feasible one - sweeping a count that cannot be driven
        # anyway would only produce a column of "nicht machbar"
        n = args.plan
        if n is None:
            feas = [o for o in dayplan.options(state, parts, car, batt,
                                               n_max=args.n_max, **ev)
                    if o.feasible]
            if not feas:
                raise SystemExit("keine machbare Option - nichts zu sweepen")
            n = feas[-1].n_loops
            print(f"\nkeine --plan angegeben, gesweept wird die beste "
                  f"machbare Option: {n} Loop(s)")
        rows = dayplan.sweep_stop(state, parts, n, car, batt,
                                  sweep_km, aim=sweep_aim, **ev)
        ceiling = None
        first_ok = next((o for _, o in rows if o.feasible), None)
        if first_ok is not None:
            mc, _ = load_morning(day, rc, routes, args.spacing_km, car,
                                 batt, first_ok.end_wh,
                                 tracked=_morning_tracked(args))
            if mc is not None:
                ceiling = mc.wh_max_arrival
        print(report.sweep_text(rows, batt, sweep_km, ceiling,
                                aim=sweep_aim,
                                panel_flat=args.flat_panel))
        return 0

    if part == "to_finish" and args.plan is None:
        # the loops are driven at the control stop; past it the only
        # remaining question is how to pace the run to the finish. An
        # options table would print the same row n+1 times.
        print("\nLoops sind nach dem Kontrollstopp nicht mehr moeglich - "
              "es bleibt der Weg zum Ziel.")
        opt = dayplan.evaluate(state, parts, 0, car, batt, **ev)
        print(report.plan_text(opt, state))
        plotted = opt
        to_save = [(opt, "plan")]
    elif loop is not None and loop.variable:
        # A loop whose turnaround is chosen, not published: the day 6
        # Unlimited Loop. "How many loops" has no answer here - the question
        # is how far out, and it is a continuum.
        n = 1 if args.plan is None else args.plan
        if args.turnaround_km is not None and args.back_km is not None:
            trailer = dayplan.TrailerRules(
                kmh=args.trailer_kmh, load_min=args.trailer_load,
                unload_min=args.trailer_unload)
            opt = dayplan.evaluate_partial(
                state, parts, loop.build2, args.turnaround_km, args.back_km,
                car, batt, trailer, **ev)
            print(f"\nLoop {loop.name!r}, Wende bei {args.turnaround_km:.1f} "
                  f"km, davon {args.back_km:.1f} km selbst zurueck, "
                  f"{opt.trailer_km:.1f} km auf dem Haenger "
                  f"({_hm_min(opt.trailer_time)})")
            print(report.plan_text(opt, state))
            plotted = opt
            to_save = [(opt, "plan")]
        elif args.turnaround_km is not None:
            opt = dayplan.evaluate_turnaround(
                state, parts, loop.build, args.turnaround_km, car, batt, n,
                **ev)
            print(f"\nLoop {loop.name!r}, Wende bei {args.turnaround_km:.1f} "
                  f"km ab Kontrollstopp")
            print(report.plan_text(opt, state))
            plotted = opt
            to_save = [(opt, "plan")]
        elif args.trailer:
            trailer = dayplan.TrailerRules(
                kmh=args.trailer_kmh, load_min=args.trailer_load,
                unload_min=args.trailer_unload)
            print(f"\nLoop {loop.name!r} mit Haenger: {loop.lo_km:.1f} bis "
                  f"{loop.hi_km:.1f} km hinaus, Rueckweg so weit wie er "
                  f"reicht")
            km_max, _ = dayplan.max_turnaround(
                state, parts, loop.build, loop.lo_km, loop.hi_km, car, batt,
                n_loops=1, **ev)
            steps = max(int(args.turnaround_steps), 2)
            lo = km_max if km_max is not None else loop.lo_km
            # Scanned from the round trip limit upwards: below it the whole
            # way back can be driven anyway, and trailering can only lose.
            ds = [round(lo + (loop.hi_km - lo) * i / (steps - 1), 1)
                  for i in range(steps)]
            ds = sorted(set(ds))
            rows = dayplan.trailer_plans(state, parts, loop.build2, ds, car,
                                         batt, trailer, **ev)
            best = dayplan.best_plan(rows)
            ceiling = None
            if best is not None:
                mc, _ = load_morning(day, rc, routes, args.spacing_km, car,
                                     batt, best[2].end_wh,
                                     tracked=_morning_tracked(args))
                if mc is not None:
                    ceiling = mc.wh_max_arrival
            print(report.trailer_table(rows, batt, trailer,
                                       cap_km=loop.hi_km, ceiling_wh=ceiling))
            plotted = best[2] if best else None
            to_save = [(o, "table") for _, b, o in rows
                       if b is not None and o.feasible]

        else:
            print(f"\nLoop {loop.name!r}: freie Wende, {loop.lo_km:.1f} bis "
                  f"{loop.hi_km:.1f} km ab Kontrollstopp"
                  + (f", {loop.hold_min:.0f} min Wendehalt"
                     if loop.hold_min else ""))
            km_max, best = dayplan.max_turnaround(
                state, parts, loop.build, loop.lo_km, loop.hi_km, car, batt,
                n_loops=n, **ev)
            if km_max is None:
                print(f"\nSchon die kuerzeste Wende ({loop.lo_km:.1f} km) "
                      f"ist nicht machbar: {best.reason}")
                rows = [(loop.lo_km, best)]
            else:
                steps = max(int(args.turnaround_steps), 2)
                kms = [round(km_max * (i + 1) / steps, 1)
                       for i in range(steps)]
                # one row past the limit, for the same reason options()
                # prints one: "scheitert an der Zeit" and "scheitert an der
                # Energie" ask for opposite reactions
                if km_max < loop.hi_km - 1.0:
                    kms.append(round(min(km_max + 5.0, loop.hi_km), 1))
                rows = dayplan.turnaround_options(
                    state, parts, loop.build, kms, car, batt, n_loops=n, **ev)
            ceiling = None
            if km_max is not None:
                mc, _ = load_morning(day, rc, routes, args.spacing_km, car,
                                     batt, best.end_wh,
                                     tracked=_morning_tracked(args))
                if mc is not None:
                    ceiling = mc.wh_max_arrival
            print(report.turnaround_table(rows, batt, cap_km=loop.hi_km,
                                          ceiling_wh=ceiling))
            plotted = best if (km_max is not None and best.feasible) else None
            to_save = [(o, "table") for _, o in rows if o.feasible]

    elif args.plan is not None:
        opt = dayplan.evaluate(state, parts, args.plan, car, batt, **ev)
        print(report.plan_text(opt, state))
        plotted = opt
        to_save = [(opt, "plan")]
    else:
        opts = dayplan.options(state, parts, car, batt, n_max=args.n_max,
                               **ev)
        if part == "loop":
            print("\nLoops = noch zu fahrende Loops NACH dem laufenden. "
                  "0 heisst: diesen beenden und zum Ziel.")
        print(report.options_table(opts))
        print(report.trigger_text(opts, state))
        ok = [o for o in opts if o.feasible]
        plotted = ok[-1] if ok else None      # die beste machbare Option
        # every feasible row is a candidate the live view may be asked to
        # follow - which one is only known after reading the table
        to_save = [(o, "table") for o in ok]

    if to_save and not args.no_save:
        from ser_strategy.plan import planfile
        # the REGULATED halt lengths, which are not the planned ones
        # (dayplan budgets 35/8 min, the rules ask 30/5). The live view
        # shows from when driving on is allowed and cannot read
        # race_config.json itself, so the numbers travel in the plan file.
        regulated = {"control": float(rc.config.get("control_stop_minutes",
                                                    30)),
                     "loop": float(rc.config.get("loop_stop_minutes", 5))}
        # The turnaround halt is a property of the LOOP, not of the day, so
        # it comes from the loop entry and not from the top of the config.
        if loop is not None and loop.hold_min:
            regulated["turnaround"] = float(loop.hold_min)
        written = []
        for o, mode in to_save:
            if o.feasible and o.trace is not None:
                try:
                    written.append(planfile.save_plan(
                        o, state, batt, weathers, out_dir=args.plans_dir,
                        mode=mode, regulated=regulated))
                except Exception as e:      # a plan file is a convenience,
                    log.warning("Plandatei fuer %d Loops nicht geschrieben: "
                                "%s", o.n_loops, e)   # never the result
        if written:
            print(f"\nPlandateien ({written[0].parent}):")
            for fp in written:
                print(f"  {fp.name}")
            print("  -> in live_strategy.py unter 'Plan' auswaehlbar")

    # The morning window is text, and useful whether or not anything is
    # plotted - it used to be computed inside the plotting branch, so a
    # plain run silently lost it.
    mc = None
    if plotted is not None and plotted.feasible:
        mc, why = load_morning(day, rc, routes, args.spacing_km, car, batt,
                               plotted.end_wh,
                               tracked=_morning_tracked(args))
        if mc is None:
            print(f"\nKein Morgenfenster fuer Tag {day+1}: {why}")
        else:
            if why:
                print(f"\nHinweis  {why}")
            # The panel state is named here and not only in the header: the
            # morning window is the one number where flat against tracked
            # can differ by a factor of two, because the sun is low.
            print(f"\nMorgenfenster Tag {day+1} "
                  f"({'ausgerichtet' if mc.tracked else 'flach'}): angeboten "
                  f"{mc.offered:.0f} Wh, aufgenommen {mc.absorbed:.0f} Wh"
                  + (f", verworfen {mc.spilled:.0f} Wh"
                     if mc.spilled > 1 else "")
                  + f"\n                     Ankunft ohne Verlust bis "
                    f"{mc.wh_max_arrival:.0f} Wh "
                    f"({100*mc.wh_max_arrival/capacity_wh(batt):.0f} %) "
                    f"- tiefer ist nicht schlechter, nur mehr gefahren")

    if (args.plot or args.plot_png):
        if plotted is None or not plotted.feasible:
            print("\nKein Plot: die gewaehlte Option ist nicht machbar.")
        else:
            from ser_strategy.plan import plots
            files = plots.render(plotted, state, batt,
                                 png_prefix=args.plot_png, show=args.plot,
                                 morning=mc)
            if files:
                print("\nPNG: " + ", ".join(files))
            elif args.plot:
                print("\nPlotfenster geschlossen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
