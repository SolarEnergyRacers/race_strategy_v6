"""Text output for the point strategy.

Every line here has to survive the same test: it must be checkable on a
scrap of paper in one line. "Loop 3 tot" is not checkable; "Ankunft 17:14
statt 17:00, Loop braucht 32 min" is. So each number carries its own
derivation, and every recommendation states what binds.

Speeds come out as a handful of piecewise constant zones rounded to 5 km/h,
not as a continuous profile - the driver cannot follow a curve, and the
telemetry resolves 1 km/h in 8 bits anyway.
"""

from   datetime import timedelta
import numpy as np
import pandas as pd

from ser_strategy.plan import dayplan
from ser_strategy.plan.dayplan import V_FLOOR_APPLIES_AT, V_FLOOR_KMH
from ser_strategy.plan.inputs import RACE_TZ

TRUST_NOTE = {
    "anchor":      "Ruheanker",
    "anchor_weak": "Ruhemessung, aber auf dem OCV-Plateau",
    "check_only":  "unter Last gemessen - Plausibilitaetswert, kein Anker",
    "manual":      "von Hand eingegeben",
}


def _hm(td: timedelta) -> str:
    if td is None:
        return "-"
    s = int(td.total_seconds())
    sign = "-" if s < 0 else ""
    s = abs(s)
    return f"{sign}{s//3600}:{(s%3600)//60:02d}"


def _clock(t) -> str:
    return t.astimezone(RACE_TZ).strftime("%H:%M")


# ------------------------------------------------------------------ header ----

def header(state, weathers: dict, solar_check: dict = None,
           panel_flat: bool = False, aim_morning: bool = False) -> str:
    """Position, time, energy and data provenance - printed before anything.

    The provenance lines are not decoration. A plan on a hand-typed SoC and
    a plan on a settled anchor are different plans, and a seven hour old
    forecast is itself a reason to decide more cautiously.

    The panel line belongs in the same list and for the same reason: a plan
    on a flat panel is a different plan, and the halt lengths in it look
    identical to a tracked one. Only printed when it is NOT the normal case
    - a line that appears on every run is a line nobody reads.
    """
    L = []
    part_de = {"to_control": "vor dem Kontrollstopp",
               "loop": "auf einem Loop",
               "to_finish": "nach dem Kontrollstopp"}
    pos = f"{part_de.get(state.part, state.part)}"
    if state.part == "loop":
        leg = {"out": "Hinweg", "back": "Rueckweg"}.get(state.loop_leg, "?")
        pos += f", Loop {state.loop_done + 1} {leg}"
    L.append(f"Position  {pos}, km {state.km_in_part:.1f} von "
             f"{state.part_km:.1f}")
    src = state.position_source
    if state.cross_track_m is not None:
        src += f", {state.cross_track_m:.0f} m neben der Route"
    L.append(f"          {src}")

    L.append(f"Zeit      {_clock(state.t_now)} SAST · Deadline "
             f"{_clock(state.t_deadline)} · noch {_hm(state.time_left)}")

    p = state.pack
    line = (f"Energie   SOC {p.soc*100:.0f} % ({p.wh:.0f} Wh), "
            f"{p.wh_above_floor:+.0f} Wh ueber dem Boden")
    L.append(line)
    L.append(f"          {p.source} - {TRUST_NOTE.get(p.trust, p.trust)}")
    if p.reading_age_s is not None and p.reading_age_s > 60:
        L.append(f"          Messung ist {p.reading_age_s/60:.1f} min alt")

    for name, cw in weathers.items():
        age = cw.age
        age_s = "Alter unbekannt" if age is None else f"vor {_hm(age)}"
        L.append(f"Wetter    {name}: geholt {age_s}"
                 + (f" ({cw.fetched_at.astimezone(RACE_TZ):%d.%m %H:%M} SAST)"
                    if cw.fetched_at else "")
                 + f", {len(cw.weather.distance_km)} Punkte")
    if panel_flat:
        L.append("Panel     flach - wird an keinem Halt ausgerichtet. "
                 "Standzeiten unveraendert,")
        L.append("          Ertrag im Stand mit GHI statt nachgefuehrtem GTI"
                 + (", Morgenfenster ausgerichtet (--aim-morning)"
                    if aim_morning else ", Morgenfenster ebenfalls flach"))
    if solar_check:
        L.append(f"Solar     gemessen {solar_check['measured_w']:.0f} W · "
                 f"Prognose {solar_check['forecast_w']:.0f} W · "
                 f"{solar_check['delta_pct']:+.0f} %")

    for n in state.notes:
        L.append(f"Hinweis   {n}")
    return "\n".join(L)


# ------------------------------------------------------------------ options ----

def options_table(opts: list, batt=None) -> str:
    """The decision: one row per remaining loop count."""
    L = ["", f"{'Loops':>5} {'km':>7} {'Ø km/h':>7} {'min SOC':>8} "
             f"{'End-SOC':>8} {'Wh ü.Boden':>11} {'Zeitreserve':>12} "
             f"{'Wechsel':>8} {'Wolkenmarge':>12}"]
    last_ok = None
    for o in opts:
        if not o.feasible:
            L.append(f"{o.n_loops:>5} {o.km:>7.1f} "
                     f"{'—':>7} {'—':>8} {'—':>8} {'—':>11} {'—':>12} "
                     f"{'—':>8} {'—':>12}")
            L.append(f"        nicht machbar: {o.reason}")
            break
        last_ok = o
        L.append(f"{o.n_loops:>5} {o.km:>7.1f} {o.avg_kmh:>7.1f} "
                 f"{o.min_soc*100:>7.0f} % {o.end_soc*100:>7.0f} % "
                 f"{o.wh_above_floor:>+11.0f} {_hm(o.reserve):>12} "
                 f"{len(o.driver_changes):>8} "
                 f"{'—' if o.cloud_margin is None else f'{100*o.cloud_margin:.0f} %':>12}"
                 + (f"   {o.wh_spilled:>5.0f} Wh verworfen"
                    if o.wh_spilled > 5 else ""))

    if any(getattr(o, "panel_flat", False) for o in opts):
        L.insert(1, "(Panel flach, keine Ausrichtung an den Halten)")

    if last_ok is None:
        L.append("\nKeine Option machbar - siehe Grund oben.")
        return "\n".join(L)

    L.append("")
    L.append(f"Machbar bis {last_ok.n_loops} Loop(s): {last_ok.km:.1f} km, "
             f"Ø {last_ok.avg_kmh:.1f} km/h")
    failed = [o for o in opts if not o.feasible]
    if failed:
        what = failed[0].reason.split(":")[0]
        L.append(f"Loop {failed[0].n_loops} scheitert an: {what}")
    else:
        L.append("Kein Loop in der geprueften Spanne scheitert - n_max "
                 "erhoehen")
    return "\n".join(L)


# ------------------------------------------------------- variable turnaround ----

def turnaround_table(rows: list, batt=None, cap_km: float = None,
                     ceiling_wh: float = None) -> str:
    """One row per candidate turnaround of a variable loop (day 6).

    Deliberately NOT shaped like options_table(). A loop count is a
    decision made once, at the control stop, and the table exists to pick a
    number. A turnaround is a decision made 70 km later, alone, in the
    veld, against a pack reading - so the column that carries the table is
    "SOC dort": what the pack has to show AT the turnaround for the plan to
    still hold. Everything else is context for it.

    Infeasible rows are printed rather than dropped. The reader is walking
    along a continuum and needs to see where it stops working and why - out
    of time and out of energy call for opposite reactions (turn earlier vs.
    drive slower).
    """
    L = ["", f"{'Wende':>7} {'gesamt':>8} {'Ø km/h':>7} {'dort um':>9} "
             f"{'SOC dort':>9} {'noetig':>8} {'zurueck':>9} {'min SOC':>8} "
             f"{'End-SOC':>8} {'Wh ü.Boden':>11} {'Reserve':>9}"]
    if cap_km is not None:
        L.insert(1, f"(Regelgrenze {cap_km:.0f} km ab Kontrollstopp; "
                    f"Wende = Strecke hinaus, gesamt = Rest des Tages)")

    best = None
    for km, o in rows:
        if not o.feasible:
            L.append(f"{km:>7.1f} {o.km:>8.1f} {'—':>7} {'—':>9} {'—':>9} "
                     f"{'—':>8} {'—':>9} {'—':>8} {'—':>8} {'—':>11} "
                     f"{'—':>9}")
            L.append(f"        nicht machbar: {o.reason}")
            continue
        best = (km, o)
        ts = dayplan.turnaround_soc(o, batt)
        t_turn = f"{ts.time.astimezone(RACE_TZ):%H:%M}" if ts else "—"
        soc_turn = f"{100*ts.soc:.0f} %" if ts else "—"
        need = ("—" if not ts or ts.soc_floor is None
                else f"{100*ts.soc_floor:.0f} %")
        t_back = f"{o.trace['time'].iloc[-1].astimezone(RACE_TZ):%H:%M}"
        L.append(f"{km:>7.1f} {o.km:>8.1f} {o.avg_kmh:>7.1f} {t_turn:>9} "
                 f"{soc_turn:>9} {need:>8} {t_back:>9} "
                 f"{o.min_soc*100:>7.0f} % "
                 f"{o.end_soc*100:>7.0f} % {o.wh_above_floor:>+11.0f} "
                 f"{_hm(o.reserve):>9}"
                 + (f"   {o.wh_spilled:>5.0f} Wh verworfen"
                    if o.wh_spilled > 5 else ""))

    if best is None:
        L.append("\nKeine Wende machbar - siehe Grund oben.")
        return "\n".join(L)

    km, o = best
    L.append("")
    L.append(f"Weiteste machbare Wende: {km:.1f} km hinaus, {o.km:.1f} km "
             f"bis zum Ziel, Ø {o.avg_kmh:.1f} km/h")
    if cap_km is not None and km >= cap_km - 0.6:
        L.append("Gebunden durch die REGEL, nicht durch das Auto - weiter "
                 "waere erlaubt, wenn die Notice es zuliesse")
    else:
        fails = [x for x in rows if not x[1].feasible]
        what = fails[0][1].reason.split(":")[0] if fails else "Zeit/Energie"
        L.append(f"Gebunden durch: {what}")
    if ceiling_wh is not None:
        L.append(f"Morgenfenster Tag danach: Ankunft ohne Verlust bis "
                 f"{ceiling_wh:.0f} Wh - alles darunter ist nur mehr "
                 f"gefahren, nicht schlechter")

    ts = dayplan.turnaround_soc(o, batt)
    if ts:
        L.append("")
        L.append("Ansage fuer den Wendepunkt:")
        L.append(f"  bei km {ts.km:.1f} des Tages, also {km:.1f} km nach dem "
                 f"Kontrollstopp, gegen {ts.time.astimezone(RACE_TZ):%H:%M}")
        L.append(f"  Plan sagt dort {100*ts.soc:.0f} % / {ts.wh:.0f} Wh.")
        if ts.soc_floor is not None:
            L.append(f"  Zurueck reicht es noch ab {100*ts.soc_floor:.0f} % / "
                     f"{ts.wh_floor:.0f} Wh - das ist die harte Grenze, "
                     f"{ts.margin_wh:+.0f} Wh Luft.")
        L.append("  Darunter frueher wenden. Die Entscheidung faellt dort, "
                 "nicht hier.")
    return "\n".join(L)


def trailer_table(rows: list, batt=None, trailer=None, cap_km: float = None,
                  ceiling_wh: float = None) -> str:
    """One row per turnaround, with the longest return leg that still fits.

    Two columns carry this table. "gefahren" is what counts for the result
    - every kilometre under own power, out and back. "Ende SOC" is what is
    left for the next morning, and on a day that ends at the coast those
    two pull in opposite directions.

    The comparison line at the bottom is the point of the whole thing: the
    best plan that drives the whole way back, against the best plan that
    gets loaded. If they are within a few kilometres of each other, drive -
    a plan with no loading has no loading to go wrong.
    """
    L = ["", f"{'Wende':>7} {'zurueck':>8} {'Haenger':>8} {'gefahren':>9} "
             f"{'Ø km/h':>7} {'Wende um':>9} {'SOC dort':>9} {'laden ab':>9} "
             f"{'Ziel':>6} {'End-SOC':>8} {'Reserve':>8}"]
    if trailer is not None:
        L.insert(1, f"(Haenger {trailer.kmh:.0f} km/h, "
                    f"{trailer.load_min:.0f} min laden, "
                    f"{trailer.unload_min:.0f} min abladen, "
                    f"kein Ertrag auf dem Haenger"
                    + (f"; Regelgrenze {cap_km:.0f} km" if cap_km else "")
                    + ")")

    for d, b, o in rows:
        if b is None or not o.feasible:
            L.append(f"{d:>7.1f} {'—':>8} {'—':>8} {'—':>9} {'—':>7} "
                     f"{'—':>9} {'—':>9} {'—':>9} {'—':>6} {'—':>8} "
                     f"{'—':>8}")
            L.append(f"        nicht machbar: {o.reason}")
            continue
        ts = dayplan.turnaround_soc(o, batt)
        t_turn = f"{ts.time.astimezone(RACE_TZ):%H:%M}" if ts else "—"
        soc_turn = f"{100*ts.soc:.0f} %" if ts else "—"
        t_end = o.trace["time"].iloc[-1].astimezone(RACE_TZ)
        tr_km = o.trailer_km or 0.0
        t_home = t_end + (o.trailer_time or timedelta(0))
        L.append(f"{d:>7.1f} {b:>8.1f} {tr_km:>8.1f} {o.km:>9.1f} "
                 f"{o.avg_kmh:>7.1f} {t_turn:>9} {soc_turn:>9} "
                 + (f"{t_end:%H:%M}".rjust(9) if tr_km > 0.05
                    else f"{'—':>9}")
                 + f" {t_home:%H:%M} {o.end_soc*100:>7.0f} % "
                 f"{_hm(o.reserve):>8}")

    best = dayplan.best_plan(rows)
    if best is None:
        L.append("\nKein Plan machbar - siehe Gruende oben.")
        return "\n".join(L)

    drive_only = [r for r in rows
                  if r[1] is not None and r[2].feasible
                  and (r[2].trailer_km or 0.0) <= 0.05]
    best_drive = max(drive_only, key=lambda r: r[2].km) if drive_only else None

    d, b, o = best
    L.append("")
    if best_drive is not None and best_drive[2].km >= o.km - 0.05:
        L.append(f"Bester Plan faehrt ganz zurueck: Wende {d:.1f} km, "
                 f"{o.km:.1f} km gefahren, Ende {100*o.end_soc:.0f} %")
        L.append("Kein Trailer noetig - und ein Plan ohne Verladen hat kein "
                 "Verladen, das schiefgehen kann.")
    else:
        L.append(f"Bester Plan: {d:.1f} km hinaus, {b:.1f} km zurueck "
                 f"gefahren, {o.trailer_km:.1f} km auf dem Haenger")
        L.append(f"  {o.km:.1f} km gewertet, Ende {100*o.end_soc:.0f} %, "
                 f"Auto ab {o.trace['time'].iloc[-1].astimezone(RACE_TZ):%H:%M}"
                 f" auf dem Haenger")
        if best_drive is not None:
            bd = best_drive[2]
            L.append(f"  gegen den besten Rundkurs (Wende {best_drive[0]:.1f} "
                     f"km, {bd.km:.1f} km, Ende {100*bd.end_soc:.0f} %): "
                     f"{o.km - bd.km:+.1f} km, "
                     f"{100*(o.end_soc - bd.end_soc):+.0f} Prozentpunkte")
            L.append("  Lohnt sich der Unterschied das Verladen? Unter etwa "
                     "fuenf Kilometern eher nicht.")
        else:
            L.append("  Ein Rundkurs ist heute gar nicht machbar - ohne "
                     "Haenger bleibt nur eine kurze Wende.")
    if ceiling_wh is not None:
        L.append(f"Morgenfenster Tag danach: Ankunft ohne Verlust bis "
                 f"{ceiling_wh:.0f} Wh")

    ts = dayplan.turnaround_soc(o, batt)
    if ts:
        L.append("")
        L.append("Ansage fuer den Wendepunkt:")
        L.append(f"  bei km {ts.km:.1f} des Tages, also {d:.1f} km nach dem "
                 f"Kontrollstopp, gegen {ts.time.astimezone(RACE_TZ):%H:%M}")
        L.append(f"  Plan sagt dort {100*ts.soc:.0f} % / {ts.wh:.0f} Wh.")
        if (o.trailer_km or 0.0) > 0.05:
            L.append(f"  Danach {b:.1f} km zurueckfahren und dort verladen - "
                     f"die Energie muss nur bis dorthin reichen, nicht bis "
                     f"Springbok.")
    return "\n".join(L)


# --------------------------------------------------------------------- plan ----

def _greedy_edges(dist_m: np.ndarray, dt_s: np.ndarray, min_m: float,
                  max_zones: int, tol: float = 0.12) -> list:
    """Split a run of segments into zones of roughly constant speed.

    Greedy, then merged down to `max_zones`. Deliberately not "split at the
    biggest jumps": single outlier segments are common in routing data (a
    17 km/h node in a village, a 5 km/h artefact at a junction) and
    splitting there produces 100-metre zones that tell the driver nothing.
    A zone has to earn its place by being long enough.

    The average within a zone is the harmonic mean over distance,
    sum(d)/sum(dt) - the only average that reproduces the zone's own
    travel time. An arithmetic mean of speeds would not.
    """
    n = len(dist_m)
    if n == 0:
        return []
    edges = [0]
    d_acc, t_acc = dist_m[0], dt_s[0]
    for i in range(1, n):
        v_zone = d_acc / t_acc
        v_seg = dist_m[i] / dt_s[i] if dt_s[i] > 0 else v_zone
        if d_acc >= min_m and abs(v_seg - v_zone) > tol * v_zone:
            edges.append(i)
            d_acc, t_acc = dist_m[i], dt_s[i]
        else:
            d_acc += dist_m[i]
            t_acc += dt_s[i]
    edges.append(n)

    # merge the most similar neighbours until the count fits
    while len(edges) - 1 > max_zones:
        speeds = [dist_m[a:b].sum() / max(dt_s[a:b].sum(), 1e-9)
                  for a, b in zip(edges[:-1], edges[1:])]
        k = int(np.argmin([abs(speeds[j + 1] - speeds[j])
                           for j in range(len(speeds) - 1)]))
        edges.pop(k + 1)
    return edges


def speed_zones(opt, max_per_leg: int = 3, min_km: float = 3.0):
    """Per-leg piecewise constant target speeds, rounded to 5 km/h.

    Zones never span a leg boundary. That is not a technical constraint but
    the point: the driver experiences the day as "to the control stop, then
    loops, then out to the finish", and a zone straddling a stop would have
    to be read twice with a pause in between.
    """
    if opt.trace is None or "km_total" not in opt.trace.columns:
        return pd.DataFrame()
    d = opt.trace[opt.trace["kind"] == "drive"]
    if d.empty:
        return pd.DataFrame()

    rows = []
    blocks = (d["leg"] != d["leg"].shift()).cumsum()
    for _, g in d.groupby(blocks, sort=False):
        dist = g["speed_kmh"].to_numpy() / 3.6 * g["dt_s"].to_numpy()   # m
        dt = g["dt_s"].to_numpy()
        for a, b in zip(*(lambda e: (e[:-1], e[1:]))(
                _greedy_edges(dist, dt, min_km * 1e3, max_per_leg))):
            dd, tt = dist[a:b].sum(), dt[a:b].sum()
            rows.append({
                "leg":    g["leg"].iloc[0],
                "bis_km": float(g["km_total"].iloc[b - 1]),
                # position within the leg as well as the running total.
                # On a loop the leg value is the useful one - "km 16.6 of
                # 22.6" says where you are, "km 189.4" does not - and at a
                # control stop the running total is what matches the
                # options table.
                "leg_km": float(dist[:b].sum()) / 1e3,
                "leg_len": float(dist.sum()) / 1e3,
                "km":     dd / 1e3,
                "v_kmh":  5.0 * round((dd / max(tt, 1e-9) * 3.6) / 5.0),
                "an":     g["time"].iloc[b - 1],
            })
    out = pd.DataFrame(rows)

    # collapse neighbours that round to the same speed within one leg
    if not out.empty:
        keep = (out["v_kmh"].ne(out["v_kmh"].shift())
                | out["leg"].ne(out["leg"].shift()))
        grp = keep.cumsum()
        out = out.groupby(grp, as_index=False).agg(
            leg=("leg", "first"), bis_km=("bis_km", "last"),
            leg_km=("leg_km", "last"), leg_len=("leg_len", "first"),
            km=("km", "sum"), v_kmh=("v_kmh", "first"), an=("an", "last"))
    return out


def plan_text(opt, state) -> str:
    """Plan mode: target speeds, standing phases, arrival times."""
    if not opt.feasible:
        return f"\nPlan mit {opt.n_loops} Loop(s) nicht machbar: {opt.reason}"

    L = ["", f"Plan mit {opt.n_loops} Loop(s): {opt.km:.1f} km, "
             f"Ø {opt.avg_kmh:.1f} km/h, Fahrzeit {_hm(opt.drive_time)}"
             + (" · Panel flach" if getattr(opt, "panel_flat", False)
                else ""), ""]

    # one chronological list: driving zones and standing phases interleaved,
    # because that is the order they happen in and the order they get read out
    z = speed_zones(opt)
    items = [(r["an"], "drive", r) for _, r in z.iterrows()]
    stops = opt.trace[opt.trace["kind"] == "stop"]
    items += [(r["time"], "stop", r) for _, r in stops.iterrows()]
    items.sort(key=lambda x: x[0])

    last_leg = None
    for _, kind, r in items:
        if kind == "drive":
            if r["leg"] != last_leg:
                L.append(f"  {r['leg']}  ({r['leg_len']:.1f} km)")
                last_leg = r["leg"]
            L.append(f"    bis km {r['bis_km']:>6.1f}"
                     f"   im Leg {r['leg_km']:>5.1f}"
                     f"   {r['v_kmh']:>3.0f} km/h"
                     f"  ({r['km']:>5.1f} km)   an {_clock(r['an'])}")
        else:
            wh = -r["Ws"] / 3600.0
            L.append(f"  {r['leg']:<22} {r['dt_s']/60:>4.0f} min  "
                     f"{wh:>+6.0f} Wh          ab {_clock(r['time'])}")
            last_leg = None

    L.append("")
    if opt.wh_spilled > 5:
        L.append("")
        L.append(f"WARNUNG   Pack laeuft ueber: {opt.wh_spilled:.0f} Wh "
                 f"Ertrag verworfen"
                 + (f", voll ab {_clock(opt.t_full)}" if opt.t_full is not None
                    else ""))
        L.append(f"          das sind {opt.wh_spilled/14:.0f} km, die heute "
                 f"gefahren werden koennten - mehr Loops oder schneller")
    L.append("")
    L.append(f"SOC       Start {state.pack.soc*100:.0f} % → Ende "
             f"{opt.end_soc*100:.0f} %, Minimum {opt.min_soc*100:.0f} % "
             f"({opt.wh_above_floor:+.0f} Wh ueber dem Boden)")
    # end of the LAST row, not its start: with the regulation floor active
    # the last row is usually the leftover standing phase, and its start is
    # when the driving ends - not when the line is crossed
    t_end = (opt.trace["time"].iloc[-1]
             + timedelta(seconds=float(opt.trace["dt_s"].iloc[-1])))
    L.append(f"Zeit      Ziellinie {_clock(t_end)}, "
             f"Reserve bei Vollgas {_hm(opt.reserve)}")
    if opt.cloud_margin is not None:
        L.append(f"Wolken    Marge {100*opt.cloud_margin:.0f} % - so viel "
                 f"Ausfall gegenueber der Prognose ist verkraftbar, "
                 f"ohne das Ziel zu verfehlen")
    n_dc = len(opt.driver_changes)
    L.append(f"Stehen    {_hm(opt.stop_time)} gesamt, davon "
             f"{n_dc} Fahrerwechsel"
             + (f" (bei km "
                + ", ".join(f"{s.km:.0f}" for s in opt.driver_changes) + ")"
                if n_dc else ""))

    if opt.capped_km > 0:
        L.append(f"Modell    Routing-Deckel bindet auf {opt.capped_km:.1f} km"
                 + (f" und kostet {_hm(opt.capped_cost)}"
                    if opt.capped_cost else ""))
        L.append("          das ist eine Schaetzung des Routings, kein "
                 "gesetzliches Limit - pruefen, ob mehr geht")
    if opt.below_floor_km > 0:
        L.append(f"WARNUNG   {opt.below_floor_km:.1f} km unter "
                 f"{V_FLOOR_KMH:.0f} km/h auf Strassen mit Routing "
                 f"≥ {V_FLOOR_APPLIES_AT:.0f} km/h - Penalty-Tatbestand")
        L.append("          Routing-Geschwindigkeit als Ersatz fuer das "
                 "gesetzliche Limit, also nur ein Hinweis")
        hint = floor_alternative(opt)
        if hint:
            L.append(hint)
    return "\n".join(L)


def floor_alternative(opt) -> str:
    """If the plan crawls, say what driving the floor speed would free up.

    The reason to prefer standing is the PENALTY, not the energy. Whether it
    also collects more depends on the time of day and is not a rule of
    thumb: crawling gathers flat irradiance for longer and costs almost
    nothing extra at low speed, so around midday - where tracked sits only
    ~15 % above flat - the two come out level. Late in the day the sun is
    low, tracked/flat grows towards 1/sin(elevation), and standing wins
    clearly (measured on day 1: +285 Wh for a 16:00 stop, -3 Wh for a 13:00
    one). So this line offers the trade and names the --stop call that
    settles it; it does not claim an outcome.
    """
    if opt.seg_m is None or opt.drive_time is None:
        return ""
    v_alt = np.minimum(opt.caps_kmh, np.maximum(opt.speeds_kmh, V_FLOOR_KMH))
    t_alt = timedelta(seconds=float(np.sum(opt.seg_m / (v_alt / 3.6))))
    freed = opt.drive_time - t_alt
    if freed.total_seconds() < 300:
        return ""
    if getattr(opt, "panel_flat", False):
        # The energy half of the trade disappears with a flat panel:
        # standing and crawling then collect the same GHI, and standing
        # only saves the motor term. The PENALTY is the whole reason left.
        return (f"          Alternative: mindestens {V_FLOOR_KMH:.0f} km/h "
                f"fahren (Fahrzeit {_hm(t_alt)}) und die frei werdenden "
                f"{freed.total_seconds()/60:.0f} min stehen. Mit flachem "
                f"Panel bringt das Stehen keinen Ertragsvorteil mehr, nur "
                f"den gesparten Fahrverbrauch - der Grund ist der Penalty")
    return (f"          Alternative: mindestens {V_FLOOR_KMH:.0f} km/h fahren "
            f"(Fahrzeit {_hm(t_alt)}) und die frei werdenden "
            f"{freed.total_seconds()/60:.0f} min stehend laden. Ob das auch "
            f"energetisch besser ist, haengt an der Tageszeit - mit "
            f"--stop KM:{freed.total_seconds()/60:.0f} nachrechnen")


def sweep_text(rows: list, batt, km: float, wh_ceiling: float = None,
               aim: bool = None, panel_flat: bool = False) -> str:
    """The standing-phase sweep as a table, with the useful row marked.

    "morgen nutzbar" is min(end energy, ceiling): energy above the next
    morning's ceiling is worthless, since it would have arrived free in the
    morning window anyway. Which is why the best row is often NOT the one
    with the highest end SoC.

    `aim` / `panel_flat` only decide the caption. It has to be there: the
    same table with an aimed and with a flat panel points at two different
    optimal lengths, and two printouts that differ in nothing but a column
    of numbers are impossible to tell apart an hour later.
    """
    from ser_strategy.model.battery import capacity_wh
    cap = capacity_wh(batt)

    where = (f"{abs(km):.1f} km vor dem Ziel" if km < 0
             else f"km {km:.1f}")
    flat_here = (not aim) if aim is not None else panel_flat
    how = "flach" if flat_here else "ausgerichtet"
    if aim is not None and aim != (not panel_flat):
        how += ", abweichend vom Tag"
    L = ["", f"Standladen {where} ({how}), Dauer variiert"]
    L.append(f"{'Dauer':>7} {'Ø km/h':>7} {'Ende':>7} {'min SOC':>8} "
             f"{'verworfen':>10} {'Ladung':>9} {'morgen nutzbar':>15}")

    best, best_val = None, -1.0
    for minutes, o in rows:
        if not o.feasible:
            L.append(f"{minutes:>5} min  nicht machbar: "
                     f"{o.reason.split(':')[0]}")
            break
        s = o.trace[o.trace["leg"].astype(str).str.startswith("Standladen")]
        wh = -float(s["Ws"].sum()) / 3600.0 if len(s) else 0.0
        usable = min(o.end_wh, wh_ceiling) if wh_ceiling else o.end_wh
        # 30 Wh is about one SoC point. A longer halt means faster
        # driving, so it always costs minimum SoC on the way - and buying
        # a noise-level gain with real margin is the wrong trade. Anything
        # under a point counts as a tie, and ties go to the shorter halt.
        if usable > best_val + 30.0:
            best, best_val = minutes, usable
        L.append(f"{minutes:>5} min {o.avg_kmh:>7.1f} {o.end_soc*100:>6.0f} % "
                 f"{o.min_soc*100:>7.0f} % {o.wh_spilled:>9.0f} "
                 f"{wh:>8.0f} Wh {usable:>12.0f} Wh")

    if best is None:
        return "\n".join(L)

    L.append("")
    if wh_ceiling:
        L.append(f"Obergrenze morgen {wh_ceiling:.0f} Wh "
                 f"({100*wh_ceiling/cap:.0f} %) - darueber ist der Gewinn "
                 f"morgen frueh ohnehin weg")
    L.append(f"Bestes Verhaeltnis: {best} min "
             f"({best_val:.0f} Wh morgen nutzbar; Gewinne unter 30 Wh "
             f"gelten als gleichwertig)")
    L.append("Beachte: laengeres Stehen heisst schneller fahren, also "
             "tieferer minimaler SOC unterwegs - weniger Reserve gegen "
             "Bewoelkung.")
    return "\n".join(L)


def trigger_text(opts: list, state) -> str:
    """The line the strategist actually uses: when does the next loop die.

    A go/no-go threshold is usable at a control stop in a way a curve is
    not. It comes out of the difference between two evaluated options, so
    it needs no extra model - only the reserve of the last feasible one.
    """
    ok = [o for o in opts if o.feasible]
    if not ok:
        return ""
    last = ok[-1]
    nxt = [o for o in opts if not o.feasible]
    L = ["", "Trigger"]
    if nxt and last.reserve is not None:
        cost = (nxt[0].t_min - last.t_min) if nxt[0].t_min else None
        if cost:
            latest = state.t_now + (last.reserve - cost)
            L.append(f"  Loop {nxt[0].n_loops} lebt nur, wenn ab hier "
                     f"{_hm(cost)} frueher als geplant gefahren wird "
                     f"(Aufbruch bis {_clock(latest)})")
    L.append(f"  Loop {last.n_loops} braucht {_hm(last.t_min)} bei Vollgas, "
             f"Fenster {_hm(state.time_left)} → Reserve {_hm(last.reserve)}")
    L.append(f"  und mindestens {last.min_soc*100:.0f} % SOC im Tief "
             f"({last.wh_above_floor:+.0f} Wh ueber dem Boden)")
    return "\n".join(L)
