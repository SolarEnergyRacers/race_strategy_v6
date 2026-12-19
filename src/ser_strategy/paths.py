"""Where the strategy finds its data and where it keeps its caches.

The one place that knows about directories. Everything else asks here
instead of counting `Path(__file__).parents[n]`, which broke every time a
file or a repository moved.

Two repositories sit side by side, usually in the same GitHub folder:

    race_strategy_v6/                 this code (public)
    race_strategy_private_v6/         the data (private)
        localconfig.json              machine specific, not versioned:
                                      {"SRTM_Path": "C:/.../SRTM"}
        route_geojson/
            *.geojson                 route geometry per stage and loop
            race_config.json          days, times, stages, loops, rules
            compiled/*.geojson.pkl    compiled routes (route.compile)
            valhalla_cache/           cached Valhalla answers per route

Every location can be overridden with an environment variable:

    SSC_ROUTE_DIR      .../race_strategy_private_v6/route_geojson
    SSC_SRTM_DIR       directory with *.SRTMGL1.hgt.zip tiles
    SSC_WEATHER_CACHE  weather cache       (default <repo>/cache/weather)
    SSC_PLANS_DIR      plan files          (default <repo>/plans)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PRIVATE_REPO = "race_strategy_private_v6"

# src/ser_strategy/paths.py -> the repository root (editable install)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def route_dir() -> Path:
    """route_geojson/ of the private repository.

    $SSC_ROUTE_DIR wins. Otherwise the private repository is looked for
    next to this one, walking up from the repository root, so a checkout
    one level deeper still finds it.
    """
    if env := _env("SSC_ROUTE_DIR"):
        return env
    for base in REPO_ROOT.parents:
        cand = base / PRIVATE_REPO / "route_geojson"
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"{PRIVATE_REPO}/route_geojson not found next to {REPO_ROOT} - "
        f"clone it beside this repository or set SSC_ROUTE_DIR")


def race_config_file() -> Path:
    return route_dir() / "race_config.json"


def compiled_dir() -> Path:
    return route_dir() / "compiled"


def valhalla_cache_dir() -> Path:
    return route_dir() / "valhalla_cache"


def srtm_dir() -> Path:
    """SRTM height tiles. Only needed to COMPILE routes, never to plan.

    $SSC_SRTM_DIR, else "SRTM_Path" from localconfig.json in the root of
    the private repository.
    """
    if env := _env("SSC_SRTM_DIR"):
        return env
    fp = route_dir().parent / "localconfig.json"
    if not fp.is_file():
        raise FileNotFoundError(
            f"no SRTM directory configured: set SSC_SRTM_DIR or create {fp} "
            f'containing {{"SRTM_Path": "<directory with *.hgt.zip>"}}')
    with fp.open("r", encoding="utf-8") as f:
        return Path(json.load(f)["SRTM_Path"]).expanduser()


def weather_cache_dir() -> Path:
    return _env("SSC_WEATHER_CACHE") or REPO_ROOT / "cache" / "weather"


def plans_dir() -> Path:
    return _env("SSC_PLANS_DIR") or REPO_ROOT / "plans"
