"""Compile a route geojson into a DataFrame, and cut/reverse/stitch
compiled routes. Moved here from strategy-private/route_geojson/compile_route.py."""
import json
import logging
import pandas as pd
from   pathlib import Path
import numpy as np
import scipy.interpolate as intp
import scipy.signal as sig
from   typing import Callable

from ser_strategy import paths
from ser_strategy.route import geojson
from ser_strategy.route import roadinfo
from ser_strategy.route.srtm import get_height


lg = logging.getLogger(__name__)
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)


def __default_filter(altitudes: np.ndarray):
    filt_dist = 1000
    unit_dist = 10
    return sig.savgol_filter(altitudes, filt_dist // unit_dist, 3)


def __altitude_up_down(altitudes: np.ndarray) -> np.ndarray:
    """return (up, down, final). down is negative"""
    diff_alts = np.diff(altitudes)
    sign_mask = diff_alts > 0
    return np.array((
        np.sum(diff_alts[ sign_mask]),
        np.sum(diff_alts[~sign_mask]),
        (altitudes[-1]-altitudes[0]),
    ))


def compile_route(
    fp: Path, 
    resampling_distance: float = 10,
    altitude_filter: Callable[[np.ndarray], np.ndarray] = __default_filter
) -> pd.DataFrame:
    """Compile altitude and speed information of route into one dataframe.
    Args:
        fp: Filepath to geojson file
        resampling_distance: sampling unit-distance to use for altitude filter
        altitude_filter: filter function to apply on resampled altitudes
    Returns:
        DataFrame [
            - "longitude": base coordinate, from geojson
            - "latitude":  base coordinate, from geojson
            - "altitude": meters above sea level at each coordinate node
            - "azimuth": compass direction in ° - end node is NaN
            - "distance": distance in m of segment - end node is NaN
            - "speed_route": routing speed in km/h of segment - end node is NaN
            - "speed_limit": speed limit in km/h of segment - end node is NaN
        ] Speed values in general can be NaN for failed OSM lookups
    """
    with open(fp, 'r') as file:
        j = json.load(file)
    path = np.array(geojson.get_paths(j)[0])
    geojson.check_coords(path, "lonlat", f"geojson '{fp.name}'")

    delta_path = geojson.lonlat2angular(path)

    # resample at normalized distance
    distances = np.cumsum(np.hstack([0, delta_path.T[1]]))
    intp_func = intp.interp1d(distances, path, axis=0, kind='cubic')
    path_norm = intp_func(np.arange(0, distances[-1], resampling_distance))
    path_norm = np.vstack([path_norm, path[-1]])
    # grid includes both end points, so no duplicate node has to be appended
    # (appending it fails when the route ends within a few cm of the grid:
    #  the haversine term 1-cos(d) underflows to 0 and interp1d rejects it)
    n_steps = int(np.ceil(distances[-1] / resampling_distance))
    path_norm = intp_func(np.linspace(0, distances[-1], n_steps + 1))
    delta_norm = geojson.lonlat2angular(path_norm)
    lg.info(
        f"total distance from {path[0]} to {path[-1]} "
        f"is {distances[-1]/1000:.3f}km")
    lg.info(
        f"normalized distance is {np.mean(delta_norm.T[1]):.3f}"
        f"+-{np.std(delta_norm.T[1]):.3f}m, "
        f"target was {resampling_distance:.3f}m")

    # determine altitude profile
    if path_norm.shape[1] == 3:
        altitudes = path_norm.T[2]
        altitudes = altitude_filter(altitudes)
        lg.info((
            "OSM   route altitude total is {:+4.0f}m up, "
            "{:+4.0f}m down for overall change of {:+4.0f}m")
            .format(*__altitude_up_down(altitudes)))
    else:
        lg.info("OSM altitude not available in geojson")

    # route.srtm wants a third convention: (|lat|, lon), with the S/E
    # hemispheres hardcoded in the SRTM tile names. [:, 1::-1] flips
    # [lon, lat] to (lat, lon), np.abs() drops the southern sign - so
    # this line is only correct south of the equator and east of
    # Greenwich. check_coords() enforces exactly that.
    geojson.check_coords(path_norm, "lonlat", "resampled route (SRTM)")
    altitudes = get_height(np.abs(np.array(path_norm)[:, 1::-1]), is_sorted=1)
    altitudes = altitude_filter(altitudes)
    lg.info((
        "SRTM  route altitude total is {:+4.0f}m up, "
        "{:+4.0f}m down for overall change of {:+4.0f}m")
        .format(*__altitude_up_down(altitudes)))

    # add back-annotated altitudes
    distances_norm = np.cumsum(np.hstack([0, delta_norm.T[1]]))
    intp_func2 = intp.interp1d(distances_norm, altitudes, axis=0, kind='cubic',
        fill_value='extrapolate')
    path[:, 2] = intp_func2(distances)
    lg.info((
        "final route altitude total is {:+4.0f}m up, "
        "{:+4.0f}m down for overall change of {:+4.0f}m")
        .format(*__altitude_up_down(path[:, 2])))

    altitude_error = __altitude_up_down(altitudes) / __altitude_up_down(path[:, 2])
    if (any(altitude_error > 1.1) or any(altitude_error < 0.9)):
        lg.warning(f"resampling for back-annotation severely impacted altitude information: {altitude_error}")

    # add delta data
    path = np.column_stack([path, np.hstack([delta_path.T[0], float('NaN')])])
    path = np.column_stack([path, np.hstack([delta_path.T[1], float('NaN')])])

    # get expected speed information
    osm_info = roadinfo.get_info(fp)
    speed, speed_lim = np.array(roadinfo.get_speed(osm_info), dtype=float).T
    path = np.column_stack([path, speed    ])
    path = np.column_stack([path, speed_lim])
    if speed_nan := np.isnan(speed).sum():
        lg.warning(f"routing speed is NaN for {speed_nan} segments")
    else:
        lg.info(f"routing speed is free of NaN values")
    lg.info(f"speed limit contains {np.isnan(speed_lim).sum()} NaN entries")

    # final stats
    min_time = np.sum(delta_path.T[1] / speed[1:] * 3.6)
    lg.info(
        f"expected minimum travel time: {min_time/60:.1f}min. "
        f"at {distances[-1] / min_time * 3.6:.1f}km/h on average")

    return pd.DataFrame(path, index=distances, columns=[
        "longitude",
        "latitude",
        "altitude",
        "azimuth",
        "distance",
        "speed_route",
        "speed_limit",
    ])
    
def project_onto_route(
    route: pd.DataFrame,
    lat: float,
    lon: float,
    after: float = None,
    window: float = None,
    heading: float = None,
    heading_tol: float = 90.0,
) -> tuple[float, float]:
    """Find where a coordinate sits along a route.
    Projects onto the route's segments rather than snapping to the nearest
    node - node spacing reaches 15km on the coarser routes, so snapping
    would be off by up to half of that.
    An out-and-back route passes every place twice, so the result is
    ambiguous unless 'after' or 'heading' is given. In live use pass the
    previously known position, the current course over ground, or both -
    heading alone resolves a turnaround without needing any history.
    Args:
        route: df as provided by compile_route() / stitch_routes()
        lat, lon: coordinate to project, in degrees
        after: ignore segments that end before this distance, in m.
            Defaults to considering the whole route.
        window: additionally ignore segments starting further than this
            beyond 'after', in m. Limits how far a single jump may be.
        heading: course over ground in degrees, compass bearing. Segments
            heading elsewhere are ignored. Unreliable while stationary
            and right at a turnaround - leave it out then.
        heading_tol: how far a segment may deviate from 'heading', in
            degrees. The default only rejects segments running back.
    Returns:
        (distance along the route in m, cross track distance in m).
        Cross track tells you how far off the route the coordinate is -
        check it before trusting the distance.
    """
    geojson.check_coords([lat, lon], "latlon",
                         "project_onto_route(lat, lon)")
    lon_nodes = route["longitude"].to_numpy()
    lat_nodes = route["latitude" ].to_numpy()
    along     = route.index.to_numpy(dtype=float)

    # local equirectangular projection, metres relative to the queried point.
    # latitude dependent scale, WGS84 (good to ~0.1% at these distances)
    phi = np.radians(lat)
    scale_lat = (111_132.92 - 559.82*np.cos(2*phi) + 1.175*np.cos(4*phi))
    scale_lon = (111_412.84*np.cos(phi) - 93.5*np.cos(3*phi)
                 + 0.118*np.cos(5*phi))
    px = (lon_nodes - lon) * scale_lon
    py = (lat_nodes - lat) * scale_lat

    ax, ay = px[:-1], py[:-1]          # segment start, relative to the point
    bx, by = px[1:],  py[1:]           # segment end
    dx, dy = bx - ax, by - ay

    seg_sq = dx*dx + dy*dy
    seg_sq[seg_sq == 0] = np.inf       # skip zero length segments
    # fraction along the segment of the closest approach, clamped to it
    t = np.clip(-(ax*dx + ay*dy) / seg_sq, 0.0, 1.0)
    cross = np.hypot(ax + t*dx, ay + t*dy)

    if heading is not None:
        off_course = np.abs(
            (route["azimuth"].to_numpy()[:-1] - heading + 180) % 360 - 180)
        cross = np.where(off_course <= heading_tol, cross, np.inf)
        if not np.isfinite(cross).any():
            raise ValueError(
                f"no route segment heads within {heading_tol:.0f}° "
                f"of {heading:.0f}°")

    if after is not None:
        cross = np.where(along[1:] >= after, cross, np.inf)
        if window is not None:
            cross = np.where(along[:-1] <= after + window, cross, np.inf)
        if not np.isfinite(cross).any():
            raise ValueError(
                f"no route segment left after {after:.0f}m"
                + (f" within a window of {window:.0f}m" if window else ""))

    i = int(np.argmin(cross))
    return float(along[i] + t[i] * (along[i+1] - along[i])), float(cross[i])
    
def truncate_route(route: pd.DataFrame, distance: float) -> pd.DataFrame:
    """Cut a route short at a given distance, adding an interpolated end node.
    Used for the shorter loop variants, which turn around earlier on the same
    road as the long loop.
    Args:
        route: df as provided by compile_route()
        distance: length of the truncated route in m, measured along the route
    Returns:
        df in the same format, last node exactly at index == distance
    """
    if not (0 < distance < route.index[-1]):
        raise ValueError(
            f"distance must be between 0 and {route.index[-1]:.0f}m "
            f"(is {distance})")

    keep = route.index <= distance
    out  = route[keep].copy()
    i    = out.index[-1]  # last node before the cut

    if i == distance:  # cut lands exactly on a node
        out.loc[i, ["azimuth", "distance"]] = float('NaN')
        return out

    # interpolate the end node between the bracketing nodes
    nxt  = route.index[len(out)]
    frac = (distance - i) / (nxt - i)
    end  = route.loc[i] + frac * (route.loc[nxt] - route.loc[i])
    for col in ("azimuth", "distance"):
        end[col] = float('NaN')
    for col in ("speed_route", "speed_limit"):
        end[col] = route.loc[i, col]  # node quantity, keep the current edge
    out.loc[distance] = end

    # the segment leading into the new end node is shorter than before
    delta = geojson.lonlat2angular([
        tuple(out.iloc[-2][["longitude", "latitude"]]),
        tuple(out.iloc[-1][["longitude", "latitude"]]),
    ])[0]
    out.loc[i, "azimuth"]  = delta[0]
    out.loc[i, "distance"] = delta[1]
    return out

def reverse_route(route: pd.DataFrame, drop_first: bool = True) -> pd.DataFrame:
    """Traverse a compiled route in the opposite direction.
    Loops are driven out and back along the same road, so the return leg is
    the outbound leg reversed.
    Args:
        route: df as provided by compile_route()
        drop_first: omit the first node of the reversed route. Use when
            appending to the outbound leg via stitch_routes(), where the
            turnaround point is already the outbound leg's last node -
            keeping it would create a zero-length segment with an
            undefined azimuth.
    Returns:
        df in the same format, first node at index 0
    """
    rev = route.iloc[::-1].copy()
    rev.index = route.index[-1] - route.index[::-1]

    # distance and azimuth describe the segment *ahead* of each node, so they
    # shift by one position when the direction is reversed
    dist = route["distance"].to_numpy()[:-1][::-1]
    azim = route["azimuth" ].to_numpy()[:-1][::-1]
    rev["distance"] = np.hstack([dist, float('NaN')])
    rev["azimuth"]  = np.hstack([(azim + 180.0) % 360.0, float('NaN')])
    # speed_route / speed_limit are node quantities (each node carries the
    # speed of the edge it was matched onto) and just travel with the nodes

    if drop_first:
        rev = rev.iloc[1:]
        rev.index = rev.index - rev.index[0]
    return rev

def stitch_routes(*routes: pd.DataFrame, max_gap: float = 100.0) -> pd.DataFrame:
    """Combine routes into one df. 2nd is appended to 1st and so on.
    Args:
        route <n>: n-th route to append to (n-1)-th route. 
            df as provided by compile_route().
        max_gap: warn if the distance between two routes exceeds this, in m.
            The default suits stage-to-stage joins, which are metres apart.
            A turnaround from reverse_route() legitimately leaves a gap of
            one full segment - pass the route's longest segment there.
    Returns:
        combined df
    """
    total = routes[0].copy()
    for route in routes[1:]:
        delta = geojson.lonlat2angular([
            tuple(total.iloc[-1][["longitude", "latitude"]]),
            tuple(route.iloc[ 0][["longitude", "latitude"]]),
        ])[0]
        if delta[1] > max_gap:
            lg.warning(
                f"gap of {delta[1]:.0f}m between routes - "
                f"are they in the right order and contiguous?")
        lg.info(f"inserting delta {delta[1]:.0f}m towards {delta[0]:.0f}°")
        # speed = np.nanmean([
        #     tuple(total.iloc[-2][["speed_route", "speed_limit"]]),
        #     tuple(route.iloc[ 0][["speed_route", "speed_limit"]]),
        # ], axis=0)

        total.loc[total.index[-1], "azimuth"]  = delta[0]
        total.loc[total.index[-1], "distance"] = delta[1]
        # total.loc[total.index[-1], "speed_route"] = speed[0]
        # total.loc[total.index[-1], "speed_limit"] = speed[1]

        route = route.copy()
        route.index = route.index + total.index[-1] + delta[1]
        lg.info(
            f"route was up to {total.index[-1]:.0f}m, "
            f"concat at {route.index[0]:.0f}m")
        total = pd.concat([total, route])

    pt1 = tuple(total.iloc[0][["longitude", "latitude"]])
    pt2 = tuple(total.iloc[-1][["longitude", "latitude"]])
    lg.info(
        f"total distance from {pt1} to {pt2} "
        f"is {total.index[-1]/1000:.3f}km")
    min_time = np.sum(total["distance"] / total["speed_route"][1:] * 3.6)
    lg.info((
        "altitude total is {:+4.0f}m up, "
        "{:+4.0f}m down for overall change of {:+4.0f}m")
        .format(*__altitude_up_down(tuple(total["altitude"]))))
    lg.info(
        f"expected minimum travel time: {min_time/60:.1f}min. "
        f"at {total.index[-1] / min_time * 3.6:.1f}km/h on average")
    return total


if __name__ == "__main__":
    from pathlib import Path
    import matplotlib.pyplot as plt

    from ser_strategy.route.plot_road import plot_road

    fp = paths.route_dir() / "day8_loop.geojson"
    out_dir = paths.compiled_dir()

    filt_dist = 1000 # m
    unit_dist =   10 # m

    def savgol_filter(altitude: np.ndarray):
        return sig.savgol_filter(altitude, filt_dist // unit_dist, 3)

    def butter_filter(altitude: np.ndarray):
        f_nyquist = 0.5 / unit_dist
        f_3dB = (1/filt_dist) / f_nyquist
        sos = sig.butter(N=4, Wn=f_3dB, output="sos")
        return sig.sosfiltfilt(sos, altitude)

    route = compile_route(fp, unit_dist, savgol_filter)
    print(route.info())

    plt.plot(route.index, route["altitude"])
    # plt.show()

    speeds = np.array(route[["speed_route", "speed_limit"]])
    # speeds = np.array(route[["altitude", "altitude"]])
    plot_road(route, speeds)
    plt.show()

    fp_out = out_dir / f"{fp.name}.pkl"
    if not(fp_out.exists()) or input(
            f"{fp_out} already exists, ok to overwrite? y/N: ") in ['y', 'Y']:
        with open(fp_out, 'wb') as file:
            route.to_pickle(file)
        lg.info(f"wrote {fp_out}")
