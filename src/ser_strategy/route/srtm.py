"""SRTM height data. Moved here from strategy-private/route_geojson/srtmdata.py."""
from   array import array
import numpy as np
from   pathlib import Path
import zipfile

from ser_strategy import paths


N_cached = 5  # ~24.7MiB per file


_root = None


def srtm_root() -> Path:
    """The SRTM tile directory, checked on first use instead of on import:
    planning never needs it, only compiling a route does."""
    global _root
    if _root is None:
        root = paths.srtm_dir()
        if not root.is_dir() or not any(
                str(fp).endswith(".SRTMGL1.hgt.zip") for fp in root.iterdir()):
            raise ValueError(
                f"SRTM data directory '{root}' does not seem to contain "
                f"SRTM data")
        _root = root
    return _root


cache_data = []
def cache_info():
    """return tuple of [names, total size (array data only, in Bytes)]"""
    return (
        [x[0] for x in cache_data], 
        np.sum([x[1].nbytes for x in cache_data]),
    )


def get_filedata(tile: tuple) -> np.ndarray:
    """
    Return immutable np.ndarray of the 3601x3601 grid from a tile.
    Only works properly if you don't keep unnecessary references to the data
    that was returned here - otherwise gc cannot collect and cache size limit
    is useless. At ~25MB per tile, this might matter."""
    global cache_data
    tile_str = f"S{int(tile[0]):02}E{int(tile[1]):03}"
    filename_zip = tile_str + ".SRTMGL1.hgt.zip"
    filepath_zip = srtm_root() / filename_zip
    filename_hgt = tile_str + ".hgt"

    for idx, (name, data) in enumerate(cache_data):
        if name == tile_str:
            ret_data = data  # access before breaking list
            cache_data.insert(0, cache_data.pop(idx))
            # print(f"{tile_str}: cache hit at idx {idx}")
            break
    else:
        if not filepath_zip.exists():
            raise IndexError(f"tile {tile_str} not in dataset ({filepath_zip})")
        with zipfile.ZipFile(filepath_zip, "r") as zipf:
            content = zipf.read(filename_hgt)
        data = array('h')
        data.frombytes(content)
        data.byteswap()
        ret_data = np.asarray(data).reshape(3601, 3601)
        ret_data.flags.writeable = False

        cache_data.insert(0, (tile_str, ret_data))
        cache_data = cache_data[:N_cached]
        # print(f"{tile_str}: cache miss")


    # # return copy, since refencing even small parts of the original array data
    # # evidently prevents the entire struct from getting deallocated, at least
    # # for the flags.writeable=False data. Keeping the original data immutable
    # # is non-negotiable, accidental writes should be prevented.
    # return np.array(ret_data)
    # -> copy does not help gc to remove unused/unreferenced parts of array.
    # -> user responsibility (eww) to copy required subset and then unlink
    # original data
    return ret_data


def bilinear(heightmap: np.ndarray, coord: tuple):
    tile = np.floor(coord).astype(int)
    # coord = coord[-1::-1]; tile = tile[-1::-1]  # S sign()?
    mod_x, mod_y = (coord - tile)
    idx_x0 = np.floor(mod_x*3600).astype(int)
    idx_y0 = np.floor(mod_y*3600).astype(int)
    dx = (mod_x*3600) - idx_x0
    dy = (mod_y*3600) - idx_y0
    heights = (
        (heightmap[idx_x0+0, idx_y0+0], heightmap[idx_x0+1, idx_y0+0]),
        (heightmap[idx_x0+0, idx_y0+1], heightmap[idx_x0+1, idx_y0+1]))
    height = (
        + heights[0][0] * (1 - dx) * (1 - dy)
        + heights[1][0] * dx       * (1 - dy)
        + heights[0][1] * (1 - dx) * dy
        + heights[1][1] * dx       * dy)
    # print(f"coord = {coord}")
    # print(f"tile  = {tile}")
    # print(f"percent = ({mod_x}, {mod_y})")
    # print(f"index square = ({idx_x0}, {idx_y0}), ({idx_x0+1}, {idx_y0+1})")
    # print(f"dx dy = ({dx}, {dy})")
    # print(f"heights = {heights} (~{np.mean(heights):.2f})")
    # print(f"height = {height:.2f}")
    return height


def get_height(coordinates: np.ndarray, is_sorted=False):
    """coordinates: [(S, E), ...]. 
    is_sorted: skip efforts to make same-tile accesses consecutive."""
    if coordinates.shape == (1, ):
        coordinates = np.array([coordinates])
    if not coordinates.shape[1] == 2:
        raise ValueError("needs to be array of (S, E) pairs")
    
    tiles = np.floor(coordinates).astype(int)
    tiles.T[0] += 1  # S: southern coordinate specified as tile name

    if is_sorted:
        idx_ordered = range(len(coordinates))
    else:
        # get order to make all accesses to each tile consecutive
        coord_1d = [x[0]*100 + x[1] for x in tiles]
        idx_ordered = np.argsort(coord_1d, stable=True)
        # stable: assuming consecutive array of coordinates, 
        # should improve CPU cache hits
        # todo: evaluate performance penalty of "stable" itself?

    retvals = np.ones(len(coordinates), dtype=np.int16) * -32768
    for idx in idx_ordered:
        coord = coordinates[idx]
        tile = tiles[idx]
        heightmap = get_filedata(tile)

        retvals[idx] = bilinear(heightmap, coord)
    return retvals



if __name__ == "__main__":
    np.random.seed(0)
    S = np.random.uniform(34, 35, 20)
    # E = np.random.uniform(18, 19, 20)
    E = np.random.uniform(18, 25, 20)
    coords = np.vstack([S, E]).T
    # get_height(coords, is_sorted=False)

    path = [
        [18.420009,
        -34.009685,
        172],
        [18.424504,
        -34.009944,
        155],
        [18.422587,
        -34.006916,
        143],
        [18.425385,
        -34.00821,
        129],
        [18.413142,
        -34.005604,
        321],
        [18.406275,
        -34.005506,
        405],
        [18.412251,
        -33.99704,
        656],
    ]
    coords2 = np.array(path).T[1::-1].T
    heights2_src = np.array(path).T[2].T
    coords2.T[0] *= -1
    print(coords2)
    print(heights2_src)
    print(get_height(coords2))

    exit(0)
    import gc
    import matplotlib.pyplot as plt
    import time
    print(f"initial {cache_info()=}")
    t_profiling = [(time.monotonic(), "start")]
    get_filedata([23, 14])
    print(f"after 1 {cache_info()=}")
    t_profiling.append((time.monotonic(), "23 14 first"))
    get_filedata([23, 14])
    t_profiling.append((time.monotonic(), "23 14 second"))
    get_filedata([23, 15])
    t_profiling.append((time.monotonic(), "23 15"))
    get_filedata([23, 16])
    get_filedata([34, 17])
    get_filedata([34, 18])
    get_filedata([35, 18])
    t_profiling.append((time.monotonic(), "23 16..19"))
    get_filedata([23, 14])
    t_profiling.append((time.monotonic(), "23 14 third"))
    print(f"before re-access 18 {cache_info()=}")
    testdata = get_filedata([34, 18])
    print(f"after re-access 18  {cache_info()=}")
    print(f"{testdata[0, :10]}")
    try:
        testdata[0, 2] = 777
        print(f"{testdata[0, :10]}")
        print(f"modified returned data, this should be impossible")
    except ValueError:
        pass  # good.

    # tile = (34, 18)  # north capetown
    # cape_town = get_filedata(tile)
    # x = np.linspace(tile[1], tile[1]+1, 3601)
    # y = np.linspace(tile[0]-1, tile[0], 3601)
    # X, Y = np.meshgrid(x, y)
    # Z = cape_town

    # # Plot
    # fig = plt.figure(figsize=(8, 6))
    # ax = fig.add_subplot(111, projection='3d')

    # surf = ax.plot_surface(
    #     X, Y, Z,
    #     cmap='viridis',
    #     edgecolor='none'
    # )

    # ax.set_xlabel('°E')
    # ax.set_ylabel('°S')
    # ax.set_zlabel('Value')

    # fig.colorbar(surf, shrink=0.5, aspect=10)
    # ax.invert_yaxis()
    # plt.show()

    cape_town_square = [[-33.75, +18.30], [-34.15, +18.8]]  # (°N, °E)
    S_range = (33.75, 34.15)  # (34.03, 34.12) (Constantiaberg only)
    E_range = (18.30, 18.80)  # (18.36, 18.42) (Constantiaberg only)
    tile_north=(34, 18)
    tile_south=(35, 18)

    tile = tile_north
    data = get_filedata(tile)
    S = np.linspace(tile[0]-1, tile[0], 3601)
    E = np.linspace(tile[1], tile[1]+1, 3601)
    E_idx = np.where((E > E_range[0]) & (E < E_range[1]))[0]
    S_idx = np.where((S > S_range[0]) & (S < S_range[1]))[0]
    # test performance hit when copy + delete now unused
    gc.collect()  # gc before -> only for cleaner profiling
    t_profiling.append((time.monotonic(), "before copy"))
    data_north  = np.array(data[np.ix_(S_idx, E_idx)])
    del data
    # gc.collect()
    t_profiling.append((time.monotonic(), "after copy"))
    E_north, S_north = np.meshgrid(E[E_idx], S[S_idx])

    tile = tile_south
    data = get_filedata(tile)
    S = np.linspace(tile[0]-1, tile[0], 3601)
    E = np.linspace(tile[1], tile[1]+1, 3601)
    E_idx = np.where((E > E_range[0]) & (E < E_range[1]))[0]
    S_idx = np.where((S > S_range[0]) & (S < S_range[1]))[0]
    gc.collect()  # only for cleaner profiling
    t_profiling.append((time.monotonic(), "before referencing"))
    data_south  = data[np.ix_(S_idx, E_idx)]
    # gc.collect()
    t_profiling.append((time.monotonic(), "after  referencing"))
    # conclusion: gc.collect() always takes ~10..25ms ._.
    # not sure if memory is actually freed (cannot track 25MB effectively)
    E_south, S_south = np.meshgrid(E[E_idx], S[S_idx])
    print(f"max. elevation (south): {np.max(data_south):.0f}m.Ü.M.")
    # gurke = data  # prevent gc.collect()ing data variable

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(E_north, S_north, data_north,
    cmap='viridis', edgecolor='none')
    surf = ax.plot_surface(E_south, S_south, data_south,
    cmap='viridis', edgecolor='none')

    ax.invert_yaxis()
    ax.set_proj_type("ortho")
    ax.set_xlabel('°E')
    ax.set_ylabel('°S')
    ax.set_zlabel('m.Ü.M.')
    fig.colorbar(surf, shrink=0.5, aspect=10)

    t_profiling = np.array(t_profiling, dtype=object).T
    for dt, name in zip(np.diff(t_profiling[0]), t_profiling[1, 1:]):
        print(f"{dt*1000:>8.3f}ms for {name}")
    plt.show()

