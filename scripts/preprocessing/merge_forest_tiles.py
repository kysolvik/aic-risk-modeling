"""Stitch Earth Engine's split exports of export_mapbiomas_forest_463m.py back into one
forest_<year>.tif per year on the label grid (EE writes forest_<year><row>-<col>.tif tiles,
row/col = 10-digit pixel offsets, no dash after the year). EE pads the export region by one pixel
on every side (8706 x 7426), so a year comes out as one full tile plus 2-px slivers.

Each tile is placed by its pixel offset on the reference grid and cropped to it; offsets must be
whole pixels and every grid pixel must be covered exactly once, else nothing is written.
CRS: EE writes SR-ORG:6974 into the GeoTIFF as sinusoidal on the WGS84 ellipsoid, while our
mosaics carry the MODIS sphere (R=6371007.181) because pyproj has no SR-ORG:6974. Both come
from the same EE computation (every export passes crs='SR-ORG:6974'), so only the Earth-model
parameters may differ; the output carries the reference CRS.
Usage: python merge_forest_tiles.py TILE_DIR [--out out/forest_mapbiomas_463m]
                                    [--ref out/label_mosaics_v3p_union4/label_2023.tif]"""

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import rasterio as rio

NODATA = 255
TILE_RE = re.compile(r'^forest_(\d{4})(\d{10})-(\d{10})\.tif$')
EARTH_KEYS = {'datum', 'ellps', 'R', 'a', 'b', 'towgs84'}


def same_projection(c1, c2):
    """Equal projection parameters, ignoring the Earth model (see module docstring)."""
    strip = lambda c: {k: v for k, v in c.to_dict().items() if k not in EARTH_KEYS}
    return strip(c1) == strip(c2)


def merge_year(paths, ref):
    out = np.full(ref.shape, NODATA, np.uint8)
    hits = np.zeros(ref.shape, np.uint8)
    rt = ref.transform
    for p in sorted(paths):
        with rio.open(p) as s:
            t = s.transform
            if (t.a, t.b, t.d, t.e) != (rt.a, rt.b, rt.d, rt.e):
                raise ValueError(f'{p}: pixel size/rotation differs from the reference grid')
            if not same_projection(s.crs, ref.crs):
                raise ValueError(f'{p}: CRS {s.crs.to_dict()} != reference {ref.crs.to_dict()}')
            col = (t.c - rt.c) / rt.a
            row = (t.f - rt.f) / rt.e
            if abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6:
                raise ValueError(f'{p}: offset ({row}, {col}) is not a whole pixel')
            r0, c0 = int(round(row)), int(round(col))
            h, w = s.shape
            # intersection of the tile with the grid, in grid and tile pixel coordinates
            gr0, gc0 = max(r0, 0), max(c0, 0)
            gr1, gc1 = min(r0 + h, ref.height), min(c0 + w, ref.width)
            if gr1 <= gr0 or gc1 <= gc0:
                continue    # a padding-only sliver
            arr = s.read(1)[gr0 - r0:gr1 - r0, gc0 - c0:gc1 - c0]
            out[gr0:gr1, gc0:gc1] = arr
            hits[gr0:gr1, gc0:gc1] += 1
    if not (hits == 1).all():
        raise ValueError(f'coverage: {(hits == 0).sum()} px missing, {(hits > 1).sum()} px overlapped')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tile_dir')
    ap.add_argument('--out', default='out/forest_mapbiomas_463m')
    ap.add_argument('--ref', default='out/label_mosaics_v3p_union4/label_2023.tif')
    a = ap.parse_args()

    by_year = defaultdict(list)
    for p in glob.glob(os.path.join(a.tile_dir, 'forest_*.tif')):
        m = TILE_RE.match(os.path.basename(p))
        if m:
            by_year[int(m.group(1))].append(p)
    if not by_year:
        raise SystemExit(f'no forest_<year><row>-<col>.tif tiles in {a.tile_dir}')

    os.makedirs(a.out, exist_ok=True)
    with rio.open(a.ref) as ref:
        for year in sorted(by_year):
            arr = merge_year(by_year[year], ref)
            prof = dict(driver='GTiff', height=ref.height, width=ref.width, count=1, dtype='uint8',
                        crs=ref.crs, transform=ref.transform, nodata=NODATA, compress='deflate',
                        tiled=True, blockxsize=256, blockysize=256)
            dst = os.path.join(a.out, f'forest_{year}.tif')
            with rio.open(dst, 'w', **prof) as d:
                d.write(arr, 1)
            valid = arr != NODATA
            print(f'{dst}: {len(by_year[year])} tiles, {valid.mean():.1%} covered, '
                  f'{(arr[valid] >= 50).mean():.1%} of covered px >= 50% forest')


if __name__ == '__main__':
    main()
