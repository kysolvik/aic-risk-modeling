#!/usr/bin/env python
"""Rasterize a region outline onto the chip grid -> npz for the trainer's "region_mask" key.

The grid comes from a predict/label mosaic (default: union4 label mosaic, which chips land on
exactly). Also prints, per chip of a reference prediction set, how much of it is inside.
Usage: build_region_mask.py --shp ../data/Limites_RAISG_2025/Lim_Biogeografico.shp \\
           --out out/region_masks/lim_biogeografico_v3p.npz"""

import argparse
import glob
import os

import numpy as np
import rasterio as rio

from aic_risk_modeling.eval.chips import basin_mask

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GRID = os.path.join(REPO, "out", "label_mosaics_v3p_union4", "label_2022.tif")
REF_CHIPS = os.path.join(REPO, "out", "cv", "preds", "factored_v3p_union4_monthlyattn_wide_yeargain",
                         "fwdpair_2022", "2022", "chips")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default=GRID, help="GeoTIFF whose CRS + transform + shape define the grid")
    ap.add_argument("--ref_chips", default=REF_CHIPS, help="dir of mask_*.tif chips for the summary")
    args = ap.parse_args()

    with rio.open(args.grid) as src:
        crs, T, shape = src.crs, src.transform, src.shape
    if T.b != 0 or T.d != 0 or T.a != -T.e:
        raise SystemExit(f"grid must be north-up with square pixels, got {T}")
    inside, _ = basin_mask(args.shp, crs, T, shape)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, mask=inside.astype(np.uint8), x0=T.c, y0=T.f, px=T.a,
                        crs_wkt=crs.to_wkt(), shp=os.path.basename(args.shp))
    print(f"wrote {args.out}: {shape}, {int(inside.sum()):,} px inside, px {T.a:.5f} m")

    paths = sorted(glob.glob(os.path.join(args.ref_chips, "mask_*.tif")))
    if paths:
        frac = []
        for p in paths:
            with rio.open(p) as c:
                t, (h, w) = c.transform, c.shape
            col, row = round((t.c - T.c) / T.a), round((t.f - T.f) / T.e)
            frac.append(inside[row:row + h, col:col + w].mean())
        frac = np.array(frac)
        print(f"ref chips {len(frac)}: any inside {(frac > 0).sum()}, all inside {(frac == 1).sum()}, "
              f"none {(frac == 0).sum()}")


if __name__ == "__main__":
    main()
