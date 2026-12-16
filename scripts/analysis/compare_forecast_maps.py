"""Compare calibrated forecast mosaics for one year: basin totals, block-scale agreement, top-decile overlap.

Usage: compare_forecast_maps.py name=preds_out.tif [name=preds_out.tif ...] [--calibrator NPZ]"""

import argparse
import itertools

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask, block_nanmean

SHP = "../data/Limites_RAISG_2025/Lim_Raisg.shp"
CALIBRATOR = "out/cv/calibrator_platt_cv2018_2023.npz"


def load(path, cal, pos_weight, ref=None):
    import rasterio as rio
    with rio.open(path) as s:
        q = np.clip(s.read(1).astype(np.float64), 0, 1)
        grid = (s.transform, s.crs, s.shape)
    if ref is not None and (grid[0] != ref[0] or grid[2] != ref[2]):
        raise ValueError(f"{path} is not on the same grid as the first mosaic")
    return to_prob(q, pos_weight, None, cal), grid


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", metavar="NAME=TIF")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--block", type=int, default=16, help="block size in px for agreement (16 ~ 7.4 km)")
    ap.add_argument("--shp", default=SHP)
    a = ap.parse_args()

    cal = load_calibrator(a.calibrator)
    maps, ref, inside = {}, None, None
    for item in a.preds:
        name, path = item.split("=", 1)
        p, grid = load(path, cal, a.pos_weight, ref)
        if ref is None:
            ref = grid
            inside, _ = basin_mask(a.shp, grid[1], grid[0], grid[2])
        maps[name] = np.where(inside, p, np.nan)

    covered = np.logical_and.reduce([np.isfinite(m) for m in maps.values()])
    print(f"{'model':<24} {'basin frac':>10} {'covered px':>11}")
    for name, m in maps.items():
        print(f"{name:<24} {np.nanmean(m):10.4f} {int(np.isfinite(m).sum()):11d}")

    blocks = {n: block_nanmean(np.where(covered, m, np.nan), a.block) for n, m in maps.items()}
    print(f"\npairwise, {a.block}-px blocks: pearson r, mean |diff| (pp), ratio of totals, top-10% overlap")
    for (n1, b1), (n2, b2) in itertools.combinations(blocks.items(), 2):
        ok = np.isfinite(b1) & np.isfinite(b2)
        x, y = b1[ok], b2[ok]
        r = np.corrcoef(x, y)[0, 1]
        top1, top2 = x >= np.quantile(x, 0.9), y >= np.quantile(y, 0.9)
        overlap = (top1 & top2).sum() / top1.sum()
        print(f"  {n1} vs {n2}: r {r:.3f}, |diff| {np.mean(np.abs(x - y)) * 100:.3f}, "
              f"ratio {x.mean() / y.mean():.3f}, top10 {overlap:.2f}")


if __name__ == "__main__":
    main()
