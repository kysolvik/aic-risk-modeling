#!/usr/bin/env python
"""ROC-AUC, share of fire in the riskiest and the lowest-risk area, and Brier skill for every model in the
results table.

Each (model, fold, year) row of platt_totals_region.py is scored on its own over every region pixel;
make_results_table.py --pixel <out> averages the rows. ROC-AUC and capture use the raw scores. Brier uses
each row's Platt fit (never fit on the scored year); its skill is relative to fire history, calibrated the
same way, on the same fold-year. low1pct_* = the area forecast below 1% probability, and its share of fire.
Usage: pixel_scores.py     # full region (RAISG border), out/cv/region_raisg
       pixel_scores.py --shp ../data/Limites_RAISG_2025/Lim_Biogeografico.shp \\
           --platt out/cv/region_biome/platt_totals.csv --out out/cv/region_biome/pixel_scores.csv"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio

from aic_risk_modeling.eval.calibration import apply_platt
from aic_risk_modeling.eval.chips import basin_mask
from aic_risk_modeling.eval.metrics import roc_auc, top_area_capture

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_results_table import REF  # noqa: E402
from platt_totals_region import row_scores  # noqa: E402
from score_region import CV, LABEL_DIR, SHP, Labels  # noqa: E402

TOP, LOW = 0.10, (0.25, 0.50)    # shares of area
G = {}    # shared with forked workers


def score_row(r):
    q, y = row_scores(r, G["labels"], G["inside"]), G["labels"](r["year"])
    p = apply_platt(q, r["a"], r["b"])
    if abs(p.sum(dtype=np.float64) / r["E_platt"] - 1) > 1e-4:
        raise ValueError(f"{r['arch']} {r['fold_id']} {r['year']}: total does not match the platt csv")
    top, *low = top_area_capture(y, q, [TOP, *(1 - f for f in LOW)])
    safe = p < 0.01
    return {**{k: r[k] for k in ("arch", "fold_id", "stage", "year")}, "roc_auc": roc_auc(y, q),
            "top10_capture": top,
            **{f"low{100 * f:.0f}_capture": 1 - v for f, v in zip(LOW, low)},
            "low1pct_area": float(safe.mean()), "low1pct_fire": float((safe & y).sum() / y.sum()),
            "brier": float(np.mean((p - y) ** 2, dtype=np.float64))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", default=SHP, help="region outline, must match --platt")
    ap.add_argument("--platt", default=f"{CV}/region_raisg/platt_totals.csv")
    ap.add_argument("--out", default=f"{CV}/region_raisg/pixel_scores.csv")
    ap.add_argument("--workers", type=int, default=4, help="about 1.5 GB each")
    a = ap.parse_args()

    proto = pd.read_csv(f"{CV}/protocol.csv")
    train = {r.fold_id: [int(t) for t in str(r.train_years).split(";")]
             for r in proto[proto.arch == REF].itertuples()}
    rows = [dict(r, train=train[r["fold_id"]]) for r in pd.read_csv(a.platt).to_dict("records")]
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    inside, _ = basin_mask(a.shp, crs, tr, shape)
    labels = Labels(inside, tr)
    for y in sorted({y for r in rows for y in (r["year"], r["year"] - 1, *r["train"])}):
        labels(y)    # cache before forking
    G.update(labels=labels, inside=inside)
    with mp.get_context("fork").Pool(a.workers) as pool:
        d = pd.DataFrame(pool.map(score_row, rows, chunksize=1))
    ref = d[d.arch == "clim"].set_index(["fold_id", "year"]).brier
    d["brier_skill"] = 1 - d.brier / ref.loc[list(zip(d.fold_id, d.year))].to_numpy()
    d.to_csv(a.out, index=False)
    print(f"[pixel_scores] wrote {a.out}: {len(d)} rows, {int(inside.sum()):,} pixels")


if __name__ == "__main__":
    main()
