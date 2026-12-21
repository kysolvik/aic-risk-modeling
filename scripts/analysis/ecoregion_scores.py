#!/usr/bin/env python
"""Ecoregion R² and RMSE of fire-affected area for every model in the results table.

Each (model, fold, year) row of platt_totals_region.py is scored on its own: its mosaic, calibrated with
that row's Platt fit (a, b: never fit on the scored year), is averaged over RESOLVE ecoregions and compared
with that year's labels. R² is against the 1:1 line and RMSE is in percentage points of ecoregion area,
over ecoregions with >= --min_area km² inside the region, each ecoregion counting once (as in
make_ecoregion_error_figure.py). make_results_table.py --ecoregion <out>.csv averages the per-row scores;
predictions are never averaged across years before scoring.
Writes <out>.csv (one row per model/fold/year) and <out>_by_ecoregion.csv.
Usage: ecoregion_scores.py     # full region (RAISG border), out/cv/region_raisg
       ecoregion_scores.py --shp ../data/Limites_RAISG_2025/Lim_Biogeografico.shp \\
           --platt out/cv/region_biome/platt_totals.csv --out out/cv/region_biome/ecoregion_scores"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio

from aic_risk_modeling.eval.calibration import apply_platt
from aic_risk_modeling.eval.chips import basin_mask

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "figures")]
from make_ecoregion_error_figure import ecoregion_grid, load_ecoregions  # noqa: E402
from make_results_table import REF  # noqa: E402
from make_risk_figure_2024 import r2_one_to_one  # noqa: E402
from platt_totals_region import row_scores  # noqa: E402
from score_region import CV, LABEL_DIR, Labels  # noqa: E402
from style import ECOREGION_SHP, SHP  # noqa: E402

G = {}    # shared with forked workers


def score_row(r):
    """Predicted and actual % of every ecoregion for one row."""
    p = apply_platt(row_scores(r, G["labels"], G["inside"]), r["a"], r["b"]).astype(np.float64)
    e = p.sum()
    if abs(e / r["E_platt"] - 1) > 1e-4:
        raise ValueError(f"{r['arch']} {r['fold_id']} {r['year']}: total {e:.0f} != platt csv {r['E_platt']:.0f}")
    y = G["labels"](r["year"])
    pred, act = (np.bincount(G["z"], weights=w, minlength=len(G["n"])) for w in (p, y.astype(np.float64)))
    k = G["n"] > 0
    return pd.DataFrame({"arch": r["arch"], "fold_id": r["fold_id"], "stage": r["stage"], "year": r["year"],
                         "ecoregion": G["names"][k], "area_km2": G["n"][k] * G["px"],
                         "pred_pct": 100 * pred[k] / G["n"][k], "actual_pct": 100 * act[k] / G["n"][k]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", default=SHP, help="region outline, must match --platt")
    ap.add_argument("--platt", default=f"{CV}/region_raisg/platt_totals.csv", help="platt_totals_region.py CSV for the same region")
    ap.add_argument("--out", default=f"{CV}/region_raisg/ecoregion_scores", help="output prefix")
    ap.add_argument("--eco_shp", default=ECOREGION_SHP)
    ap.add_argument("--min_area", type=float, default=5000)
    ap.add_argument("--workers", type=int, default=6, help="about 1.5 GB each")
    a = ap.parse_args()

    proto = pd.read_csv(f"{CV}/protocol.csv")
    train = {r.fold_id: [int(t) for t in str(r.train_years).split(";")]
             for r in proto[proto.arch == REF].itertuples()}
    rows = [dict(r, train=train[r["fold_id"]]) for r in pd.read_csv(a.platt).to_dict("records")]
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    inside, _ = basin_mask(a.shp, crs, tr, shape)
    g = load_ecoregions(a.eco_shp, crs)
    z = ecoregion_grid(g, inside, tr)[inside]
    labels = Labels(inside, tr)
    for y in sorted({y for r in rows for y in (r["year"], r["year"] - 1, *r["train"])}):
        labels(y)    # cache before forking
    G.update(labels=labels, inside=inside, z=z, n=np.bincount(z, minlength=len(g)),
             names=g.ECO_NAME.to_numpy(), px=abs(tr.a * tr.e) / 1e6)

    with mp.get_context("fork").Pool(a.workers) as pool:
        long = pd.concat(pool.map(score_row, rows, chunksize=1))
    big = long[long.area_km2 >= a.min_area]
    out = [{"arch": k[0], "fold_id": k[1], "stage": k[2], "year": k[3], "n_ecoregions": len(d),
            "eco_r2": r2_one_to_one(d.pred_pct, d.actual_pct),
            "eco_rmse_pp": float(np.sqrt(((d.pred_pct - d.actual_pct) ** 2).mean()))}
           for k, d in big.groupby(["arch", "fold_id", "stage", "year"], sort=False)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(out).to_csv(a.out + ".csv", index=False)
    long.to_csv(a.out + "_by_ecoregion.csv", index=False, float_format="%.5f")
    print(f"[ecoregion_scores] wrote {a.out}.csv: {len(out)} rows, {out[0]['n_ecoregions']} ecoregions")


if __name__ == "__main__":
    main()
