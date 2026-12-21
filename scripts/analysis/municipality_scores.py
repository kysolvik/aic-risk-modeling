#!/usr/bin/env python
"""Rank success rate across Brazilian municipalities for every model in the results table.

After Morello et al. 2020 (Ecol. Econ. 169, 106501), as we read it: municipalities are ranked by actual and
by predicted fire-affected area, and success = % of the municipalities in an actual quintile group that the
model puts in the same group (chance = 20%). Groups: top 20% and 60th-80th percentile.
Ranked by km² (like the paper's fire counts) and by % of municipality. Each platt_totals_region.py row is
scored on its own, then averaged. Municipalities with >= --min_inside of their area inside the RAISG
border count, on their pixels inside. Writes <out>.csv (per row) and <out>_by_municipality.csv.
Usage: municipality_scores.py [--min_inside 0.5]"""

import argparse
import multiprocessing as mp
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.features import rasterize

from aic_risk_modeling.eval.calibration import apply_platt
from aic_risk_modeling.eval.chips import basin_mask

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")]
from make_results_table import REF, ROWS  # noqa: E402
from platt_totals_region import row_scores  # noqa: E402
from score_region import CV, LABEL_DIR, Labels  # noqa: E402
from style import SHP  # noqa: E402

MUN_SHP = "../data/municipios/municipios.shp"
KEYS = ["arch", "fold_id", "stage", "year"]
G = {}    # shared with forked workers


def group(v):
    """Quintile group by rank: 4 = top 20%, 3 = 60th-80th percentile, ... 0 = bottom 20%."""
    rank = pd.Series(v).rank(method="first").to_numpy() - 1
    return (rank * 5 // len(v)).astype(int)


def success(pred, act):
    p, a = group(pred), group(act)
    return {"top20": 100 * np.mean(p[a == 4] == 4), "p60_80": 100 * np.mean(p[a == 3] == 3),
            "p60_80_or_higher": 100 * np.mean(p[a == 3] >= 3)}


def score_row(r):
    p = apply_platt(row_scores(r, G["labels"], G["inside"]), r["a"], r["b"]).astype(np.float64)
    y = G["labels"](r["year"]).astype(np.float64)
    m, z = G["z"] >= 0, G["z"]
    pred, act = (np.bincount(z[m], weights=w[m], minlength=len(G["mun"])) * G["px"] for w in (p, y))
    d = G["mun"].assign(pred_km2=pred, actual_km2=act, **{k: r[k] for k in KEYS})
    return d[d.keep].drop(columns="keep")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platt", default=f"{CV}/region_raisg/platt_totals.csv")
    ap.add_argument("--out", default=f"{CV}/region_raisg/municipality_scores")
    ap.add_argument("--min_inside", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8, help="about 1.5 GB each")
    a = ap.parse_args()

    proto = pd.read_csv(f"{CV}/protocol.csv")
    train = {r.fold_id: [int(t) for t in str(r.train_years).split(";")]
             for r in proto[proto.arch == REF].itertuples()}
    rows = [dict(r, train=train[r["fold_id"]]) for r in pd.read_csv(a.platt).to_dict("records")]
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    inside, _ = basin_mask(SHP, crs, tr, shape)
    g = gpd.read_file(MUN_SHP).to_crs(crs)
    z = rasterize(((geom, i) for i, geom in enumerate(g.geometry)), out_shape=shape, transform=tr,
                  fill=-1, dtype="int16")[inside]
    px = abs(tr.a * tr.e) / 1e6
    km2 = np.bincount(z[z >= 0], minlength=len(g)) * px
    frac = km2 / (g.area.to_numpy() / 1e6)
    mun = pd.DataFrame({"cd_mun": g.cd_mun, "nm_mun": g.nm_mun, "uf": g.sigla_uf, "area_in_km2": km2,
                        "inside_frac": frac, "keep": (frac >= a.min_inside) & (km2 > 0)})
    print(f"[municipalities] {(km2 > 0).sum()} touch the region, {mun.keep.sum()} kept "
          f"({km2[mun.keep].sum() / 1e6:.2f}M km²)", flush=True)
    labels = Labels(inside, tr)
    for y in sorted({y for r in rows for y in (r["year"], r["year"] - 1, *r["train"])}):
        labels(y)    # cache before forking
    G.update(labels=labels, inside=inside, z=z, mun=mun, px=px)
    with mp.get_context("fork").Pool(a.workers) as pool:
        long = pd.concat(pool.map(score_row, rows, chunksize=1))
    long.to_csv(a.out + "_by_municipality.csv", index=False, float_format="%.4f")

    out = []
    for k, d in long.groupby(KEYS, sort=False):
        w = {"km2": (d.pred_km2, d.actual_km2), "pct": (d.pred_km2 / d.area_in_km2, d.actual_km2 / d.area_in_km2)}
        out.append({**dict(zip(KEYS, k)), "n": len(d), "n_no_fire": int((d.actual_km2 == 0).sum()),
                    **{f"{by}_{m}": v for by, (p, t) in w.items() for m, v in success(p.to_numpy(), t.to_numpy()).items()}})
    out = pd.DataFrame(out)
    out.to_csv(a.out + ".csv", index=False, float_format="%.2f")
    names = {key: name for name, key, _ in ROWS}
    t = out.drop(columns=["fold_id", "year"]).groupby(["stage", "arch"], sort=False).mean(numeric_only=True)
    print(t.rename(index=names).sort_index(level=0, sort_remaining=False).round(1).to_string())
    print(out[out.arch == REF].drop(columns="arch").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
