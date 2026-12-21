#!/usr/bin/env python
"""Platt-calibrated yearly totals for every model in the results table, one shared procedure.

For each model, each validation row (fold, year) is calibrated by a Platt fit (sigmoid(a*logit(p)+b),
on the raw scores) pooled over that model's validation rows of the OTHER years; test rows (final_all
2024/25) use the fit on all validation rows. Fit pixels: a uniform sample of --n_fit per row (seed
fixed per row). Totals sum the calibrated probabilities over every region pixel. Fire history
(train-year burn frequency) and past year (label Y-1) are calibrated the same way on the reference
model's rows. Writes <out>: arch, fold_id, stage, year, A, E_platt, a, b, fit_years.
make_results_table.py --platt <out> turns it into RMSE columns.
Usage: platt_totals_region.py     # full region (RAISG border) -> out/cv/region_raisg/platt_totals.csv
       platt_totals_region.py --shp ../data/Limites_RAISG_2025/Lim_Biogeografico.shp --out out/cv/region_biome/platt_totals.csv
       platt_totals_region.py --all_tiles --out out/cv/platt_totals.csv    # every chip pixel"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio

from aic_risk_modeling.eval.calibration import apply_platt, fit_platt
from aic_risk_modeling.eval.chips import basin_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_results_table import REF, ROWS  # noqa: E402
from score_region import CV, LABEL_DIR, SHP, SINGLE_FOLD, Labels, chip_footprint, mosaic  # noqa: E402

REFS = ("clim", "persist")


def row_scores(r, labels, inside):
    """Region-pixel scores for one (arch, fold, year) row."""
    if r["arch"] == "clim":
        return sum(labels(t).astype(np.float32) for t in r["train"]) / len(r["train"])
    if r["arch"] == "persist":
        return labels(r["year"] - 1).astype(np.float32)
    path = f"{CV}/preds/{r['arch']}/{r['fold_id']}/{r['year']}/preds_out.tif"
    return np.clip(mosaic(path, labels.tr, inside.shape)[inside], 0, 1)


G = {}    # shared with forked workers


def sample(i):
    r, n = G["rows"][i], int(G["inside"].sum())
    q, y = row_scores(r, G["labels"], G["inside"]), G["labels"](r["year"])
    idx = np.random.default_rng([i, r["year"]]).choice(n, size=min(G["n_fit"], n), replace=False)
    return q[idx], y[idx], float(y.sum())


def fit(use):
    return fit_platt(np.concatenate([G["fit"][j][0] for j in use]), np.concatenate([G["fit"][j][1] for j in use]))


def total(task):
    i, (pa, pb) = task
    return float(apply_platt(row_scores(G["rows"][i], G["labels"], G["inside"]), pa, pb).sum(dtype=np.float64))


def pmap(f, items, workers):
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(f, items, chunksize=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", default=SHP, help="region outline; default the full region (RAISG border)")
    ap.add_argument("--all_tiles", action="store_true", help="every chip pixel instead of --shp")
    ap.add_argument("--out", default=None, help="default out/cv/region_raisg/platt_totals.csv")
    ap.add_argument("--workers", type=int, default=5, help="about 2 GB each")
    ap.add_argument("--n_fit", type=int, default=1_000_000, help="fit pixels sampled per row")
    a = ap.parse_args()
    if not a.out and (a.all_tiles or a.shp != SHP):
        ap.error("--shp and --all_tiles need --out")
    a.out = a.out or f"{CV}/region_raisg/platt_totals.csv"

    proto = pd.concat([pd.read_csv(f"{CV}/protocol.csv"), pd.read_csv(f"{CV}/protocol_talk.csv")])
    archs = [key for _, key, kind in ROWS if kind == "arch" and key]
    proto = proto[proto.arch.isin(archs) & proto.stage.isin(["folds", "final"])]
    multi = set(proto[proto.fold_id == "fwdpair_2018"].arch)
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    if not a.all_tiles:
        inside, _ = basin_mask(a.shp, crs, tr, shape)
    else:
        inside = chip_footprint(f"{CV}/preds/{REF}/{SINGLE_FOLD}/2022/chips", tr, shape)
    n_px = int(inside.sum())
    print(f"[platt] {n_px:,} pixels", flush=True)
    labels = Labels(inside, tr)

    rows = []
    for r in proto[proto.arch.isin(multi)].itertuples():
        train = [int(t) for t in str(r.train_years).split(";")]
        for year in map(int, str(r.eval_years).split(";")):
            if not os.path.exists(f"{CV}/preds/{r.arch}/{r.fold_id}/{year}/preds_out.tif"):
                continue
            for arch in (r.arch, *(REFS if r.arch == REF else ())):
                rows.append({"arch": arch, "fold_id": r.fold_id, "stage": r.stage, "year": year, "train": train})

    for y in sorted({y for r in rows for y in (r["year"], r["year"] - 1, *r["train"])}):
        labels(y)    # cache before forking
    G.update(rows=rows, labels=labels, inside=inside, n_fit=a.n_fit)

    # Pass 1: fit samples + actual totals.
    G["fit"] = pmap(sample, range(len(rows)), a.workers)
    print(f"[platt] sampled {len(rows)} rows", flush=True)

    # Pass 2: Platt per row (LOYO for validation, all validation rows for test), region totals.
    uses = []
    for r in rows:
        val = [j for j, o in enumerate(rows) if o["arch"] == r["arch"] and o["stage"] == "folds"]
        uses.append(tuple(j for j in val if rows[j]["year"] != r["year"]) if r["stage"] == "folds" else tuple(val))
    keys = list(dict.fromkeys(uses))
    cals = dict(zip(keys, pmap(fit, keys, a.workers)))
    totals = pmap(total, [(i, cals[u]) for i, u in enumerate(uses)], a.workers)
    out = []
    for r, u, (_, _, act), e in zip(rows, uses, G["fit"], totals):
        pa, pb = cals[u]
        out.append({"arch": r["arch"], "fold_id": r["fold_id"], "stage": r["stage"], "year": r["year"],
                    "A": act, "E_platt": e, "a": pa, "b": pb,
                    "fit_years": ";".join(sorted({str(rows[j]["year"]) for j in u}))})
        print(f"[platt] {r['arch']} {r['fold_id']} {r['year']}: a {pa:.3f} b {pb:.3f} E/A {e / act:.3f}", flush=True)
    # Rows grouped by model, as listed in the table.
    order = {k: n for n, k in enumerate(dict.fromkeys(r["arch"] for r in rows))}
    out.sort(key=lambda o: order[o["arch"]])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"[platt] wrote {a.out}")


if __name__ == "__main__":
    main()
