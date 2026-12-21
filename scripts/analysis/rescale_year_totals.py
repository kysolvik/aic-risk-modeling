#!/usr/bin/env python
"""Quick check: replace a model's yearly total with a separate year model's, keeping its spatial pattern.

Year model for a fold: total(Y) = N * sigmoid(mean over train years of logit(burned fraction) + gamma(Y)), with
the fold's own frozen gamma (SOI + last year's burn, fit on 2002 - last train year). One log-odds shift per
year makes the deflated scores sum to that total, so the ranking of pixels within a year cannot change.
1) MTSViT and factored, fwdpair_2022, on 2022-23 (validation; the 2024-25 test years are not used).
2) The year model's totals alone on all five folds' validation years, next to the factored model's own totals.
Whole RAISG region, union4 labels. Writes out/cv/region_raisg/rescale_year_totals{,_folds}.csv
Usage: rescale_year_totals.py"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio
from scipy.optimize import brentq

from aic_risk_modeling.eval.calibration import deflate
from aic_risk_modeling.eval.chips import basin_mask
from aic_risk_modeling.eval.metrics import pr_auc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "figures")]
from make_results_table import REF  # noqa: E402
from score_region import CV, LABEL_DIR, Labels, mosaic  # noqa: E402
from style import SHP  # noqa: E402
from t62_mae import NLAT, NLON, t62_cells  # noqa: E402

MODELS = {"MTSViT": "mtsvit_v3p_union4_gamma", "Factored": REF}
YEARS = (2022, 2023)
W = 10.0    # pos_weight of every model here
G = {}


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def year_total(frac, n, last_train, years):
    g = json.load(open(f"{CV}/gamma/gamma_v3_patched_bd_2002_burn_fwdpair_{last_train + 1}.json"))
    train = g["centering"]["center_years"]
    assert max(train) == last_train and max(g["fit"]["fit_years"]) == last_train
    level = np.mean([logit(frac[t]) for t in train])
    return {y: n * sigmoid(level + g["per_year_offset"][str(y)]) for y in years}


def run(task):
    """One model-year: deflated scores, and the same scores shifted to the target total."""
    name, y, target = task
    q = np.clip(mosaic(f"{CV}/preds/{MODELS[name]}/fwdpair_2022/{y}/preds_out.tif", G["tr"],
                       G["inside"].shape)[G["inside"]], 0, 1)
    p = np.clip(deflate(q.astype(np.float64), W), 1e-9, 1 - 1e-9)
    # solve the shift on a fine histogram, then one exact correction
    z = logit(p)
    h, e = np.histogram(z, bins=20000)
    mid = (e[1:] + e[:-1]) / 2
    d = brentq(lambda s: (h * sigmoid(mid + s)).sum() - target, -5, 5)
    r = sigmoid(z + d)
    d += (target - r.sum()) / (r * (1 - r)).sum()
    r = sigmoid(z + d)
    lab = G["labels"](y)
    cell = lambda v: np.bincount(G["cell"], weights=v, minlength=NLON * NLAT)    # noqa: E731
    act = cell(lab.astype(float))
    k = np.bincount(G["cell"], minlength=NLON * NLAT) > 0
    kha = G["px"] / 10
    return dict(model=name, year=y, shift=d, A=lab.sum(), E_orig=p.sum(), E_rescaled=r.sum(), pr_auc=pr_auc(lab, q),
                t62_mae_orig=np.abs(cell(p) - act)[k].mean() * kha, t62_mae_rescaled=np.abs(cell(r) - act)[k].mean() * kha)


def main():
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    inside, _ = basin_mask(SHP, crs, tr, shape)
    n, px = int(inside.sum()), abs(tr.a * tr.e) / 1e6
    labels = Labels(inside, tr)
    G.update(tr=tr, inside=inside, labels=labels, cell=t62_cells(inside, tr)[0], px=px)
    act = {y: float(labels(y).sum()) for y in range(2013, 2024)}
    frac = {y: a / n for y, a in act.items()}

    target = year_total(frac, n, 2021, YEARS)
    with mp.get_context("fork").Pool(4) as pool:
        d = pd.DataFrame(pool.map(run, [(m, y, target[y]) for m in MODELS for y in YEARS], chunksize=1))
    assert np.allclose(d.E_rescaled, d.year.map(target), rtol=1e-3)
    for c in ("A", "E_orig", "E_rescaled"):
        d[c] *= px / 1e3    # thousand km2
    d.to_csv(f"{CV}/region_raisg/rescale_year_totals.csv", index=False, float_format="%.4f")
    print(d.round(3).to_string(index=False))
    for m, s in d.groupby("model", sort=False):
        s = s.set_index("year")
        print(m, "2023/2022 ratio:", {c: round(s[c][2023] / s[c][2022], 3) for c in ("A", "E_orig", "E_rescaled")})

    platt = pd.read_csv(f"{CV}/region_raisg/platt_totals.csv")
    pairs = pd.read_csv(f"{CV}/region_raisg/protocol_folds_pairs.csv")
    platt, pairs = platt[platt.arch == REF], pairs[(pairs.arch == REF) & pairs.ref.isna()]
    rows = []
    for f in range(2018, 2023):
        t = year_total(frac, n, f - 1, (f, f + 1))
        const = n * sigmoid(np.mean([logit(frac[y]) for y in range(2013, f)]))
        for y in (f, f + 1):
            e = platt[(platt.fold_id == f"fwdpair_{f}") & (platt.year == y)].E_platt.iloc[0]
            rows.append(dict(fold=f, year=y, actual=act[y], year_model=t[y], train_mean=const, factored_platt=e))
    r = pd.DataFrame(rows)
    r[["actual", "year_model", "train_mean", "factored_platt"]] *= px / 1e3
    # Level correction like the Platt fits: mean log(actual / total) over the fold-years of the OTHER years
    for c in ("year_model", "train_mean"):
        r[c + "_cal"] = [v * np.exp(np.log(r.actual / r[c])[r.year != y].mean()) for v, y in zip(r[c], r.year)]
    r.to_csv(f"{CV}/region_raisg/rescale_year_totals_folds.csv", index=False, float_format="%.3f")
    print(r.round(0).to_string(index=False))
    cols = ["year_model", "train_mean", "year_model_cal", "train_mean_cal", "factored_platt"]
    print("RMSE, thousand km2:", {c: round(float(np.sqrt(((r[c] - r.actual) ** 2).mean())), 1) for c in cols})
    a, b = r.iloc[::2].reset_index(), r.iloc[1::2].reset_index()
    ch = pd.DataFrame({c: b[c] / a[c] for c in ["actual", "year_model", "train_mean", "factored_platt"]})
    ch["factored_deflated"] = pairs.sort_values("fold_id").R_E.to_numpy()
    print("Second/first year of each fold:\n", ch.round(2).to_string())
    print("Mean |log ratio error|:", {c: round(float(np.abs(np.log(ch[c] / ch.actual)).mean()), 3) for c in ch if c != "actual"})


if __name__ == "__main__":
    main()
