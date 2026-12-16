#!/usr/bin/env python
"""Compare operational backtest Platt fits on lead-2, lead-1 and pooled fold-years.

Fits use every pixel via per-fold-year logit histograms (cached), not the 5M subsample. Held-out
scores drop all of a year's fold-years from the fit, so pooled never sees that year's labels.
Usage: compare_platt_leads.py --arch A [--forecast_tifs 2027=path ...]"""

import argparse
import csv
import glob
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from calibrated_year_totals import chip_key, read_pair

EPS = 1e-6    # as eval.calibration._PROB_EPS
ZMAX = np.log((1 - EPS) / EPS)
EDGES = np.arange(-ZMAX, ZMAX + 0.01, 0.01)
Z = (EDGES[:-1] + EDGES[1:]) / 2
PROTOCOL = "out/operational/cv/protocol.csv"
PAPER = (0.80875237, -1.96914932)
RAW_PROBE = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def to_logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(s):
    return 1 / (1 + np.exp(-s))


def chip_hist(paths):
    p, y = read_pair(*paths)
    z = to_logit(p.astype(np.float64))
    pos = np.histogram(z[y > 0], EDGES)[0]
    return pos, np.histogram(z[y == 0], EDGES)[0]


def fold_year_hist(pool, chips_dir):
    pairs = []
    for out in sorted(glob.glob(os.path.join(chips_dir, "out_*.tif"))):
        pairs.append((out, os.path.join(chips_dir, f"mask_{chip_key(out)}.tif")))
    pos, neg = np.zeros(len(Z), np.int64), np.zeros(len(Z), np.int64)
    for a, b in pool.imap_unordered(chip_hist, pairs, chunksize=32):
        pos += a
        neg += b
    return pos, neg


def load_hists(arch, cache):
    """{(year, lead): (pos, neg)} over the arch's fold-years."""
    hists, keys = {}, []
    if os.path.exists(cache):
        d = np.load(cache)
        for k in d.files:
            y, lead, kind = k.split("_")
            hists.setdefault((int(y), int(lead)), {})[kind] = d[k]
        return {k: (v["pos"], v["neg"]) for k, v in hists.items()}
    save = {}
    with mp.Pool(8) as pool, open(PROTOCOL) as f:
        for r in csv.DictReader(f):
            if r["arch"] != arch:
                continue
            last_train = int(r["train_years"].split(";")[-1])
            for y in map(int, r["eval_years"].split(";")):
                lead = y - last_train
                pos, neg = fold_year_hist(pool, os.path.join(r["predict_root"], str(y), "chips"))
                hists[y, lead] = (pos, neg)
                save[f"{y}_{lead}_pos"], save[f"{y}_{lead}_neg"] = pos, neg
                print(f"[hist] {y} lead {lead}: {neg.sum() + pos.sum():,} px, base {pos.sum() / (neg.sum() + pos.sum()):.4f}",
                      flush=True)
    np.savez(cache, **save)
    return hists


def fit_binned(pos, neg, iters=50):
    """Unregularized logistic regression of labels on logit(p), by Newton on the histogram."""
    n, w = pos + neg, np.array([0.8, -2.0])
    keep = n > 0
    z, pos, n = Z[keep], pos[keep].astype(float), n[keep].astype(float)
    X = np.stack([z, np.ones_like(z)], 1)
    for _ in range(iters):
        p = sigmoid(X @ w)
        step = np.linalg.solve((X.T * (n * p * (1 - p))) @ X, X.T @ (pos - n * p))
        w = w + step
        if np.abs(step).max() < 1e-10:
            break
    return tuple(w)


def pool(hists, keys):
    return sum(hists[k][0] for k in keys), sum(hists[k][1] for k in keys)


def score(ab, pos, neg):
    """(expected, actual, mean log loss) of Platt (a, b) on one histogram."""
    p = sigmoid(ab[0] * Z + ab[1])
    n = pos.sum() + neg.sum()
    ll = -(pos @ np.log(p) + neg @ np.log1p(-p)) / n
    return float((pos + neg) @ p), int(pos.sum()), float(ll)


def jackknife_se(hists, keys, years):
    th = np.array([fit_binned(*pool(hists, [k for k in keys if k[0] != y])) for y in years])
    return np.sqrt((len(years) - 1) / len(years) * ((th - th.mean(0)) ** 2).sum(0))


def forecast_fraction(tif, ab):
    import rasterio as rio
    from aic_risk_modeling.eval.chips import basin_mask
    from style import SHP
    with rio.open(tif) as s:
        q = s.read(1).astype(np.float64)
        crs, tr, shape = s.crs, s.transform, s.shape
    m, _ = basin_mask(SHP, crs, tr, shape)
    return float(sigmoid(ab[0] * to_logit(q[m]) + ab[1]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--forecast_tifs", nargs="*", default=[], metavar="YEAR=TIF")
    a = ap.parse_args()
    out = "out/operational/cv"
    hists = load_hists(a.arch, f"{out}/platt_hist_{a.arch}.npz")
    sets = {"lead2": [k for k in hists if k[1] == 2], "lead1": [k for k in hists if k[1] == 1],
            "pooled": list(hists)}

    fits = {name: fit_binned(*pool(hists, keys)) for name, keys in sets.items()}
    rows = []
    for name, keys in sets.items():
        years = sorted({k[0] for k in keys})
        se = jackknife_se(hists, keys, years)
        rows.append(dict(fit=name, a=fits[name][0], a_se=se[0], b=fits[name][1], b_se=se[1],
                         years=f"{years[0]}-{years[-1]}", n_foldyears=len(keys)))
    rows.append(dict(fit="paper", a=PAPER[0], b=PAPER[1], years="2018-2023"))
    print("\nFull fits (se = delete-one-year jackknife)\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    fits["paper"] = PAPER

    probe = pd.DataFrame({n: sigmoid(ab[0] * to_logit(np.array(RAW_PROBE)) + ab[1]) for n, ab in fits.items()},
                         index=pd.Index(RAW_PROBE, name="raw"))
    print("\nCalibrated probability at raw p\n" + probe.round(4).to_string())

    # Held-out: every fit excludes the target year's labels at both leads.
    recs = []
    for target in sorted(hists):
        y, lead = target
        for name, keys in sets.items():
            ab = fit_binned(*pool(hists, [k for k in keys if k[0] != y]))
            e, act, ll = score(ab, *hists[target])
            recs.append(dict(year=y, lead=lead, fit=name, expected=e, actual=act, logloss=ll,
                             log_ratio=np.log(act / e)))
        e, act, ll = score(PAPER, *hists[target])
        recs.append(dict(year=y, lead=lead, fit="paper", expected=e, actual=act, logloss=ll,
                         log_ratio=np.log(act / e)))
    df = pd.DataFrame(recs)
    df.to_csv(f"{out}/platt_compare_{a.arch}.csv", index=False)
    for lead in (2, 1):
        d = df[df.lead == lead]
        print(f"\nHeld-out log(actual/expected), lead {lead} targets\n" +
              d.pivot(index="year", columns="fit", values="log_ratio").round(3).to_string())
        print(d.groupby("fit").agg(bias=("log_ratio", "mean"),
                                   rmse=("log_ratio", lambda v: float(np.sqrt((v ** 2).mean()))),
                                   mae=("log_ratio", lambda v: float(v.abs().mean())),
                                   logloss=("logloss", "mean")).round(5).to_string())

    for spec in a.forecast_tifs:
        year, tif = spec.split("=")
        print(f"\nBasin forecast fraction {year}: " +
              ", ".join(f"{n} {forecast_fraction(tif, ab):.4f}" for n, ab in fits.items()))


if __name__ == "__main__":
    main()
