#!/usr/bin/env python
"""Re-score the CV / final predictions on only the pixels inside a region: the full region (RAISG
border, default) or e.g. the Amazon biome.

Same scores as cv_collect_results.py (pixel PR-AUC, deflated yearly totals, climatology and
last-year references, year-pair ratios), from the preds_out.tif mosaics instead of chips. Writes
protocol_scores / protocol_{folds,final}_pairs / single_fold_scores.csv into --out_dir, so
make_results_table.py --cv_dir <out_dir> builds the region's table. Runs without local mosaics are
skipped and listed. --check scores every chip pixel instead and compares with out/cv (no files written).
Usage: score_region.py                      # full region -> out/cv/region_raisg
       score_region.py --shp ../data/Limites_RAISG_2025/Lim_Biogeografico.shp --out_dir out/cv/region_biome
       score_region.py --check"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio

from aic_risk_modeling.eval.calibration import deflate
from aic_risk_modeling.eval.chips import basin_mask, chip_pairs
from aic_risk_modeling.eval.metrics import pr_auc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cross_validation"))
from cv_collect_results import pair_metrics  # noqa: E402
from make_results_table import REF, ROWS  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
from style import SHP  # noqa: E402

CV = "out/cv"
LABEL_DIR = "out/label_mosaics_v3p_union4"
SINGLE_FOLD, SINGLE_YEARS = "fwdpair_2022", (2022, 2023)    # archs trained on that fold only


def mosaic(path, tr, shape):
    with rio.open(path) as s:
        if not s.transform.almost_equals(tr, precision=0.1) or s.shape != shape:
            raise ValueError(f"{path} is not on the label grid")
        return s.read(1)


def chip_footprint(chips_dir, tr, shape):
    """Every pixel covered by a prediction chip."""
    out = np.zeros(shape, bool)
    for p, _ in chip_pairs(chips_dir):
        with rio.open(p) as s:
            t, (h, w) = s.transform, s.shape
        r, c = round((t.f - tr.f) / tr.e), round((t.c - tr.c) / tr.a)
        out[r:r + h, c:c + w] = True
    return out


class Labels:
    """Region pixels of the label mosaics, cached by year."""

    def __init__(self, inside, tr, label_dir=LABEL_DIR):
        self.inside, self.tr, self.dir, self._y = inside, tr, label_dir, {}

    def __call__(self, y):
        if y not in self._y:
            m = mosaic(os.path.join(self.dir, f"label_{y}.tif"), self.tr, self.inside.shape)
            self._y[y] = m[self.inside] > 0
        return self._y[y]


def score_year(path, year, pos_weight, labels):
    q = np.clip(mosaic(path, labels.tr, labels.inside.shape)[labels.inside], 0, 1)
    y = labels(year)
    return {"pr_auc": pr_auc(y, q), "prevalence": float(y.mean()), "A": float(y.sum()),
            "E_defl": float(deflate(q.astype(np.float64), pos_weight).sum())}


def ref_scores(year, train, labels):
    """Fire history (train-year burn frequency) and past-year references."""
    y = labels(year)
    clim = sum(labels(t).astype(np.float32) for t in train) / len(train)
    last = labels(year - 1).astype(np.float32)
    return {"clim_pr_auc": pr_auc(y, clim), "clim_E": float(clim.sum(dtype=np.float64)),
            "persist_pr_auc": pr_auc(y, last), "persist_E": float(last.sum(dtype=np.float64))}


G = {}    # shared with forked workers


def run_task(t):
    """("model", path, year, pos_weight) or ("ref", year, train years)."""
    s = score_year(*t[1:], G["labels"]) if t[0] == "model" else ref_scores(*t[1:], G["labels"])
    print("[score_region]", *t[1:3], f"PR-AUC {s.get('pr_auc', s.get('clim_pr_auc')):.4f}", flush=True)
    return s


def run_tasks(tasks, labels, years, workers):
    """{task: scores}; labels are cached before forking so workers share them."""
    for y in sorted(years):
        labels(y)
    G["labels"] = labels
    with mp.get_context("fork").Pool(workers) as pool:
        return dict(zip(tasks, pool.map(run_task, tasks, chunksize=1)))


def pairs(scores):
    out = []
    for (arch, fid), g in scores.groupby(["arch", "fold_id"]):
        a, b = g.sort_values("year").itertuples(index=False)
        for ref, col in (("", "E_defl"), ("clim", "clim_E"), ("persist", "persist_E")):
            out.append({"arch": arch, "fold_id": fid, "stage": a.stage, "years": f"{a.year}-{b.year}",
                        "ref": ref, **pair_metrics(a.A, b.A, getattr(a, col), getattr(b, col))})
    return pd.DataFrame(out)


def check(scores, single):
    """Largest relative difference from the published chip-based scores."""
    worst = 0.0
    for got, name, fold, cols in (
            (scores, "protocol_scores", "fold_id", ["pr_auc", "prevalence", "A", "E_defl", "clim_pr_auc",
                                                    "clim_E", "persist_pr_auc", "persist_E"]),
            (single.rename(columns={"E_defl": "E"}), "single_fold_scores", "fold",
             ["pr_auc", "prevalence", "A", "E"])):
        m = got.merge(pd.read_csv(f"{CV}/{name}.csv"), on=["arch", fold, "year"], suffixes=("", "_ref"))
        if len(m) != len(got):
            raise SystemExit(f"{name}: only {len(m)} of {len(got)} rows have a published score")
        d = {c: float((m[c] / m[f"{c}_ref"] - 1).abs().max()) for c in cols}
        print(f"[score_region] check {name}, {len(m)} rows, max relative difference:",
              {c: f"{v:.1e}" for c, v in d.items()})
        worst = max(worst, *d.values())
    print("[score_region] check", "OK" if worst < 1e-3 else "FAILED")
    return worst < 1e-3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shp", default=SHP, help="region outline; default the full region (RAISG border)")
    ap.add_argument("--out_dir", default=None, help="default out/cv/region_raisg; required with --shp")
    ap.add_argument("--workers", type=int, default=5, help="about 2 GB each")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.shp != SHP and not (a.check or a.out_dir):
        ap.error("--shp needs --out_dir")
    a.out_dir = a.out_dir or f"{CV}/region_raisg"

    proto = pd.concat([pd.read_csv(f"{CV}/protocol.csv"), pd.read_csv(f"{CV}/protocol_talk.csv")])
    archs = [key for _, key, kind in ROWS if kind == "arch" and key]
    proto = proto[proto.arch.isin(archs) & proto.stage.isin(["folds", "final"])]
    multi = set(proto[proto.fold_id == "fwdpair_2018"].arch)
    with rio.open(f"{LABEL_DIR}/label_2022.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    if a.check:
        inside = chip_footprint(f"{CV}/preds/{REF}/{SINGLE_FOLD}/2022/chips", tr, shape)
    else:
        inside, _ = basin_mask(a.shp, crs, tr, shape)
    print(f"[score_region] {inside.sum():,} pixels, {inside.sum() * abs(tr.a * tr.e) / 1e12:.3f}M km²")
    labels, todo, rows, single, missing = Labels(inside, tr), [], [], [], []
    for r in proto.itertuples():
        for year in map(int, str(r.eval_years).split(";")):
            is_single = r.arch not in multi
            if is_single and (r.fold_id != SINGLE_FOLD or year not in SINGLE_YEARS):
                continue
            path = f"{CV}/preds/{r.arch}/{r.fold_id}/{year}/preds_out.tif"
            if not os.path.exists(path):
                missing.append(f"{r.arch}/{r.fold_id}/{year}")
                continue
            train = tuple(int(t) for t in str(r.train_years).split(";"))
            todo.append((r, year, is_single, ("model", path, year, float(r.pos_weight)), ("ref", year, train)))
    tasks = [t[3] for t in todo] + list(dict.fromkeys(t[4] for t in todo if not t[2]))
    years = {t[1] for t in todo} | {y for t in todo if not t[2] for y in (t[1] - 1, *t[4][2])}
    res = run_tasks(tasks, labels, years, a.workers)
    for r, year, is_single, model, ref in todo:
        if is_single:
            single.append({"arch": r.arch, "fold": r.fold_id, "year": year, **res[model]})
        else:
            rows.append({"arch": r.arch, "fold_id": r.fold_id, "stage": r.stage, "year": year, **res[model],
                         **res[ref]})
    if missing:
        print(f"[score_region] no local mosaic for {len(missing)} runs: {' '.join(missing)}")
    scores, single = pd.DataFrame(rows), pd.DataFrame(single)
    if a.check:
        sys.exit(0 if check(scores, single) else 1)
    os.makedirs(a.out_dir, exist_ok=True)
    scores.to_csv(f"{a.out_dir}/protocol_scores.csv", index=False)
    single.rename(columns={"E_defl": "E"}).to_csv(f"{a.out_dir}/single_fold_scores.csv", index=False)
    p = pairs(scores)
    for stage in ("folds", "final"):
        p[p.stage == stage].to_csv(f"{a.out_dir}/protocol_{stage}_pairs.csv", index=False)
    print(f"[score_region] wrote {a.out_dir}/*.csv")


if __name__ == "__main__":
    main()
