#!/usr/bin/env python
"""Fit a fold's gamma on only the chips whose centre lies inside a region (cv_make_folds recipe).

Same recipe as the v3p yeargain folds (MCD64 target, burn-weighted, fit 2002-2012 + fold train
years, centred on the train years, emitted through 2026); the chip-weighted climatology, the burn
weights AND the basin prev-burn term all come from the region's chips only.
--check refits on every chip and must reproduce the existing fold gamma exactly.
Usage: fit_region_gamma.py --region out/region_masks/lim_biogeografico_v3p.npz --tag biogeo
           [--fold fwdpair_2022] [--check]"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "cross_validation"))
import cv_make_folds as cmf  # noqa: E402
from aic_risk_modeling.eval import year_offset as fyo  # noqa: E402

PANEL = os.path.join(REPO, "out", "target_panel", "panel.parquet")


def chip_centres_inside(panel, region_npz):
    """md_ids whose centre pixel is inside the region raster."""
    rm = np.load(region_npz)
    mask, x0, y0, px = rm["mask"], float(rm["x0"]), float(rm["y0"]), float(rm["px"])
    chips = panel.groupby("md_id")[["md_x", "md_y"]].first()
    col = np.floor((chips.md_x.to_numpy(np.float64) - x0) / px).astype(int)
    row = np.floor((y0 - chips.md_y.to_numpy(np.float64)) / px).astype(int)
    ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    if not ok.all():
        raise SystemExit(f"{(~ok).sum()} chip centres fall outside the region grid")
    return chips.index[mask[row, col] > 0]


def _max_diff(a, b):
    """Max abs difference between two JSON docs of the same shape; inf if they differ otherwise."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max([_max_diff(a[k], b[k]) for k in a] or [0.0]) if a.keys() == b.keys() else np.inf
    if isinstance(a, list) and isinstance(b, list):
        return max([_max_diff(x, y) for x, y in zip(a, b)] or [0.0]) if len(a) == len(b) else np.inf
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) if a is not None and b is not None else np.inf
    return 0.0 if a == b else np.inf


def fit(panel_path, fold, train_years):
    d = fyo.load_target_panel(panel_path, target=cmf.GAMMA_KW["target"], space=cmf.GAMMA_KW["space"],
                              emit_through=cmf.GAMMA_LONG["emit_through"])
    d = d[d.year >= cmf.GAMMA_LONG["fit_start"]]
    return cmf.make_gamma(d, fold, train_years)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, help="npz from build_region_mask.py")
    ap.add_argument("--tag", required=True, help="suffix for the fold name, e.g. biogeo")
    ap.add_argument("--fold", default="fwdpair_2022")
    ap.add_argument("--panel", default=PANEL)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    origin = int(args.fold.split("_")[-1])
    train_years = list(range(2013, origin))

    if args.check:
        ref = os.path.join(cmf.GAMMA_DIR, f"gamma_{cmf.gamma_stem(args.fold)}.json")
        with tempfile.TemporaryDirectory() as tmp:
            cmf.GAMMA_DIR = tmp
            fit(args.panel, args.fold, train_years)
            with open(os.path.join(tmp, os.path.basename(ref))) as f:
                got = json.load(f)
        cmf.GAMMA_DIR = os.path.join(cmf.OUT_DIR, "gamma")
        with open(ref) as f:
            want = json.load(f)
        diff = _max_diff(got, want)
        if diff > 1e-12:
            raise SystemExit(f"CHECK FAILED: all-chip refit != {os.path.relpath(ref, REPO)} (max |diff| {diff})")
        print(f"check OK: all-chip refit == {os.path.relpath(ref, REPO)} (max |diff| {diff:.1e})")

    panel = pd.read_parquet(args.panel)
    keep = chip_centres_inside(panel, args.region)
    sub_path = os.path.join(os.path.dirname(args.panel), f"panel_{args.tag}.parquet")
    panel[panel.md_id.isin(keep)].to_parquet(sub_path)
    print(f"{len(keep)} of {panel.md_id.nunique()} chips inside -> {os.path.relpath(sub_path, REPO)}")

    name = f"{args.fold}_{args.tag}"
    info = fit(sub_path, name, train_years)
    out = os.path.join(cmf.GAMMA_DIR, f"gamma_{cmf.gamma_stem(name)}.json")
    with open(out) as f:
        doc = json.load(f)
    doc["fit"]["region"] = {"npz": os.path.relpath(args.region, REPO), "rule": "chip centre inside",
                            "n_chips": int(len(keep)), "panel": os.path.relpath(sub_path, REPO)}
    with open(out, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {os.path.relpath(out, REPO)}  b_soi {info['b_soi']:.4f}  b_prev {info['b_prev']}  "
          f"terms {info['terms']}  gs: {cmf.gamma_gs(name)}")


if __name__ == "__main__":
    main()
