"""Score fwdpair_2022 runs on 2022-23 chips against one label set, optionally inside a region.

For the target / region variants of the paper model (run_target_region_train.sh):
  * labels come from the mask_*.tif chips of --label_arch (predict writes each config's own target,
    so the paper model's chips hold union4 and the MCD64 run's chips hold MCD64);
  * --region (npz from build_region_mask.py, label-mosaic grid) keeps only pixels inside it.
Every model is scored on exactly the same pixels / blocks. PR-AUC per block size: score = mean of
the block's (inside) pixels, label = any (inside) pixel burned; with --region a block counts only
if >= half its pixels are inside. One seed per run: PR-AUC gaps < ~0.02 are not results.
Usage: score_target_region_variants.py --models NAME=ARCH ... --label_arch ARCH
           [--region out/region_masks/lim_biogeografico_v3p.npz] [--out_csv CSV]"""

import argparse
import csv
import glob
import os

import numpy as np
import rasterio as rio
from sklearn.metrics import average_precision_score

PREDS_ROOT = "out/cv/preds"
KM_PER_PIXEL = 0.463312716528


def region_reader(npz_path):
    """chip transform + shape -> bool inside-mask for the chip (outside the grid = outside)."""
    z = np.load(npz_path)
    mask, x0, y0, px = z["mask"].astype(bool), float(z["x0"]), float(z["y0"]), float(z["px"])

    def read(tr, shape):
        col, row = (tr.c - x0) / px, (y0 - tr.f) / px
        if abs(col - round(col)) > 1e-3 or abs(row - round(row)) > 1e-3 or abs(tr.a - px) > 1e-6:
            raise ValueError(f"chip at {tr.c}, {tr.f} is not on the region grid")
        r0, c0 = int(round(row)), int(round(col))
        out = np.zeros(shape, bool)
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + shape[0], mask.shape[0]), min(c0 + shape[1], mask.shape[1])
        if re > rs and ce > cs:
            out[rs - r0:re - r0, cs - c0:ce - c0] = mask[rs:re, cs:ce]
        return out
    return read


def pool(score, label, inside, b):
    """(score, label, keep) per b x b block: inside-pixel mean, any inside burn, >= half inside."""
    h, w = score.shape
    if h % b or w % b:
        raise ValueError(f"chip {score.shape} not divisible by block {b}")
    sh = (h // b, b, w // b, b)
    n_in = inside.reshape(sh).sum(axis=(1, 3))
    s = np.where(inside, score, 0).reshape(sh).sum(axis=(1, 3))
    y = (label & inside).reshape(sh).any(axis=(1, 3))
    keep = n_in * 2 >= b * b
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s / np.maximum(n_in, 1))[keep], y[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, metavar="NAME=ARCH")
    ap.add_argument("--label_arch", required=True, help="arch whose mask_*.tif chips are the labels")
    ap.add_argument("--region", default=None, help="region npz (build_region_mask.py); default all chip px")
    ap.add_argument("--fold", default="fwdpair_2022")
    ap.add_argument("--years", default="2022,2023")
    ap.add_argument("--blocks", default="1,4,16,64")
    ap.add_argument("--preds_root", default=PREDS_ROOT)
    ap.add_argument("--out_csv", default=None)
    a = ap.parse_args()
    years = [int(y) for y in a.years.split(",")]
    blocks = [int(b) for b in a.blocks.split(",")]
    models = [m.partition("=")[::2] for m in a.models]
    in_region = region_reader(a.region) if a.region else None

    # chips = label arch's masks; every model must have the same chip
    chips = []
    for y in years:
        d = os.path.join(a.preds_root, a.label_arch, a.fold, str(y), "chips")
        found = sorted(glob.glob(os.path.join(d, "mask_*.tif")))
        if not found:
            raise SystemExit(f"no mask_*.tif in {d}")
        chips += [(y, os.path.basename(p)[len("mask_"):], p) for p in found]
    for name, arch in models:
        for y in years:
            d = os.path.join(a.preds_root, arch, a.fold, str(y), "chips")
            missing = [c for yy, c, _ in chips if yy == y
                       and not os.path.exists(os.path.join(d, "out_" + c))]
            if missing:
                raise SystemExit(f"{name}: {len(missing)} chips missing in {d} (e.g. out_{missing[0]})")
    print(f"[score] labels from {a.label_arch}; {len(chips)} chips {years}; "
          f"region {os.path.basename(a.region) if a.region else 'all chip pixels'}")

    labels, insides = [], []
    for _, _, p in chips:
        with rio.open(p) as m:
            lab = m.read(1)
            inside = in_region(m.transform, lab.shape) if in_region else np.ones(lab.shape, bool)
        if (lab < 0).any():
            inside &= lab >= 0
        labels.append(lab > 0)
        insides.append(inside)
    n_in = sum(int(i.sum()) for i in insides)
    print(f"[score] {n_in:,} pixels scored ({n_in * KM_PER_PIXEL ** 2:,.0f} km² over {len(years)} yr)")

    rows = []
    for name, arch in models:
        acc = {b: ([], []) for b in blocks}
        for (y, c, _), lab, inside in zip(chips, labels, insides):
            with rio.open(os.path.join(a.preds_root, arch, a.fold, str(y), "chips", "out_" + c)) as s:
                score = s.read(1).astype(np.float32)
            for b in blocks:
                sc, yb = pool(score, lab, inside, b)
                acc[b][0].append(sc)
                acc[b][1].append(yb)
        for b in blocks:
            s, yb = np.concatenate(acc[b][0]), np.concatenate(acc[b][1])
            rows.append(dict(model=name, arch=arch, block=b, km=round(b * KM_PER_PIXEL, 2),
                             n=int(yb.size), prevalence=float(yb.mean()),
                             pr_auc=float(average_precision_score(yb, s))))

    names = [n for n, _ in models]
    print(f"\n{'block':>7} {'km':>6} {'prev':>6}  " + "  ".join(f"{n:>12}" for n in names))
    for b in blocks:
        r = {x["model"]: x for x in rows if x["block"] == b}
        print(f"{b:>5}px {b * KM_PER_PIXEL:>6.2f} {r[names[0]]['prevalence']:>6.3f}  "
              + "  ".join(f"{r[n]['pr_auc']:>12.3f}" for n in names))
    if a.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[score] wrote {a.out_csv}")


if __name__ == "__main__":
    main()
