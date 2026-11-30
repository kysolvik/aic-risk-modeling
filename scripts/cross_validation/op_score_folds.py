#!/usr/bin/env python
"""Score the operational backtest (op_make_folds.py) and fit its calibrators.

Usage: op_score_folds.py --check_labels out/label_mosaics_v5   # new labels vs --label_dir
       op_score_folds.py [--arch A ...] [--rescore]            # scores, pairs, variant table
       op_score_folds.py --calibrate [--lead 1] [--arch A ...]  # Platt on one lead + LOYO totals (default lead 2)"""

import argparse
import csv
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import cv_collect_results as cr
import op_make_folds as op

REPO = op.REPO
OUT_DIR = op.OUT_DIR
SCORES = os.path.join(OUT_DIR, "scores.csv")
PAIRS = os.path.join(OUT_DIR, "pairs.csv")
VARIANTS = os.path.join(OUT_DIR, "variants.csv")
CWD, NOCWD = "factored_v5cut_yeargain", "factored_v5cut_nocwd_yeargain"
CALIBRATE = os.path.join(REPO, "scripts", "analysis", "calibrated_year_totals.py")
PAPER_PLATT = "a 0.8088, b -1.9691"


def calibrator_path(arch, lead=2):
    tag = "" if lead == 2 else f"_lead{lead}"
    return os.path.join(REPO, "out", "operational", f"calibrator_platt_{arch}{tag}_cut2019_2025.npz")


def load_rows(archs=None):
    with open(op.PROTOCOL) as f:
        return [r for r in csv.DictReader(f) if not archs or r["arch"] in archs]


def label_diffs(a_dir, b_dir, years):
    """Per-year pixel disagreement between two label mosaic dirs."""
    import rasterio as rio
    out = []
    for y in years:
        pa, pb = (os.path.join(d, f"label_{y}.tif") for d in (a_dir, b_dir))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            out.append({"year": y, "note": "missing"})
            continue
        with rio.open(pa) as a, rio.open(pb) as b:
            if a.shape != b.shape or a.transform != b.transform:
                out.append({"year": y, "note": "different grid"})
                continue
            la, lb = a.read(1) > 0, b.read(1) > 0
        out.append({"year": y, "a": int(la.sum()), "b": int(lb.sum()), "diff": int((la != lb).sum()),
                    "note": ""})
    return pd.DataFrame(out)


def variant_table(scores, tol=cr.SKILL_TOL):
    """Lead-2 CWD vs noCWD per forecast year, plus the mean; |mean skill gap| < tol is a tie."""
    lead2 = scores[scores.lead == 2]
    wide = lead2.pivot(index="year", columns="arch", values=["pr_auc_skill", "logbias"])
    t = pd.DataFrame({"skill_cwd": wide["pr_auc_skill"][CWD], "skill_nocwd": wide["pr_auc_skill"][NOCWD],
                      "logbias_cwd": wide["logbias"][CWD], "logbias_nocwd": wide["logbias"][NOCWD]})
    t["dskill_cwd_minus_nocwd"] = t.skill_cwd - t.skill_nocwd
    d = t.dskill_cwd_minus_nocwd.mean()
    verdict = "tie" if abs(d) < tol else ("cwd" if d > 0 else "nocwd")
    n = int((np.sign(t.dskill_cwd_minus_nocwd) == np.sign(d)).sum())
    return t, {"mean_dskill": float(d), "verdict": verdict, "same_sign_years": n, "n_years": len(t)}


def score(rows, label_dir, rescore):
    cr.CHIP_SCORES_DIR = os.path.join(OUT_DIR, "scores")
    cache = pd.read_csv(SCORES) if os.path.exists(SCORES) and not rescore else pd.DataFrame()
    done = set() if cache.empty else set(zip(cache.arch, cache.fold_id, cache.year))
    clim = cr.Climatology(label_dir)
    pending = []
    for r in rows:
        for y in op.mk.parse_years(r["eval_years"]):
            if (r["arch"], r["fold_id"], y) in done:
                continue
            if not os.path.isdir(os.path.join(REPO, r["predict_root"], str(y), "chips")):
                pending.append(f"{r['arch']}/{r['fold_id']}/{y}")
                continue
            print(f"[score] {r['arch']}/{r['fold_id']} {y}", flush=True)
            # Persistence = the newest label at this fold's issue date, not label_{y-1}.
            rec = cr.score_protocol_year(r, y, None, clim, persist_year=int(r["train_years"].split(";")[-1]))
            cache = pd.concat([cache, pd.DataFrame([rec])], ignore_index=True)
            cache.sort_values(["arch", "fold_id", "year"]).to_csv(SCORES, index=False)
    if pending:
        print(f"[pending] no predictions yet ({len(pending)}): {' '.join(pending)}")
    return cache


def report(scores, rows):
    cols = ["pr_auc", "clim_pr_auc", "pr_auc_skill", "persist_skill", "chip_r", "within_chip_only", "logbias"]
    for arch, g in scores.groupby("arch"):
        lead2 = g[g.lead == 2].sort_values("year")
        print(f"\n{arch}, lead 2 (operational)\n" + lead2.set_index("year")[cols].round(3).to_string())
        print(f"mean skill {lead2.pr_auc_skill.mean():.3f}, mean |logbias| {lead2.logbias.abs().mean():.3f}")
    pairs = cr.pairs_table(scores, rows)
    if not pairs.empty:
        pairs.to_csv(PAIRS, index=False)
        print(f"wrote {os.path.relpath(PAIRS, REPO)}")
    if {CWD, NOCWD} <= set(scores.arch):
        t, v = variant_table(scores)
        t.to_csv(VARIANTS)
        print("\nCWD vs noCWD, lead 2\n" + t.round(3).to_string())
        print(f"mean dskill {v['mean_dskill']:+.3f}, {v['same_sign_years']}/{v['n_years']} same sign "
              f"-> {v['verdict']} (tolerance {cr.SKILL_TOL})")


def link_lead(arch, rows, lead=2, root=None):
    """Year -> chips symlink tree at one lead for calibrated_year_totals; returns (root, years)."""
    root = root or os.path.join(OUT_DIR, "by_year" if lead == 2 else f"by_year_lead{lead}", arch)
    os.makedirs(root, exist_ok=True)
    years = []
    for r in rows:
        if r["arch"] != arch:
            continue
        y = op.mk.parse_years(r["eval_years"])[lead - 1]    # eval_years = (lead 1, lead 2)
        target = os.path.join(REPO, r["predict_root"], str(y), "chips")
        if not os.path.isdir(target):
            raise SystemExit(f"{target} missing: download predictions first")
        link = os.path.join(root, str(y))
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(target, link)
        years.append(str(y))
    return root, years


def calibrate(rows, lead=2):
    for arch in sorted({r["arch"] for r in rows}):
        root, years = link_lead(arch, rows, lead)
        tag = "" if lead == 2 else f"_lead{lead}"
        out_csv = os.path.join(OUT_DIR, f"expected_actual_{arch}{tag}_platt_loyo.csv")
        print(f"\n[calibrate] {arch} on lead-{lead} {years[0]}..{years[-1]} (paper Platt: {PAPER_PLATT})", flush=True)
        subprocess.run([sys.executable, CALIBRATE, "--pred-root", root, "--fit-years", *years,
                        "--eval-years", *years, "--method", "platt", "--loyo",
                        "--save-calibrator", calibrator_path(arch, lead), "--out-csv", out_csv],
                       check=True, cwd=REPO)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", nargs="*", default=None, help="limit to these archs")
    ap.add_argument("--label_dir", default=cr.LABEL_DIR, help="labels for climatology and persistence")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--check_labels", default=None, metavar="DIR",
                    help="compare DIR's labels with --label_dir for 2018-2025 and exit")
    ap.add_argument("--calibrate", action="store_true", help="fit and save Platt per arch")
    ap.add_argument("--lead", type=int, default=2, choices=(1, 2), help="--calibrate: chips to fit on")
    a = ap.parse_args()

    if a.check_labels:
        d = label_diffs(a.check_labels, a.label_dir, range(2018, 2026))
        print(d.to_string(index=False))
        sys.exit(0 if "diff" in d and (d["diff"] == 0).all() else 1)
    rows = load_rows(a.arch)
    if a.calibrate:
        calibrate(rows, a.lead)
        return
    scores = score(rows, a.label_dir, a.rescore)
    if not scores.empty:
        report(scores, rows)


if __name__ == "__main__":
    main()
