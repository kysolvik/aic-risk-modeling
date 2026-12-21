"""Final results table: temporal validation (10 fold-years, 2018-2023) and test (2024, 2025).

Main table <out>.md, models with all five folds:
  PR-AUC             mean of the per-year pixel PR-AUCs
  ROC-AUC            --pixel <csv> (pixel_scores.py): mean of the per-year values
  change error       pre-registered (notes/cv_preregistration.md): mean |log R_E - log R_A| over the
                     consecutive-year pairs whose burned area changed by >= 1.25x
  total RMSE         yearly fire-affected area. --platt <csv> (platt_totals_region.py): after each model's
                     own Platt fit, never on the scored year; without it, after one level factor
  ecoregion R², RMSE --ecoregion <csv> (ecoregion_scores.py): scored per fold-year, then averaged
Supplement <out>_supplement.md adds the models trained on the 2022-23 fold only, on PR-AUC, and
(--pixel) the share of fire in the riskiest 10% and the lowest-risk 50% of area and the Brier skill against fire history.
<out>.csv also keeps the level-adjusted and unadjusted RMSE. Cells are blank where a model was not
trained or scored; nothing is filled in from other folds.
Default region: the full region = inside the RAISG border. Reads <cv_dir>/{protocol_scores,protocol_folds_pairs,protocol_final_pairs,single_fold_scores}.csv."""

import argparse

import numpy as np
import pandas as pd

REF = "factored_v3p_union4_monthlyattn_wide_yeargain"
# (name, arch or reference column, kind)
ROWS = [("Random", "prevalence", "ref"),
        ("Past year", "persist", "ref"),
        ("Fire history", "clim", "ref"),
        ("Embeddings-only MLP", "mlp_v3p_union4_embonly_2018start", "arch"),
        ("MLP", "mlp_v3p_union4_flat", "arch"),
        ("LSTM", "lstm_v3p_union4", "arch"),
        ("U-Net", "unet_v3p_union4", "arch"),
        ("ViT", "vit_test_v3p_union4", "arch"),
        ("MTSViT", "mtsvit_v3p_union4_gamma", "arch"),
        ("Factored Additive Net", REF, "arch")]
N_FOLD_YEARS = 10
PIXEL = ("roc_auc", "top10_capture", "low50_capture", "brier_skill")    # pixel_scores.py
KKM2_PER_PX = 0.463312716528 ** 2 / 1e3
TOTALS = {"persist": "persist_E", "clim": "clim_E"}     # else the model's E_defl


def amp_err(pairs, arch, ref):
    p = pairs[(pairs.arch == arch) & (pairs.ref.fillna("") == ref) & pairs.turn.astype(bool)]
    return p.log_ratio_err.abs().mean() if len(p) else None


def total_rmse(fit, ev, col, adjust=True):
    """RMSE of yearly totals; the level factor for a year never uses rows of that year."""
    err = []
    for r in ev.itertuples():
        o = fit[fit.year != r.year]
        k = o.A.sum() / o[col].sum() if adjust else 1.0
        err.append((k * getattr(r, col) - r.A) * KKM2_PER_PX)
    return float(np.sqrt(np.mean(np.square(err)))) if err else None


def platt_rmse(pl, key, stage):
    d = pl[(pl.arch == key) & (pl.stage == stage)]
    return float(np.sqrt(np.mean(np.square((d.E_platt - d.A) * KKM2_PER_PX)))) if len(d) else None


def row_mean(eco, key, stage, col):
    """Mean of the per-fold-year scores (never a score of averaged predictions)."""
    d = eco[(eco.arch == key) & (eco.stage == stage)]
    assert len(d) in (0, N_FOLD_YEARS if stage == "folds" else 2), (key, stage, len(d))
    return d[col].mean() if len(d) else None


def build(cv, platt=None, ecoregion=None, pixel=None):
    px = pd.read_csv(pixel) if pixel else None
    pl = pd.read_csv(platt) if platt else None
    eco = pd.read_csv(ecoregion) if ecoregion else None
    s = pd.read_csv(f"{cv}/protocol_scores.csv")
    one = pd.read_csv(f"{cv}/single_fold_scores.csv")
    fp, tp = (pd.read_csv(f"{cv}/protocol_{k}_pairs.csv") for k in ("folds", "final"))
    folds, final = s[s.stage == "folds"], s[s.stage == "final"]
    out = []
    for name, key, kind in ROWS:
        arch = REF if kind == "ref" else key
        col = {"prevalence": "prevalence", "persist": "persist_pr_auc",
               "clim": "clim_pr_auc"}.get(key, "pr_auc")
        f, t = folds[folds.arch == arch], final[final.arch == arch].set_index("year")[col]
        tf, ec = final[final.arch == arch], TOTALS.get(key, "E_defl")
        last = f[f.fold_id == "fwdpair_2022"][col]
        if not len(last):
            last = one[(one.arch == arch) & (one.fold == "fwdpair_2022") & one.year.isin([2022, 2023])].pr_auc
        ref = key if key in ("clim", "persist") else ""
        has_amp = key not in (None, "prevalence")
        assert len(f) in (0, N_FOLD_YEARS) and len(last) in (0, 2), (name, len(f), len(last))
        out.append({"model": name,
                    "val_pr_auc": f[col].mean() if len(f) else None,
                    "val_rmse_kkm2": total_rmse(f, f, ec) if has_amp else None,
                    "fold2022_pr_auc": last.mean() if len(last) else None,
                    "test_pr_auc_2024": t.get(2024), "test_pr_auc_2025": t.get(2025),
                    "test_pr_auc": t.mean() if len(t) else None,
                    "test_rmse_kkm2": total_rmse(f, tf, ec) if has_amp else None,
                    "val_rmse_plain": total_rmse(f, f, ec, False) if has_amp else None,
                    "test_rmse_plain": total_rmse(f, tf, ec, False) if has_amp else None,
                    **({"val_rmse_platt": platt_rmse(pl, key if kind == "ref" else arch, "folds"),
                        "test_rmse_platt": platt_rmse(pl, key if kind == "ref" else arch, "final")}
                       if pl is not None else {}),
                    **({f"{v}_{c}": row_mean(t, key, stage, c)
                        for t, cs in ((eco, ("eco_r2", "eco_rmse_pp")), (px, PIXEL)) if t is not None
                        for v, stage in (("val", "folds"), ("test", "final")) for c in cs}),
                    "val_amp_err": amp_err(fp, arch, ref) if has_amp else None,
                    "test_amp_err": amp_err(tp, arch, ref) if has_amp else None})
    df = pd.DataFrame(out)
    if px is not None:    # known by definition for a random ranking
        df.loc[df.model == "Random", ["val_roc_auc", "test_roc_auc"]] = 0.5
        df.loc[df.model == "Random", ["val_top10_capture", "test_top10_capture"]] = 0.1
        df.loc[df.model == "Random", ["val_low50_capture", "test_low50_capture"]] = 0.5
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv_dir", default="out/cv/region_raisg",
                    help="scores folder; default the full region (RAISG border), out/cv = every chip pixel")
    ap.add_argument("--out", default="out/cv/results_table", help="writes <out>.csv, <out>.md and <out>_supplement.md")
    ap.add_argument("--platt", default=None, help="platt_totals_region.py CSV: report Platt LOYO RMSE")
    ap.add_argument("--ecoregion", default=None, help="ecoregion_scores.py CSV: add ecoregion R² and RMSE")
    ap.add_argument("--pixel", default=None,
                    help="pixel_scores.py CSV: ROC-AUC (main table), top-10% capture and Brier skill (supplement)")
    a = ap.parse_args()
    if a.cv_dir == ap.get_default("cv_dir"):
        a.platt = a.platt or f"{a.cv_dir}/platt_totals.csv"
        a.ecoregion = a.ecoregion or f"{a.cv_dir}/ecoregion_scores.csv"
        a.pixel = a.pixel or f"{a.cv_dir}/pixel_scores.csv"
    df = build(a.cv_dir, a.platt, a.ecoregion, a.pixel)
    df.to_csv(a.out + ".csv", index=False)
    rmse = "rmse_platt" if a.platt else "rmse_kkm2"
    main_cols = [("pr_auc", "PR-AUC", 3), ("amp_err", "year-to-year change error", 2),
                 (rmse, "total RMSE (thousand km²)", 0)]
    if a.ecoregion:
        main_cols += [("eco_r2", "ecoregion R²", 2), ("eco_rmse_pp", "ecoregion RMSE (% of area)", 2)]
    extra = []
    if a.pixel:
        main_cols.insert(1, ("roc_auc", "ROC-AUC", 3))
        df = df.assign(**{f"{v}_{c}_pct": 100 * df[f"{v}_{c}_capture"].astype(float)
                          for v in ("val", "test") for c in ("top10", "low50")})
        extra = [(f"{v}_{c}", f"{v.title()} {h}", d) for v in ("val", "test") for c, h, d in
                 (("top10_pct", "fire in riskiest 10% of area (%)", 0),
                  ("low50_pct", "fire in lowest-risk 50% of area (%)", 1), ("brier_skill", "Brier skill vs fire history", 2))]
    single = df.val_pr_auc.isna()    # trained on one fold only: supplement
    write_md(df[~single], [(f"{v}_{c}", f"{v.title()} {h}", d) for v in ("val", "test") for c, h, d in main_cols],
             a.out + ".md")
    write_md(df, [("fold2022_pr_auc", "PR-AUC, 2022–23 fold", 3), ("test_pr_auc_2024", "Test PR-AUC 2024", 3),
                  ("test_pr_auc_2025", "Test PR-AUC 2025", 3), *extra], a.out + "_supplement.md")


def write_md(df, cols, path):
    """Markdown table; cols = [(column, heading, decimals)], blank where there is no score."""
    lines = ["| " + " | ".join(["Model"] + [h for _, h, _ in cols]) + " |", "|---|" + "---:|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([r.model] + ["" if pd.isna(r[c]) else f"{round(r[c], d) + 0.0:.{d}f}"
                                                    for c, _, d in cols]) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(path, *lines, sep="\n")


if __name__ == "__main__":
    main()
