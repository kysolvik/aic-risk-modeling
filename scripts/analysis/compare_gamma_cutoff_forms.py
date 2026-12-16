"""Compare issue-date-feasible gamma forms: {CPC SOI, Nino 3.4, Nino 4} x {+ prev_bd_cut, none}.

Panel from build_target_panel.py --cutoff_terms. Forward-chained, burn-weighted, t-1 dropped
from the climatology, target = full-year MCD64; scored on label years < --score_before only
(the operational backtest years stay out). Each alternative vs the default (SOI + prev_bd_cut)
gets a paired year-bootstrap of delta r; rule in notes/cv_preregistration.md (2026-10-06).
Usage: compare_gamma_cutoff_forms.py --panel out/target_panel_v5/panel.parquet
"""

import argparse

import numpy as np
import pandas as pd

from aic_risk_modeling.eval.year_offset import evaluate, jackknife_r, load_target_panel

CLIMATE = {"soi": "md_soi_cpc_cut", "nino34": "md_nino34_cut", "nino4": "md_nino4_cut"}
DEFAULT = "soi+prev_cut"
# Not candidates: need post-cutoff information; show what the cutoff costs
REFERENCES = {"ref: soi_ond+prev_full": ("md_soi_y1ond", "prev_bd"),
              "ref: soi_cut+prev_full": ("md_soi_cpc_cut", "prev_bd")}
N_BOOT = 10000
# One-sided, Bonferroni over the 5 alternatives at 5%
LOWER_Q = 0.05 / 5


def year_regressors(d, raw):
    """Per-year z-scored climate and log basin prev-burn columns mapped onto chip rows."""
    per_year = raw.groupby("year").agg(
        **{c: (c, "first") for c in set(CLIMATE.values()) | {"md_soi_y1ond"}},
        prev_bd_cut=("prev_bd_cut", "mean"), prev_bd=("prev_bd", "mean"))
    for c in ("prev_bd_cut", "prev_bd"):
        per_year[c] = np.log1p(per_year[c])
    z = (per_year - per_year.mean()) / per_year.std()
    for c in z.columns:
        d[f"z_{c}"] = d.year.map(z[c])
    return d


def forms():
    out = {}
    for name, col in CLIMATE.items():
        out[f"{name}+prev_cut"] = [(f"z_{col}", None), ("z_prev_bd_cut", None)]
        out[name] = [(f"z_{col}", None)]
    for name, (clim, prev) in REFERENCES.items():
        out[name] = [(f"z_{clim}", None), (f"z_{prev}", None)]
    return out


def describe_cut(raw, years):
    b = raw[raw.year.isin(years)].groupby("year")[["burn_bd", "burn_bd_cut"]].sum()
    frac = b.burn_bd_cut / b.burn_bd
    r = np.corrcoef(np.log(b.burn_bd_cut), np.log(b.burn_bd))[0, 1]
    print(f"MCD64 burned by Jul 31 / full year, {years[0]}-{years[-1]}: "
          f"median {frac.median():.3f} (range {frac.min():.3f}-{frac.max():.3f})")
    print(f"r(log basin cut, log basin full) across years: {r:.3f}")
    print("  " + "  ".join(f"{y}:{f:.2f}" for y, f in frac.items()))


def boot_delta(res, base):
    """(lower LOWER_Q quantile, P > 0) of r(res) - r(base); same year resamples for every form."""
    P, Pb, A = res["pred_year"], base["pred_year"], res["act_year"]
    n = len(A)
    idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    deltas = np.array([np.corrcoef(P[i], A[i])[0, 1] - np.corrcoef(Pb[i], A[i])[0, 1]
                       for i in idx])
    deltas = deltas[np.isfinite(deltas)]
    return float(np.quantile(deltas, LOWER_Q)), float((deltas > 0).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--score_before", type=int, default=2023)
    p.add_argument("--min_train_years", type=int, default=5)
    p.add_argument("--dump", help="per-year predictions CSV")
    a = p.parse_args()

    raw = pd.read_parquet(a.panel)
    missing = {"burn_bd_cut", "prev_bd_cut", *CLIMATE.values()} - set(raw.columns)
    if missing:
        raise SystemExit(f"panel lacks {sorted(missing)}: rebuild with --cutoff_terms")
    d = load_target_panel(a.panel, target="bd")
    d = d[(d.year < a.score_before) & d.prev_bd_cut.notna()].copy()
    d = year_regressors(d, raw)
    years = sorted(d.year.unique())
    print(f"label years {years[0]}-{years[-1]}, burn-weighted, forward, "
          f"min {a.min_train_years} train years\n")
    describe_cut(raw, years)

    results = {name: evaluate(d, terms, protocol="forward", exclude_prev_from_clim=True,
                              min_train_years=a.min_train_years, weighting="burn")
               for name, terms in forms().items()}
    base = results[DEFAULT]
    print(f"\nscored years {base['years'][0]}-{base['years'][-1]} (n={len(base['years'])})")
    hdr = (f"{'form':<26}{'r_year':>7}{'jk min':>8}{'jk max':>8}{'turns':>7}{'rmse':>7}"
           f"{'swing':>7}{'b_clim':>8}{'b_prev':>8}{'stable':>7}{'dr lo':>8}{'P(dr>0)':>8}")
    print(hdr)
    rows, passing = [], []
    for name, res in results.items():
        P, A = res["pred_year"], res["act_year"]
        lo, hi, _ = jackknife_r(res)
        b = res["beta_mean"]
        b_prev = f"{b[2]:>8.3f}" if len(b) > 2 else f"{'':>8}"
        boot = ""
        if name != DEFAULT and not name.startswith("ref"):
            dr_lo, p_pos = boot_delta(res, base)
            boot = f"{dr_lo:>+8.3f}{p_pos:>8.2f}"
            if dr_lo > 0:
                passing.append(name)
        print(f"{name:<26}{res['r_year']:>7.3f}{lo:>8.3f}{hi:>8.3f}"
              f"{res['turns']:>4}/{res['n_turns']:<2}{np.sqrt(np.mean((P - A) ** 2)):>7.3f}"
              f"{P.std() / A.std():>7.2f}{b[1]:>8.3f}{b_prev}"
              f"{str(res['sign_consistent']):>7}{boot}")
        rows += [{"form": name, "year": y, "pred": pv, "actual": av}
                 for y, pv, av in zip(res["years"], P, A)]
    print(f"\nalternatives clearing the rule (dr lower bound > 0): {passing or 'none'}"
          f" -> {'see pre-reg tie-break' if passing else 'keep ' + DEFAULT}")
    if a.dump:
        pd.DataFrame(rows).to_csv(a.dump, index=False)
        print(f"wrote {a.dump}")


if __name__ == "__main__":
    main()
