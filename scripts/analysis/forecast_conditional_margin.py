"""Do basin backtest errors depend on the forecast level? Conditional margin options for a forecast.

Expected totals use one fixed calibrator so levels compare across years (LOYO Platt shifts them).
Exploratory and post hoc: n is 7 per lead and the margin choice sees the same years.
Usage: PYTHONPATH=scripts/figures:scripts/analysis forecast_conditional_margin.py --arch A"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from aic_risk_modeling.eval.calibration import load_calibrator
from aic_risk_modeling.eval.chips import basin_mask
from make_ti_bar_figure import read_grid
from make_mapbiomas_enso_figure import load_burn
from style import LABEL_DIR, SHP
from ti_forecast_errors import OP_RUNS


def backtest_totals(arch, calibrator, lead):
    """(year, expected, actual) in 10³ km² over the basin at this lead."""
    import rasterio as rio
    cal = load_calibrator(calibrator)
    years = sorted(y for y, l in OP_RUNS if l == lead)
    first = f"out/operational/cv/preds/{arch}/{OP_RUNS[years[0], lead]}/{years[0]}/preds_out.tif"
    with rio.open(first) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    px = abs(tr.a * tr.e) / 1e6 / 1e3
    m, _ = basin_mask(SHP, crs, tr, shape)
    rows = []
    for y in years:
        q = np.clip(read_grid(f"out/operational/cv/preds/{arch}/{OP_RUNS[y, lead]}/{y}/preds_out.tif",
                              tr, shape), 0, 1)
        e = float(np.asarray(cal(q[m].astype(np.float32))).sum(dtype=np.float64)) * px
        a = (read_grid(f"{LABEL_DIR}/label_{y}.tif", tr, shape)[m] > 0).sum() * px
        rows.append((y, e, a))
    return pd.DataFrame(rows, columns=["year", "expected", "actual"]).set_index("year")


def reg_interval(d, fc, coverage):
    """Regress log actual on log expected: (slope, p, centre, lo, hi) at forecast `fc`."""
    x, y = np.log(d.expected.to_numpy()), np.log(d.actual.to_numpy())
    res = stats.linregress(x, y)
    n, x0 = len(x), np.log(fc)
    s = np.sqrt(np.sum((y - res.intercept - res.slope * x) ** 2) / (n - 2))
    h = stats.t.ppf(0.5 + coverage / 2, n - 2) * s * np.sqrt(
        1 + 1 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    c = res.intercept + res.slope * x0
    return res.slope, res.pvalue, np.exp(c), np.exp(c - h), np.exp(c + h)


def t_interval(log_err, fc, coverage):
    n = len(log_err)
    h = stats.t.ppf(0.5 + coverage / 2, n - 1) * log_err.std(ddof=1) * np.sqrt(1 + 1 / n)
    return fc * np.exp(log_err.mean() - h), fc * np.exp(log_err.mean() + h)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--calibrator", default=None)
    ap.add_argument("--forecast", type=float, default=564.0, help="10³ km²")
    ap.add_argument("--coverage", type=float, default=0.8)
    a = ap.parse_args()
    cal = a.calibrator or f"out/operational/calibrator_platt_{a.arch}_cut2019_2025.npz"

    for lead in (2, 1):
        d = backtest_totals(a.arch, cal, lead)
        d["ratio"] = d.actual / d.expected
        print(f"\n=== lead {lead}, fixed calibrator ===")
        print(d.sort_values("expected").round(2).to_string())
        print(f"mean actual {d.actual.mean():.0f}, r(log exp, log act) "
              f"{np.corrcoef(np.log(d.expected), np.log(d.actual))[0, 1]:.2f}")
        err = np.log(d.ratio)
        print("unconditional t PI at forecast: %.0f-%.0f" % t_interval(err, a.forecast, a.coverage))
        print("regression: slope %.2f (p %.2f), centre %.0f, PI %.0f-%.0f"
              % reg_interval(d, a.forecast, a.coverage))
        for yr in (2025, 2023, 2024):
            if yr in d.index:
                print(f"  without {yr}: slope %.2f (p %.2f), centre %.0f, PI %.0f-%.0f"
                      % reg_interval(d.drop(yr), a.forecast, a.coverage))
        hi = d[d.expected >= d.expected.median()]
        print(f"forecast >= median, n={len(hi)}: ratios {hi.ratio.round(2).to_dict()}; "
              f"empirical range at forecast {a.forecast * hi.ratio.min():.0f}-{a.forecast * hi.ratio.max():.0f}")

    # how extreme can a year be relative to its record's mean?
    mb = load_burn() / 1e3
    mcd = pd.read_parquet("out/target_panel/panel.parquet", columns=["year", "burn_bd"]).groupby(
        "year")["burn_bd"].sum().loc[2002:2025].astype(float)
    d2 = backtest_totals(a.arch, cal, 2)
    print("\n=== max year / record mean ===")
    print(f"MapBiomas 1985-2025: {mb.max() / mb.mean():.2f} ({mb.idxmax()})")
    print(f"MapBiomas 2013-2025: {mb.loc[2013:].max() / mb.loc[2013:].mean():.2f}")
    print(f"MCD64 2002-2025: {mcd.max() / mcd.mean():.2f} ({mcd.idxmax()})")
    print(f"MapBiomas top 5 / mean: {(mb.nlargest(5) / mb.mean()).round(2).to_dict()}")

    # long-record shape: forward Niño 4 Jul-Sep Y-1 regression, errors by predicted level
    from aic_risk_modeling.preprocess.climate_indices import download_clim_indices
    m = download_clim_indices("nino4", 1984, 2024, last_month=9)["metric"]
    s = m[m.index.month.isin((7, 8, 9))]
    s = s.groupby(s.index.year).mean()
    s.index = s.index + 1
    x, y = s.loc[mb.index].to_numpy(), np.log(mb.to_numpy())
    rows = [(mb.index[i], np.exp(np.polyval(np.polyfit(x[:i], y[:i], 1), x[i])), mb.iloc[i])
            for i in range(15, len(y))]
    f = pd.DataFrame(rows, columns=["year", "pred", "actual"]).set_index("year")
    f["ratio"] = f.actual / f.pred
    print(f"\n=== MapBiomas forward Niño 4 Jul-Sep ({f.index.min()}-{f.index.max()}), n={len(f)} ===")
    for lab, g in (("pred >= median", f[f.pred >= f.pred.median()]), ("pred < median", f[f.pred < f.pred.median()])):
        print(f"{lab}: n={len(g)}, ratio range {g.ratio.min():.2f}-{g.ratio.max():.2f}, sd log {np.log(g.ratio).std(ddof=1):.2f}, "
              f"top ratios {g.ratio.nlargest(3).round(2).to_dict()}")
    print("predicted spread (max/min):", round(f.pred.max() / f.pred.min(), 2))


if __name__ == "__main__":
    main()
