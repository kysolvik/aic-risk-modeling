"""Held-out errors in fire-affected area inside vs outside indigenous territories.

Each eval year is predicted by a model whose training ended `lead` years earlier and calibrated
by a Platt fit that never saw that year's labels: LOYO refit on the other --fit_years, else the
frozen calibrator. Default = paper model (lead 2 = fwdpair_t on t+1, final_all on 2025);
--arch = an operational backtest arch (lead 2 = cut_Y on Y, lead 1 = cut_Y on Y-1).
Writes per-year log(actual / expected).
Usage: PYTHONPATH=scripts/figures python scripts/analysis/ti_forecast_errors.py [--lead 2] [--arch A]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator
from aic_risk_modeling.eval.chips import basin_mask
from calibrated_year_totals import collect_fit_pixels, fit_on
from make_ti_bar_figure import FOREST_DIR, forest_masks, rasterize_shp, read_grid
from style import BIOME_SHP, CALIBRATOR, LABEL_DIR, SHP, TI_SHP

CV = "out/cv/preds/factored_v3p_union4_monthlyattn_wide_yeargain"
FIT_ROOT = "out/fig5_v3p_yeargain"    # chips the paper calibrator was fit on, by year
# (year, lead) -> run; fwdpair_t trains through t-1, final_all through 2023
RUNS = {(y, y - t + 1): f"fwdpair_{t}" for t in range(2018, 2023) for y in (t, t + 1)}
RUNS |= {(2024, 1): "final_all", (2025, 2): "final_all"}
OP_RUNS = {(Y - 2 + lead, lead): f"cut_{Y}" for Y in range(2019, 2026) for lead in (1, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lead", type=int, default=2, help="years past the last training year")
    ap.add_argument("--fit_years", type=int, nargs="+", default=None,
                    help="the frozen calibrator's fit years (LOYO pool); default 2018-2023, --arch 2019-2025")
    ap.add_argument("--arch", default=None, help="operational backtest arch (default the paper model)")
    ap.add_argument("--biome", default="Amazônia", help="'' = the whole basin")
    ap.add_argument("--shp", default=SHP, help="region outline (default the RAISG limit; e.g. "
                    "Lim_Biogeografico.shp = the Amazon biogeographic limit)")
    ap.add_argument("--fit_root", default=None, help="chips the calibrator was fit on, by year")
    ap.add_argument("--calibrator", default=None, help="frozen calibrator npz")
    ap.add_argument("--split", default="ti", choices=("ti", "forest"),
                    help="ti = inside / outside TIs; forest = forest / non_forest (previous-year "
                         "MapBiomas, per eval year)")
    ap.add_argument("--forest_dir", default=FOREST_DIR)
    ap.add_argument("--out_csv", default=None,
                    help="default out/operational/ti_errors[_<arch>]_lead<lead>.csv "
                         "(--split forest: forest_errors...)")
    a = ap.parse_args()
    cv, fit_root, runs, calibrator, tag = CV, FIT_ROOT, RUNS, CALIBRATOR, ""
    if a.arch:
        cv = f"out/operational/cv/preds/{a.arch}"
        fit_root = f"out/operational/cv/by_year/{a.arch}"
        runs = OP_RUNS
        calibrator = f"out/operational/calibrator_platt_{a.arch}_cut2019_2025.npz"
        tag = f"_{a.arch}"
    fit_root, calibrator = a.fit_root or fit_root, a.calibrator or calibrator
    a.fit_years = a.fit_years or list(range(2019, 2026) if a.arch else range(2018, 2024))

    import pandas as pd
    import rasterio as rio
    years = sorted(y for y, lead in runs if lead == a.lead)
    with rio.open(f"{cv}/{runs[years[0], a.lead]}/{years[0]}/preds_out.tif") as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    px_km2 = abs(tr.a * tr.e) / 1e6
    region, _ = basin_mask(a.shp, crs, tr, shape)
    if a.biome:
        region &= rasterize_shp(BIOME_SHP, crs, tr, shape, "Bioma", a.biome)
    inside = rasterize_shp(TI_SHP, crs, tr, shape)
    masks = {"inside": region & inside, "outside": region & ~inside}

    def masks_for(y):
        if a.split == "ti":
            return masks
        forest, non_forest = forest_masks(y, tr, shape, a.forest_dir)
        return {"forest": region & forest, "non_forest": region & non_forest}

    pixels = collect_fit_pixels([fit_root], a.fit_years, 5_000_000, 0)    # the paper fit's settings
    frozen = load_calibrator(calibrator)
    rows = []
    for y in years:
        run = runs[y, a.lead]
        if y in a.fit_years:
            others = [f for f in a.fit_years if f != y]
            cal, _ = fit_on("platt", pixels, others)
            cal_on = " ".join(map(str, others))
        else:
            cal, cal_on = frozen, "frozen " + os.path.basename(calibrator)
        q = np.clip(read_grid(f"{cv}/{run}/{y}/preds_out.tif", tr, shape), 0, 1)
        burned = read_grid(os.path.join(LABEL_DIR, f"label_{y}.tif"), tr, shape) > 0
        for name, m in masks_for(y).items():
            e = float(np.asarray(cal(q[m].astype(np.float32))).sum(dtype=np.float64)) * px_km2 / 1e3
            act = burned[m].sum() * px_km2 / 1e3
            rows.append(dict(year=y, run=run, lead=a.lead, region=name, expected_kkm2=e,
                             actual_kkm2=act, log_ratio=np.log(act / e), calibrated_on=cal_on))
            print(f"[ti_errors] {y} {run} {name}: expected {e:.1f}k, actual {act:.1f}k km² "
                  f"(actual/expected {act / e:.2f})")
    df = pd.DataFrame(rows)
    out = a.out_csv or f"out/operational/{'ti' if a.split == 'ti' else 'forest'}_errors{tag}_lead{a.lead}.csv"
    df.to_csv(out, index=False)
    print(f"[ti_errors] wrote {out}")
    w = df.pivot(index="year", columns="region", values="log_ratio")
    print(w.assign(**{c + "_ratio": np.exp(w[c]) for c in w}).round(3).to_string())
    print(f"[ti_errors] log-ratio mean {w.mean().round(3).to_dict()}, sd "
          f"{w.std(ddof=1).round(3).to_dict()}, {' - '.join(w.columns)} r {w.corr().iloc[0, 1]:.2f}")


if __name__ == "__main__":
    main()
