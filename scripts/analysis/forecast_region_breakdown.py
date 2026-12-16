"""Calibrated forecast vs climatology (and optional reference-year actuals) burned area by state/province and latitude band.

Areas assume an equal-area grid (the MODIS sinusoidal prediction grid).
Usage: forecast_region_breakdown.py --pred preds_out.tif --year 2027 [--clim_years 2013-2025] [--ref_years 2024] [--out_csv CSV]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask

SHP = "../data/Limites_RAISG_2025/Lim_Raisg.shp"
ADMIN1 = "../data/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"
CALIBRATOR = "out/cv/calibrator_platt_cv2018_2023.npz"
LABEL_DIR = "out/label_mosaics_v3p_union4"


def load(pred_path, label_dir, clim_years, ref_years, cal, pos_weight):
    """(pred, clim, {ref_year: actual}, transform, crs, shape)."""
    import rasterio as rio
    with rio.open(pred_path) as s:
        pred = to_prob(np.clip(s.read(1).astype(np.float64), 0, 1), pos_weight, None, cal)
        tr, crs, shape = s.transform, s.crs, s.shape
    total, refs = np.zeros(shape, np.float32), {}
    for y in sorted(set(clim_years) | set(ref_years)):
        with rio.open(os.path.join(label_dir, f"label_{y}.tif")) as s:
            if s.transform != tr or s.shape != shape:
                raise ValueError(f"label_{y}.tif is not on the prediction grid")
            burned = s.read(1) > 0
        if y in clim_years:
            total += burned
        if y in ref_years:
            refs[y] = burned
    return pred, total / len(clim_years), refs, tr, crs, shape


def latitude(tr, crs, shape):
    """Per-row latitude (deg) of pixel centres."""
    from pyproj import Transformer
    rows = np.arange(shape[0])
    y = tr.f + (rows + 0.5) * tr.e
    x = np.full_like(y, tr.c + 0.5 * shape[1] * tr.a)
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)[1]


def summarise(name, sel, pred, clim, refs, px_km2, basin_excess):
    a = sel.sum()
    f, c = pred[sel].sum() * px_km2, clim[sel].sum() * px_km2
    row = dict(unit=name, area_km2=a * px_km2, forecast_pct=100 * f / (a * px_km2),
               clim_pct=100 * c / (a * px_km2), change_pct=100 * (f / c - 1) if c else np.nan,
               forecast_km2=f, clim_km2=c, excess_km2=f - c,
               share_of_excess_pct=100 * (f - c) / basin_excess)
    for y, burned in refs.items():
        r = burned[sel].sum() * px_km2
        row |= {f"act{y}_pct": 100 * r / (a * px_km2), f"act{y}_km2": r,
                f"vs{y}_pct": 100 * (f / r - 1) if r else np.nan}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--clim_years", default=None, help="default 2013-<year - 1>")
    ap.add_argument("--ref_years", type=int, nargs="*", default=[],
                    help="also compare against these years' actual burned area")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--admin1", default=ADMIN1)
    ap.add_argument("--lat_breaks", type=float, nargs="+", default=[0.0, -10.0],
                    help="band edges in deg, north to south")
    ap.add_argument("--min_share", type=float, default=0.5,
                    help="units under this %% of basin area are pooled per country")
    ap.add_argument("--out_csv", default=None)
    a = ap.parse_args()

    import geopandas as gpd
    import pandas as pd
    from rasterio.features import rasterize

    lo, _, hi = (a.clim_years or f"2013-{a.year - 1}").partition("-")
    clim_years = list(range(int(lo), int(hi or lo) + 1))
    if max(clim_years) >= a.year:
        raise ValueError(f"climatology {clim_years[0]}-{clim_years[-1]} reaches the forecast year {a.year}")
    if a.year in a.ref_years:
        raise ValueError("a reference year cannot be the forecast year")
    pred, clim, refs, tr, crs, shape = load(a.pred, a.label_dir, clim_years, a.ref_years,
                                            load_calibrator(a.calibrator), a.pos_weight)
    inside, _ = basin_mask(a.shp, crs, tr, shape)
    px_km2 = abs(tr.a * tr.e) / 1e6
    basin_excess = (pred[inside].sum() - clim[inside].sum()) * px_km2

    adm = gpd.read_file(a.admin1)
    adm = adm[adm.geometry.intersects(gpd.read_file(a.shp).to_crs(adm.crs).union_all())]
    adm = adm.reset_index(drop=True).to_crs(crs)
    ids = rasterize(((g, i + 1) for i, g in enumerate(adm.geometry)), out_shape=shape,
                    transform=tr, fill=0, dtype="int32")
    ids = np.where(inside, ids, -1)

    rows = [summarise(f"Basin ({a.year})", inside, pred, clim, refs, px_km2, basin_excess)]
    lat = latitude(tr, crs, shape)[:, None]
    edges = [np.inf] + a.lat_breaks + [-np.inf]
    names = ["North", "Central", "South"] if len(edges) == 4 else [f"Band {i + 1}" for i in range(len(edges) - 1)]
    for n, (top, bot) in zip(names, zip(edges[:-1], edges[1:])):
        label = (f"{n} (lat > {bot:g}°)" if np.isinf(top) else
                 f"{n} (lat < {top:g}°)" if np.isinf(bot) else f"{n} ({bot:g}° to {top:g}°)")
        rows.append(summarise(label, inside & (lat <= top) & (lat > bot), pred, clim, refs,
                              px_km2, basin_excess))
    regions = pd.DataFrame(rows)

    n_in = inside.sum()
    counts = np.bincount(ids[inside], minlength=len(adm) + 1)
    states, small = [], {}
    for i in np.flatnonzero(counts[1:]) + 1:
        r = adm.iloc[i - 1]
        if 100 * counts[i] / n_in >= a.min_share:
            states.append(summarise(f"{r['name']} ({r['adm0_a3']})", ids == i, pred, clim, refs,
                                    px_km2, basin_excess))
        else:
            small.setdefault(r["adm0_a3"], []).append(i)
    for c, idx in small.items():
        states.append(summarise(f"Other {c} ({len(idx)} units)", np.isin(ids, idx), pred, clim,
                                refs, px_km2, basin_excess))
    if counts[0]:
        states.append(summarise("Unassigned (boundary mismatch)", ids == 0, pred, clim, refs,
                                px_km2, basin_excess))
    states = pd.DataFrame(states).sort_values("excess_km2", ascending=False)

    fmt = {**{f"act{y}_pct": "{:.2f}" for y in refs}, **{f"act{y}_km2": "{:,.0f}" for y in refs},
           **{f"vs{y}_pct": "{:+.0f}" for y in refs}, "area_km2": "{:,.0f}", "forecast_pct": "{:.2f}", "clim_pct": "{:.2f}",
           "change_pct": "{:+.0f}", "forecast_km2": "{:,.0f}", "clim_km2": "{:,.0f}",
           "excess_km2": "{:+,.0f}", "share_of_excess_pct": "{:.1f}"}
    show = lambda d: d.to_string(index=False, formatters={k: v.format for k, v in fmt.items()})
    print(f"climatology {clim_years[0]}-{clim_years[-1]}, calibrator {a.calibrator}\n")
    print(show(regions), "\n")
    print(show(states))
    if a.out_csv:
        pd.concat([regions.assign(level="region"), states.assign(level="state")]).to_csv(
            a.out_csv, index=False, float_format="%.4f")
        print(f"\nwrote {a.out_csv}")


if __name__ == "__main__":
    main()
