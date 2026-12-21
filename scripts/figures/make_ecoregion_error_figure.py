"""Talk figure: one year's predicted - actual fire-affected area by ecoregion (A map | B scatter).

Ecoregions are RESOLVE 2017 (Dinerstein et al. 2017, CC-BY 4.0), clipped to the RAISG basin. Errors are
percentage points of ecoregion area, so large and small ecoregions are comparable. The grid is
sinusoidal (equal-area): area = pixel count (or summed probability) x pixel area.
--cv does it for every cross-validated year (2018-2023): each year from the fold that held it out, Platt
calibrated on the other five years. Writes the six-year mean (A | B) and a map per year (*_by_year).
--test_years adds years to the by-year maps only (never the mean): final_all model, --calibrator.
--platt_csv (with --cv) takes every year's fit from platt_totals_region.py, as the results table does.
--arch does the same for a run that only has fold fwdpair_2022 (the target / region variants): years
2022-2023, each Platt calibrated on the other year's pixels inside --shp against --label_dir.
Usage: make_ecoregion_error_figure.py [--year 2024 | --cv [--test_years 2024 2025] | --arch ARCH --tag TAG
           [--label_dir D] [--shp S] [--quantity "Burned Area"]] [--diff_vmax 10] [--min_area 5000]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask
from make_risk_figure_2024 import (ERROR_CMAP, ONE_TO_ONE, POINT, hcolorbar,
                                   r2_one_to_one)
from make_ti_bar_figure import read_grid
from style import (CALIBRATOR, ECOREGION_SHP, INK_PRIMARY, INK_SECONDARY, LABEL_DIR, SHP, SURFACE,
                   save_figure, smooth_outline, style_axes)

PRED = "out/cv/preds/factored_v3p_union4_monthlyattn_wide_yeargain/final_all/{year}/preds_out.tif"
CV_RUNS = {**{y: f"fwdpair_{y}" for y in range(2018, 2023)}, 2023: "fwdpair_2022"}    # as in Fig 5
ARCH_RUNS = {2022: "fwdpair_2022", 2023: "fwdpair_2022"}    # --arch
ARCH_PRED = "out/cv/preds/{arch}/{run}/{year}/preds_out.tif"
MAX_GAP = 0.01    # basin share that may lie outside every ecoregion (coast, open water)
LABEL_PP = 5      # label ecoregions missed by at least this many points
MAP_STEP = 3      # map drawn from every 3rd pixel


def load_ecoregions(path, crs):
    """Neotropical ecoregions in `crs`. The shapefile's ring winding is broken (parts read as holes,
    so even the bounds are wrong): repair first, and never pass a bbox filter to read_file."""
    import geopandas as gpd
    import shapely
    g = gpd.read_file(path, where="REALM = 'Neotropic'")[["ECO_NAME", "BIOME_NAME", "geometry"]]
    g["geometry"] = shapely.make_valid(g.geometry.values)
    return g.to_crs(crs)


def ecoregion_grid(g, inside, tr):
    """Row number of `g` per basin pixel (-1 outside); unassigned pixels take the nearest ecoregion."""
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt
    z = rasterize(((geom, i) for i, geom in enumerate(g.geometry)), out_shape=inside.shape,
                  transform=tr, fill=-1, dtype="int16")
    gap = (inside & (z < 0)).sum() / inside.sum()
    print(f"[ecoregions] {gap:.2%} of the basin in no ecoregion (-> nearest)")
    if gap > MAX_GAP:
        raise ValueError(f"{gap:.1%} of the basin is in no ecoregion; check the shapefile repair")
    r, c = distance_transform_edt(z < 0, return_distances=False, return_indices=True)
    return np.where(inside, z[r, c], -1)


def ecoregion_table(g, z, prob, burned, px_km2):
    """Per-ecoregion area, predicted and actual km², and errors; indexed like `g`."""
    import pandas as pd
    m = z >= 0

    def total(w=None):
        return np.bincount(z[m], weights=None if w is None else w[m].astype(np.float64),
                           minlength=len(g)) * px_km2

    df = pd.DataFrame(dict(ecoregion=g.ECO_NAME, biome=g.BIOME_NAME, area_km2=total(),
                           pred_km2=total(prob), actual_km2=total(burned)))
    df = df[df.area_km2 > 0].copy()
    df["pred_pct"] = 100 * df.pred_km2 / df.area_km2
    df["actual_pct"] = 100 * df.actual_km2 / df.area_km2
    df["error_pp"] = df.pred_pct - df.actual_pct
    df["rel_error_pct"] = 100 * (df.pred_km2 / df.actual_km2.where(df.actual_km2 > 0) - 1)
    return df


def mean_table(tables):
    """Mean of several years' ecoregion tables (same ecoregions); errors recomputed from the means."""
    import pandas as pd
    first = tables[0]
    if any(not t.index.equals(first.index) for t in tables):
        raise ValueError("ecoregions differ between years")
    df = first[["ecoregion", "biome", "area_km2"]].copy()
    for c in ("pred_km2", "actual_km2", "pred_pct", "actual_pct"):
        df[c] = pd.concat([t[c] for t in tables], axis=1).mean(axis=1)
    df["error_pp"] = df.pred_pct - df.actual_pct
    df["mean_abs_error_pp"] = pd.concat([t.error_pp.abs() for t in tables], axis=1).mean(axis=1)
    return df


def loyo_calibrators(years):
    """{year: Platt fit on the other years}, with the paper calibrator's fit settings."""
    from calibrated_year_totals import collect_fit_pixels, fit_on
    from ti_forecast_errors import FIT_ROOT
    pixels = collect_fit_pixels([FIT_ROOT], years, 5_000_000, 0)
    return {y: fit_on("platt", pixels, [o for o in years if o != y])[0] for y in years}


def table_calibrators(csv, runs):
    """{year: the paper model's Platt fit for fold runs[year]} from a platt_totals_region.py CSV."""
    import pandas as pd
    from aic_risk_modeling.eval.calibration import apply_platt
    from make_results_table import REF
    t = pd.read_csv(csv)
    t = t[t.arch == REF].set_index(["fold_id", "year"])
    return {y: lambda q, r=t.loc[(run, y)]: apply_platt(q, r["a"], r["b"]) for y, run in runs.items()}


def loyo_calibrators_grid(preds, label_dir, inside, tr, shape, per_year=2_500_000):
    """{year: Platt fit on the other years' pixels in mask `inside`}, from mosaics instead of chips."""
    from calibrated_year_totals import fit_on
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(inside)
    pixels = {}
    for y, path in preds.items():
        i = rng.choice(idx, size=min(per_year, idx.size), replace=False)
        burned = read_grid(os.path.join(label_dir, f"label_{y}.tif"), tr, shape) > 0
        pixels[y] = (np.clip(read_grid(path, tr, shape).ravel()[i], 0, 1), burned.ravel()[i])
    return {y: fit_on("platt", pixels, [o for o in preds if o != y])[0] for y in preds}


def draw_map(ax, df, g, z, tr, basin, dlim):
    """Ecoregions coloured by error (percentage points); returns the image."""
    from matplotlib.colors import LinearSegmentedColormap
    err = np.full(len(g) + 1, np.nan)    # last entry = outside (z == -1)
    err[df.index] = df.error_pp
    arr = err[z[::MAP_STEP, ::MAP_STEP]]
    h, w = arr.shape
    extent = [tr.c, tr.c + w * MAP_STEP * tr.a, tr.f + h * MAP_STEP * tr.e, tr.f]
    cmap = LinearSegmentedColormap.from_list("diff", [ERROR_CMAP[0], "white", ERROR_CMAP[2]])
    im = ax.imshow(arr, extent=extent, origin="upper", cmap=cmap, vmin=-dlim, vmax=dlim,
                   interpolation="nearest")
    borders_of(df, g, basin, tr).plot(ax=ax, color=INK_SECONDARY, linewidth=0.35, zorder=3)
    basin.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.9, zorder=4)
    minx, miny, maxx, maxy = basin.total_bounds
    ax.set(xlim=(minx, maxx), ylim=(miny, maxy), xticks=[], yticks=[], xlabel="", ylabel="",
           facecolor=SURFACE, aspect="equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def borders_of(df, g, basin, tr):
    """Ecoregion boundaries inside the basin outline."""
    b = g.loc[df.index].boundary.simplify(abs(tr.a)).intersection(basin.geometry.union_all())
    return b[~b.is_empty]


def plot_years(tables, g, z, tr, basin, dlim, min_area, out_png, test_years=(),
               quantity="Fire-Affected Area"):
    """One error map per year on a shared scale, with that year's 1:1 R² across ecoregions.
    Three columns (fewer for one or two years) up to six years, else four; `test_years` are marked "Test"."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = min(len(tables), 3) if len(tables) <= 6 else 4
    nrow = -(-len(tables) // ncol)
    k = 3 / ncol    # panel scale; sizes below are inches at three columns
    w, h, dx, dy, bottom = 5.868 * k, 5.229 * k, 5.976 * k, 5.355 * k, 1.764
    fig_w, fig_h = 18.0, bottom + (nrow - 1) * dy + h + 0.252
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    for i, (year, df) in enumerate(tables.items()):
        row, col = divmod(i, ncol)
        ax = fig.add_axes([(0.09 + col * dx) / fig_w, (bottom + (nrow - 1 - row) * dy) / fig_h,
                           w / fig_w, h / fig_h])
        im = draw_map(ax, df, g, z, tr, basin, dlim)
        s = df[df.area_km2 >= min_area]
        ax.text(0.01, 0.97, str(year), transform=ax.transAxes, ha="left", va="top", fontsize=26,
                fontweight="bold", color=INK_PRIMARY)
        if year in test_years:
            ax.annotate("Test", (0.01, 0.97), xycoords="axes fraction", xytext=(0, -30),
                        textcoords="offset points", ha="left", va="top", fontsize=20,
                        color=INK_SECONDARY)
        ax.text(0.01, 0.04, f"R² = {r2_one_to_one(s.pred_pct, s.actual_pct):.2f}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=20, color=INK_PRIMARY)
    hcolorbar(fig, im, [0.34, 1.071 / fig_h, 0.32, 0.302 / fig_h],
              f"Predicted − Actual {quantity} (% of Ecoregion)", diff_lim=dlim)
    save_figure(fig, out_png, "ecoregions")
    plt.close(fig)


def plot(df, g, z, tr, basin, dlim, min_area, out_png, quantity="Fire-Affected Area"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    fig = plt.figure(figsize=(18.0, 8.6), facecolor=SURFACE)
    for x, letter in [(0.012, "A"), (0.535, "B")]:
        fig.text(x, 0.975, letter, ha="left", va="top", fontsize=28, fontweight="bold",
                 color=INK_PRIMARY)
    ax = fig.add_axes([0.02, 0.185, 0.48, 0.795])
    im = draw_map(ax, df, g, z, tr, basin, dlim)
    hcolorbar(fig, im, [0.125, 0.135, 0.27, 0.034],
              f"Predicted − Actual {quantity} (% of Ecoregion)", diff_lim=dlim)

    s = df[df.area_km2 >= min_area]
    ax = fig.add_axes([0.585, 0.115, 0.405, 0.86])
    style_axes(ax)
    hi = 5 * np.ceil(max(s.pred_pct.max(), s.actual_pct.max()) * 1.05 / 5)
    ax.plot([0, hi], [0, hi], "--", color=ONE_TO_ONE, linewidth=1.6, zorder=2)
    ax.scatter(s.pred_pct, s.actual_pct, s=90, color=POINT, alpha=0.6, linewidths=0, zorder=3)
    for r in s[s.error_pp.abs() >= LABEL_PP].itertuples():
        left = r.pred_pct > 0.02 * hi * (len(r.ecoregion) + 1)    # room before the y axis?
        ax.annotate(r.ecoregion, (r.pred_pct, r.actual_pct), xytext=(-9 if left else 9, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center",
                    fontsize=15, color=INK_PRIMARY, zorder=4)
    r2 = r2_one_to_one(s.pred_pct, s.actual_pct)
    ax.text(0.96, 0.05, f"R² = {r2:.2f}", transform=ax.transAxes, fontsize=21,
            color=INK_SECONDARY, va="bottom", ha="right")
    ax.set(xlim=(0, hi), ylim=(0, hi), aspect="equal")
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.tick_params(colors=INK_SECONDARY, labelsize=16, length=0)
    ax.set_xlabel(f"Predicted {quantity} (% of Ecoregion)", fontsize=18, color=INK_SECONDARY)
    ax.set_ylabel(f"Actual {quantity} (% of Ecoregion)", fontsize=18, color=INK_SECONDARY)
    print(f"[ecoregions] scatter: {len(s)} of {len(df)} ecoregions (>= {min_area:.0f} km² in the "
          f"basin), 1:1 R² {r2:.3f}")
    save_figure(fig, out_png, "ecoregions")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--cv", action="store_true",
                    help="all cross-validated years instead of --year (ignores --pred)")
    ap.add_argument("--test_years", type=int, nargs="*", default=[],
                    help="with --cv: also map these years, from final_all and --calibrator")
    ap.add_argument("--platt_csv", default=None,
                    help="with --cv: use the results table's Platt fits (platt_totals_region.py CSV)")
    ap.add_argument("--arch", default=None,
                    help="run under out/cv/preds with fold fwdpair_2022 only: map 2022-2023")
    ap.add_argument("--tag", default=None, help="with --arch: name in the output files")
    ap.add_argument("--quantity", default="Fire-Affected Area", help="what the labels are, for the axes")
    ap.add_argument("--pred", default=None, help="default the paper model's final_all map")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--shp", default=SHP, help="basin outline")
    ap.add_argument("--smooth_outline", action="store_true",
                    help="draw the region outline smoothed (for the biogeographic limit)")
    ap.add_argument("--eco_shp", default=ECOREGION_SHP)
    ap.add_argument("--diff_vmax", type=float, default=10, help="map colour limit (points)")
    ap.add_argument("--min_area", type=float, default=5000,
                    help="km² in the basin below which an ecoregion is left out of the scatter")
    ap.add_argument("--out_csv", default=None, help="default out/figures/fig_ecoregions_<year>.csv")
    ap.add_argument("--out_png", default=None,
                    help="default out/figures/fig_ecoregions_<year>_talk.png")
    a = ap.parse_args()
    if a.test_years and (not a.cv or set(a.test_years) & set(CV_RUNS)):
        ap.error("--test_years needs --cv and years outside the CV folds")
    if a.platt_csv and not a.cv:
        ap.error("--platt_csv needs --cv")
    if a.arch and (a.cv or not a.tag):
        ap.error("--arch needs --tag and excludes --cv")
    runs = ARCH_RUNS if a.arch else CV_RUNS
    multi = a.cv or bool(a.arch)
    tag = f"cv{min(runs)}_{max(runs)}" if multi else a.year
    if a.arch:
        tag = f"{a.tag}_{tag}"
    out_csv = a.out_csv or f"out/figures/fig_ecoregions_{tag}.csv"
    out_png = a.out_png or f"out/figures/fig_ecoregions_{tag}_talk.png"

    import rasterio as rio
    if a.cv:
        from ti_forecast_errors import CV
        preds = {y: f"{CV}/{run}/{y}/preds_out.tif" for y, run in CV_RUNS.items()}
        preds.update({y: PRED.format(year=y) for y in a.test_years})
        if a.platt_csv:
            cals = table_calibrators(a.platt_csv, {**CV_RUNS, **{y: "final_all" for y in a.test_years}})
        else:
            cals = {**loyo_calibrators(list(CV_RUNS)),
                    **{y: load_calibrator(a.calibrator) for y in a.test_years}}
    elif a.arch:
        preds = {y: ARCH_PRED.format(arch=a.arch, run=run, year=y) for y, run in runs.items()}
    else:
        preds = {a.year: a.pred or PRED.format(year=a.year)}
        cals = {a.year: load_calibrator(a.calibrator)}
    with rio.open(next(iter(preds.values()))) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    inside, basin = basin_mask(a.shp, crs, tr, shape)
    if a.arch:
        cals = loyo_calibrators_grid(preds, a.label_dir, inside, tr, shape)
    if a.smooth_outline:
        basin = smooth_outline(basin)
    g = load_ecoregions(a.eco_shp, crs)
    z = ecoregion_grid(g, inside, tr)
    tables = {}
    for y, path in preds.items():
        q = np.clip(read_grid(path, tr, shape).astype(np.float64), 0, 1)
        prob = to_prob(q, None, cal=cals[y])
        burned = read_grid(os.path.join(a.label_dir, f"label_{y}.tif"), tr, shape) > 0
        tables[y] = t = ecoregion_table(g, z, prob, burned, abs(tr.a * tr.e) / 1e6)
        s = t[t.area_km2 >= a.min_area]
        print(f"[ecoregions] {y} {path}: predicted {t.pred_km2.sum() / 1e3:.1f}k, actual "
              f"{t.actual_km2.sum() / 1e3:.1f}k km², 1:1 R² {r2_one_to_one(s.pred_pct, s.actual_pct):.3f}")
    df = mean_table([tables[y] for y in runs]) if multi else tables[a.year]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df.sort_values("error_pp").to_csv(out_csv, index=False, float_format="%.4f")
    t = df[["area_km2", "pred_km2", "actual_km2"]].sum()
    print(f"[ecoregions] wrote {out_csv}: {len(df)} ecoregions, {t.area_km2 / 1e6:.3f}M km², "
          f"predicted {t.pred_km2 / 1e3:.1f}k, actual {t.actual_km2 / 1e3:.1f}k km²")
    plot(df, g, z, tr, basin, a.diff_vmax, a.min_area, out_png, a.quantity)
    if multi:
        import pandas as pd
        long = pd.concat([t.assign(year=y) for y, t in tables.items()])
        span = f"_{min(tables)}_{max(tables)}"
        by_csv, by_png = (p.replace(f"_{tag}", span) if a.test_years else p for p in (out_csv, out_png))
        long.to_csv(by_csv.replace(".csv", "_by_year.csv"), index=False, float_format="%.4f")
        plot_years(tables, g, z, tr, basin, a.diff_vmax, a.min_area,
                   by_png.replace("_talk.png", "_by_year_talk.png"), a.test_years, a.quantity)


if __name__ == "__main__":
    main()
