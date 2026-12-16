"""Talk figure: one year's predicted - actual fire-affected area by ecoregion (map over scatter).

Ecoregions are RESOLVE 2017 (Dinerstein et al. 2017, CC-BY 4.0), clipped to the RAISG basin. Errors are
percentage points of ecoregion area, so large and small ecoregions are comparable. The grid is
sinusoidal (equal-area): area = pixel count (or summed probability) x pixel area.
Usage: make_ecoregion_error_figure.py [--year 2024] [--diff_vmax 10] [--min_area 5000]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask
from make_risk_figure_2024 import (ERROR_CMAP, ERROR_NEUTRAL, ONE_TO_ONE, POINT, hcolorbar,
                                   r2_one_to_one)
from make_ti_bar_figure import read_grid
from style import (CALIBRATOR, ECOREGION_SHP, INK_PRIMARY, INK_SECONDARY, LABEL_DIR, SHP, SURFACE,
                   save_figure, style_axes)

PRED = "out/cv/preds/factored_v3p_union4_monthlyattn_wide_yeargain/final_all/{year}/preds_out.tif"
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


def plot(df, g, z, tr, basin, year, dlim, min_area, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MultipleLocator

    fig = plt.figure(figsize=(10.0, 16.5), facecolor=SURFACE)    # same slots as the tile figure (5b)
    ax = fig.add_axes([0.075, 0.553, 0.85, 0.442])
    err = np.full(len(g) + 1, np.nan)    # last entry = outside (z == -1)
    err[df.index] = df.error_pp
    arr = err[z[::MAP_STEP, ::MAP_STEP]]
    h, w = arr.shape
    extent = [tr.c, tr.c + w * MAP_STEP * tr.a, tr.f + h * MAP_STEP * tr.e, tr.f]
    cmap = LinearSegmentedColormap.from_list("diff", [ERROR_CMAP[0], ERROR_NEUTRAL, ERROR_CMAP[2]])
    im = ax.imshow(arr, extent=extent, origin="upper", cmap=cmap, vmin=-dlim, vmax=dlim,
                   interpolation="nearest")
    outline = basin.geometry.union_all()
    borders = g.loc[df.index].boundary.simplify(abs(tr.a)).intersection(outline)
    borders[~borders.is_empty].plot(ax=ax, color=INK_SECONDARY, linewidth=0.35, zorder=3)
    basin.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.9, zorder=4)
    ax.text(0.02, 0.98, str(year), transform=ax.transAxes, ha="left", va="top", fontsize=26,
            fontweight="bold", color=INK_PRIMARY)
    minx, miny, maxx, maxy = basin.total_bounds
    ax.set(xlim=(minx, maxx), ylim=(miny, maxy), xticks=[], yticks=[], xlabel="", ylabel="",
           facecolor=SURFACE, aspect="equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    hcolorbar(fig, im, [0.25, 0.505, 0.50, 0.02],
              "Predicted − Actual Fire-Affected Area (% of Ecoregion)", diff_lim=dlim)

    s = df[df.area_km2 >= min_area]
    ax = fig.add_axes([0.16, 0.055, 0.80, 0.37])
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
    ax.set_xlabel("Predicted Fire-Affected Area (% of Ecoregion)", fontsize=18, color=INK_SECONDARY)
    ax.set_ylabel("Actual Fire-Affected Area (% of Ecoregion)", fontsize=18, color=INK_SECONDARY)
    print(f"[ecoregions] scatter: {len(s)} of {len(df)} ecoregions (>= {min_area:.0f} km² in the "
          f"basin), 1:1 R² {r2:.3f}")
    save_figure(fig, out_png, "ecoregions")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--pred", default=None, help="default the paper model's final_all map")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--shp", default=SHP, help="basin outline")
    ap.add_argument("--eco_shp", default=ECOREGION_SHP)
    ap.add_argument("--diff_vmax", type=float, default=10, help="map colour limit (points)")
    ap.add_argument("--min_area", type=float, default=5000,
                    help="km² in the basin below which an ecoregion is left out of the scatter")
    ap.add_argument("--out_csv", default=None, help="default out/figures/fig_ecoregions_<year>.csv")
    ap.add_argument("--out_png", default=None,
                    help="default out/figures/fig_ecoregions_<year>_talk.png")
    a = ap.parse_args()
    out_csv = a.out_csv or f"out/figures/fig_ecoregions_{a.year}.csv"
    out_png = a.out_png or f"out/figures/fig_ecoregions_{a.year}_talk.png"

    import rasterio as rio
    with rio.open(a.pred or PRED.format(year=a.year)) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
        q = np.clip(s.read(1).astype(np.float64), 0, 1)
    inside, basin = basin_mask(a.shp, crs, tr, shape)
    prob = to_prob(q, None, cal=load_calibrator(a.calibrator))
    burned = read_grid(os.path.join(a.label_dir, f"label_{a.year}.tif"), tr, shape) > 0

    g = load_ecoregions(a.eco_shp, crs)
    z = ecoregion_grid(g, inside, tr)
    df = ecoregion_table(g, z, prob, burned, abs(tr.a * tr.e) / 1e6)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df.sort_values("error_pp").to_csv(out_csv, index=False, float_format="%.4f")
    t = df[["area_km2", "pred_km2", "actual_km2"]].sum()
    print(f"[ecoregions] wrote {out_csv}: {len(df)} ecoregions, {t.area_km2 / 1e6:.3f}M km², "
          f"predicted {t.pred_km2 / 1e3:.1f}k, actual {t.actual_km2 / 1e3:.1f}k km²")
    plot(df, g, z, tr, basin, a.year, a.diff_vmax, a.min_area, out_png)


if __name__ == "__main__":
    main()
