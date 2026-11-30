"""Figure: calibrated forecast maps, the first forecast's difference from the observed burn
climatology, and observed years for one state/province.

Forecast and --actual_years panels share one absolute scale (%); the difference panel is in
percentage points, like panel B of make_forecast_figure.py. Masked to state ∩ basin; RAISG
indigenous territory outlines clipped to the state.
Usage: make_forecast_state_figure.py [--state Roraima] [--panels "2027 Forecast=TIF" ...] [--clim_years 2013-2025] [--actual_years 2024]"""

import argparse
import os
import unicodedata

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask, block_nanmean
from style import (CALIBRATOR, DIFF_CMAP, GRID, INK_PRIMARY, INK_SECONDARY, LABEL_DIR, OUTSIDE,
                   RISK_CMAP, SHP, SURFACE, TI_COLOR, TI_SHP, save_figure)

ADMIN1 = "../data/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"
PANELS = ["2027 Forecast=out/operational/preds/factored_v5cut_nocwd_yeargain/2027/preds_out.tif"]
PAD = 16    # px around the state's bounding box


def state_window(admin1, name, shp, crs, tr, shape):
    """(row slice, col slice, mask in window, outline gdf) for `name` ∩ basin."""
    import geopandas as gpd
    from rasterio.features import rasterize
    adm = gpd.read_file(admin1)
    adm = adm[adm["name"] == name]
    if len(adm) != 1:
        raise ValueError(f"{len(adm)} admin-1 units named {name!r}")
    adm = adm.to_crs(crs)
    inside, _ = basin_mask(shp, crs, tr, shape)
    mask = inside & (rasterize(((g, 1) for g in adm.geometry), out_shape=shape, transform=tr,
                               fill=0, dtype="uint8") > 0)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    rs = slice(max(rows[0] - PAD, 0), min(rows[-1] + PAD + 1, shape[0]))
    cs = slice(max(cols[0] - PAD, 0), min(cols[-1] + PAD + 1, shape[1]))
    return rs, cs, mask[rs, cs], adm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="Roraima", help="Natural Earth admin-1 `name`")
    ap.add_argument("--panels", nargs="+", default=PANELS, metavar="LABEL=TIF",
                    help="forecast panels, first on the grid")
    ap.add_argument("--clim_years", default="2013-2025")
    ap.add_argument("--actual_years", type=int, nargs="*", default=[2024],
                    help="observed burned-area panels after the climatology")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--admin1", default=ADMIN1)
    ap.add_argument("--ti_shp", default=TI_SHP, help="indigenous territory polygons; '' = none")
    ap.add_argument("--ti_names", nargs="*", default=None,
                    help="only these territories (accent/case-insensitive `nombre`), labelled in panel A")
    ap.add_argument("--block", type=int, default=4, help="display block size in px (4 ~ 1.9 km)")
    ap.add_argument("--diff_block", type=int, default=8,
                    help="difference panel block size in px; coarser to smooth the k/13 climatology steps")
    ap.add_argument("--vmax", type=float, default=None, help="shared max in %%; default 98th percentile of forecasts + climatology")
    ap.add_argument("--diff_vmax", type=float, default=None, help="difference +/- limit in pp; default 98th percentile")
    ap.add_argument("--out_png", default=None, help="default out/figures/fig_forecast_<state>.png")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import rasterio as rio
    from matplotlib.lines import Line2D
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cal = load_calibrator(a.calibrator)
    lo, _, hi = a.clim_years.partition("-")
    clim_years = list(range(int(lo), int(hi or lo) + 1))

    maps, grid, win = [], None, None
    for item in a.panels:
        label, path = item.split("=", 1)
        with rio.open(path) as s:
            if grid is None:
                grid = (s.transform, s.crs, s.shape)
                win = state_window(a.admin1, a.state, a.shp, grid[1], grid[0], grid[2])
            elif s.transform != grid[0] or s.shape != grid[2]:
                raise ValueError(f"{path} is not on the same grid as the first panel")
            q = np.clip(s.read(1, window=((win[0].start, win[0].stop),
                                          (win[1].start, win[1].stop))).astype(np.float64), 0, 1)
        maps.append((label, to_prob(q, a.pos_weight, None, cal)))
    rs, cs, mask, adm = win
    ti = None
    if a.ti_shp:
        state = adm.to_crs(gpd.read_file(a.ti_shp, rows=1).crs)
        ti = gpd.read_file(a.ti_shp, bbox=tuple(state.total_bounds))
        ti = gpd.clip(ti, state).to_crs(adm.crs)
        if a.ti_names:
            key = lambda n: unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()
            want = {key(n): n for n in a.ti_names}
            ti = ti[ti["nombre"].map(key).isin(want)]
            missing = set(want) - set(ti["nombre"].map(key))
            if missing:
                raise ValueError(f"not in {a.ti_shp} within {a.state}: {[want[k] for k in missing]}")
        print(f"[forecast_state_fig] {len(ti)} indigenous territories in {a.state}")
    total, actual = np.zeros(mask.shape, np.float32), {}
    for y in sorted(set(clim_years) | set(a.actual_years)):
        with rio.open(os.path.join(a.label_dir, f"label_{y}.tif")) as s:
            if s.transform != grid[0] or s.shape != grid[2]:
                raise ValueError(f"label_{y}.tif is not on the prediction grid")
            burned = s.read(1, window=((rs.start, rs.stop), (cs.start, cs.stop))) > 0
        if y in clim_years:
            total += burned
        if y in a.actual_years:
            actual[y] = burned.astype(np.float32)
    clim_label = f"{clim_years[0]}–{clim_years[-1]} Mean"
    n_fc = len(maps)
    maps.append((clim_label, total / len(clim_years)))
    maps += [(f"{y} Actual", actual[y]) for y in a.actual_years]
    maps = [(label, np.where(mask, m, np.nan)) for label, m in maps]
    for label, m in maps:
        print(f"[forecast_state_fig] {a.state} {label}: burned fraction {np.nanmean(m):.4f}")

    shown = [block_nanmean(m, a.block) * 100 for _, m in maps]
    vmax = a.vmax if a.vmax is not None else float(np.nanpercentile(np.concatenate(shown[:n_fc + 1]), 98))
    fc, clim = maps[0][1], maps[n_fc][1]
    diff = (block_nanmean(fc, a.diff_block) - block_nanmean(clim, a.diff_block)) * 100
    dmax = a.diff_vmax if a.diff_vmax is not None else float(np.nanpercentile(np.abs(diff), 98))
    change = f"{np.nanmean(fc) / np.nanmean(clim) - 1:+.0%}".replace("-", "−")
    risk = dict(cmap=RISK_CMAP, vmin=0, vmax=vmax)
    # (title, image, block, imshow kwargs, colorbar label, extend, note); the climatology slot
    # becomes the first forecast minus the climatology
    panels = [(label, img, a.block, risk, "Fire Probability (%)", "max",
               f"Fire affected: {100 * np.nanmean(m):.1f}%")
              for (label, m), img in zip(maps[:n_fc], shown)]
    panels.append((f"{maps[0][0]} − {clim_label}", diff, a.diff_block,
                   dict(cmap=LinearSegmentedColormap.from_list("diff", DIFF_CMAP),
                        norm=TwoSlopeNorm(0, -dmax, dmax)),
                   "Difference (Percentage Points)", "both",
                   f"Fire affected: {change}\nvs {clim_label.lower()}"))
    panels += [(label, img, a.block, risk, "Burned Fraction (%)", "max",
                f"Fire affected: {100 * np.nanmean(m):.1f}%")
               for (label, m), img in zip(maps[n_fc + 1:], shown[n_fc + 1:])]

    tr = grid[0]
    x0, y0 = tr.c + cs.start * tr.a, tr.f + rs.start * tr.e
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 6.0), facecolor=SURFACE)
    for ax, (label, img, b, kw, cb_label, extend, note), letter in zip(axes, panels, "ABCDEFGH"):
        h, w = img.shape
        im = ax.imshow(img, extent=[x0, x0 + w * b * tr.a, y0 + h * b * tr.e, y0],
                       origin="upper", interpolation="nearest", zorder=2, **kw)
        ax.set_facecolor(OUTSIDE)
        adm.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
        if ti is not None:
            ti.boundary.plot(ax=ax, color=TI_COLOR, linewidth=1.2 if a.ti_names else 0.6, zorder=3)
        ax.set_xlim(x0, x0 + mask.shape[1] * tr.a)
        ax.set_ylim(y0 + 1.14 * mask.shape[0] * tr.e, y0)    # room below the state for the notes
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.text(0.0, 1.01, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
        ax.text(0.07, 1.01, label, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, color=INK_PRIMARY)
        ax.text(0.03, 0.03, note, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=10.5, color=INK_PRIMARY, zorder=4)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03,
                          extend=extend)
        cb.set_label(cb_label, fontsize=10.5, color=INK_SECONDARY)
        cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        cb.outline.set_edgecolor(GRID)

    if a.ti_names:
        import matplotlib.patheffects as pe
        # labels to the left of each territory, nudged apart vertically, with a leader line
        span = mask.shape[0] * abs(tr.e)
        pts = sorted(((g.representative_point(), n) for n, g in zip(ti["nombre"], ti.geometry)),
                     key=lambda t: t[0].y)
        last = -np.inf
        for p, name in pts:
            ty = max(p.y, last + 0.05 * span)
            last = ty
            axes[0].annotate(name, (p.x, p.y), xytext=(p.x - 0.22 * span, ty), ha="right",
                             va="center", fontsize=8.5, color=TI_COLOR, fontweight="bold", zorder=5,
                             arrowprops=dict(arrowstyle="-", color=TI_COLOR, linewidth=0.8,
                                             shrinkA=2, shrinkB=0),
                             path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    if ti is not None:
        axes[0].legend([Line2D([], [], color=TI_COLOR, linewidth=1.2)], ["Indigenous territory"],
                       loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK_PRIMARY)

    out_png = a.out_png or f"out/figures/fig_forecast_{a.state.lower().replace(' ', '_')}.png"
    save_figure(fig, out_png, "forecast_state_fig", tight=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
