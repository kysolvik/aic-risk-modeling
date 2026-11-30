"""Figure: one year's forecast fire probability (A), its difference from climatology (B),
optionally from individual years' actual burned area (--ref_years), then optionally other
years' forecasts (--extra_preds) and actual burned fraction (--actual_years) on panel A's scale.

Calibrated by default with the frozen Platt calibrator; --calibrator '' uses deflate + a level
factor from the model's own val years (never test years).
--biome restricts maps and totals to RAISG basin ∩ one IBGE biome (e.g. the Brazilian Amazon).
Usage: make_forecast_figure.py [--year 2026] [--risk_vmax 50 --diff_vmax 15] [--ref_years 2024 2025] [--extra_preds 2027=TIF] [--actual_years 2024] [--annotate_total [--interval 0.8 --errors CSV ... [--interval_cap 2.21]]] [--ti_shp] [--biome Amazônia]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import deflate, load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask, block_nanmean, chip_pairs
from style import (BIOME_SHP, CALIBRATOR, DIFF_CMAP, GRID, INK_PRIMARY, INK_SECONDARY, LABEL_DIR,
                   OUTSIDE, RISK_CMAP, SHP, SURFACE, TI_COLOR, TI_SHP, save_figure)

PRED_ROOT = "out/cv/preds/factored_v3p_union4_monthlyattn_wide_yeargain/final_all"
BLOCK_MAP = 8
BLOCK_DIFF = 16    # ~7.4 km: smooths the k/13 steps of a 13-year pixel climatology


def area_label(km2):
    """Short area for the panel notes, e.g. 361k km²."""
    return f"{km2 / 1e3:.0f}k km²"


def bound_ticks(cb, extend):
    """Ticks with ≥ / ≤ on the ends where the color scale clips (replaces colorbar arrows)."""
    lo, hi = cb.mappable.norm.vmin, cb.mappable.norm.vmax
    ticks = [t for t in cb.get_ticks() if lo < t < hi and min(t - lo, hi - t) > 0.04 * (hi - lo)]
    ticks = [lo, *ticks, hi]
    labels = [f"{t:.3g}".replace("-", "−") for t in ticks]
    if extend in ("min", "both"):
        labels[0] = "≤" + labels[0]
    if extend in ("max", "both"):
        labels[-1] = "≥" + labels[-1]
    cb.set_ticks(ticks, labels=labels)


def map_km2(m, tr):
    """Summed fraction x pixel area; the grid is sinusoidal (equal-area)."""
    return np.nansum(m) * abs(tr.a * tr.e) / 1e6


def level_factor(chip_dirs, pos_weight):
    """Pooled deflated-expected / actual burned pixels over the given chip dirs."""
    import rasterio as rio
    e = a = 0.0
    for d in chip_dirs:
        for o, mask in chip_pairs(d):
            with rio.open(o) as s:
                e += deflate(np.clip(s.read(1).astype(np.float64), 0, 1), pos_weight).sum()
            with rio.open(mask) as m:
                a += (m.read(1) > 0).sum()
    return e / a


def load_ti(path, basin):
    """Indigenous territories dissolved and clipped to the `basin` gdf, in its CRS; dissolving
    drops shared borders (e.g. dense Andean comunidades) that would read as solid fill."""
    import geopandas as gpd
    ti = gpd.read_file(path).to_crs(basin.crs).make_valid()
    return gpd.clip(gpd.GeoDataFrame(geometry=[ti.union_all()], crs=basin.crs), basin,
                    keep_geom_type=True)    # drop edge slivers that make a GeometryCollection


def draw_ti(ax, ti):
    """Thin TI outlines over the map; returns the legend handle."""
    from matplotlib.lines import Line2D
    ti.boundary.plot(ax=ax, color=TI_COLOR, linewidth=0.35, zorder=3)
    return Line2D([], [], color=TI_COLOR, linewidth=1.2)


def region_mask(shp, crs, tr, shape, biome=None, biome_shp=BIOME_SHP):
    """(inside, outline gdf): the RAISG basin, optionally intersected with one IBGE biome."""
    inside, gdf = basin_mask(shp, crs, tr, shape)
    if not biome:
        return inside, gdf
    import geopandas as gpd
    from rasterio.features import rasterize
    b = gpd.read_file(biome_shp)
    b = b[b["Bioma"] == biome]
    if b.empty:
        raise ValueError(f"no Bioma == {biome!r} in {biome_shp}")
    b = b.to_crs(crs)
    inside &= rasterize(((g, 1) for g in b.geometry), out_shape=shape, transform=tr, fill=0,
                        dtype="uint8") > 0
    return inside, gpd.clip(b[["geometry"]], gdf)


def load(pred_path, label_dir, clim_years, ref_years, shp, pos_weight, level, cal=None,
         biome=None):
    """(pred, clim, {ref_year: actual}, transform, outline); all NaN outside the region."""
    import rasterio as rio

    with rio.open(pred_path) as s:
        q = s.read(1).astype(np.float64)
        tr, crs, shape = s.transform, s.crs, s.shape
    q = np.clip(q, 0, 1)
    pred = to_prob(q, pos_weight, level, cal)
    del q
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
    inside, gdf = region_mask(shp, crs, tr, shape, biome)
    pred = np.where(inside, pred, np.nan)
    clim = np.where(inside, total / len(clim_years), np.nan)
    refs = {y: np.where(inside, r, np.nan).astype(np.float32) for y, r in refs.items()}
    return pred, clim, refs, tr, gdf


def plot(pred, comparisons, tr, gdf, out_png, year, risk_vmax=None, diff_vmax=None,
         annotate=False, absolutes=(), titles=None, footer=None, ti=None, ti_legend=None,
         interval=None):
    """Panel A = forecast; one difference panel per (label, reference map, basin note); one
    panel per (colorbar label, map) on panel A's scale. `titles` replace the panel letters;
    `footer` goes in small bold italic text in panel A's bottom-right corner; `ti` = TI outlines,
    `ti_legend` = their legend placement kwargs (default upper left); `interval` = (lo, hi)
    multipliers on panel A's total."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    risk = block_nanmean(pred, BLOCK_MAP) * 100
    pred_d = block_nanmean(pred, BLOCK_DIFF)
    diffs = [(pred_d - block_nanmean(ref, BLOCK_DIFF)) * 100 for _, ref, _ in comparisons]

    def extent(arr, b):
        h, w = arr.shape
        return [tr.c, tr.c + w * b * tr.a, tr.f + h * b * tr.e, tr.f]

    n = 1 + len(comparisons) + len(absolutes)
    ncol = 3 if n == 3 else 2
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.6, 6.4 * nrow), facecolor=SURFACE,
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    vmax = risk_vmax if risk_vmax is not None else float(np.nanpercentile(risk, 98))
    total = map_km2(pred, tr)
    pred_note = f"Fire affected:\n{area_label(total)}"
    if interval:
        lo, hi = interval
        pred_note += f"\nRange: {round(total * lo / 1e3, -1):.0f}–{round(total * hi / 1e3, -1):,.0f}k"
    panels = [(axes[0], axes[0].imshow(risk, extent=extent(risk, BLOCK_MAP), origin="upper",
                                       cmap=RISK_CMAP, vmin=0, vmax=vmax,
                                       interpolation="nearest", zorder=2),
               f"Predicted Fire Probability, {year} (%)", "max",
               pred_note if annotate and absolutes else None)]
    dmax = diff_vmax if diff_vmax is not None else float(np.nanpercentile(np.abs(diffs[0]), 98))
    cmap = LinearSegmentedColormap.from_list("diff", DIFF_CMAP)
    for ax, diff, (label, _, note) in zip(axes[1:], diffs, comparisons):
        im = ax.imshow(diff, extent=extent(diff, BLOCK_DIFF), origin="upper", cmap=cmap,
                       norm=TwoSlopeNorm(0, -dmax, dmax), interpolation="nearest", zorder=2)
        panels.append((ax, im, f"Difference from {label} (Percentage Points)", "both",
                       note if annotate else None))
    for ax, (label, m) in zip(axes[1 + len(comparisons):], absolutes):
        shown = block_nanmean(m, BLOCK_MAP) * 100
        im = ax.imshow(shown, extent=extent(shown, BLOCK_MAP), origin="upper",
                       cmap=RISK_CMAP, vmin=0, vmax=vmax, interpolation="nearest", zorder=2)
        panels.append((ax, im, label, "max",
                       f"Fire affected:\n{area_label(map_km2(m, tr))}" if annotate else None))

    minx, miny, maxx, maxy = gdf.total_bounds
    if footer or any(p[4] for p in panels):    # room below the basin for the notes
        miny -= (0.2 if footer else 0.14) * (maxy - miny)
    if titles and len(titles) != len(panels):
        raise ValueError(f"{len(titles)} titles for {len(panels)} panels")
    for (ax, im, label, extend, basin_note), letter in zip(panels, titles or "ABCDEFGH"):
        ax.set_facecolor(OUTSIDE)
        gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
        if ti is not None:
            handle = draw_ti(ax, ti)
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        bound_ticks(cb, extend)
        cb.set_label(label, fontsize=10.5, color=INK_SECONDARY)
        cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        cb.outline.set_visible(False)
        ax.text(0.0, 1.01, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
        if basin_note:
            ax.text(0.02, 0.03, basin_note, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=11, color=INK_PRIMARY, zorder=4)
    if ti is not None:
        ti_legend = ti_legend or dict(loc="upper left")
        panels[0][0].legend([handle], [ti_legend.pop("label", "Indigenous territory")],
                            frameon=False, fontsize=9.5, labelcolor=INK_PRIMARY, **ti_legend)
    if footer:
        first = panels[0][0]
        first.text(0.98, 0.03, footer, transform=first.transAxes, ha="right", va="bottom",
                   fontsize=9, fontweight="bold", style="italic", color=INK_PRIMARY, zorder=4)

    save_figure(fig, out_png, "forecast_fig", tight=True)
    plt.close(fig)


def plot_single(pred, tr, gdf, out_png, year, risk_vmax=None, note=None, title=None, ti=None):
    """Forecast panel only, vertical colorbar on the right with a ≥ top tick; `note` bottom-left."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    risk = block_nanmean(pred, BLOCK_MAP) * 100
    h, w = risk.shape
    vmax = risk_vmax if risk_vmax is not None else float(np.nanpercentile(risk, 98))
    fig, ax = plt.subplots(figsize=(7.4, 5.6), facecolor=SURFACE)
    im = ax.imshow(risk, extent=[tr.c, tr.c + w * BLOCK_MAP * tr.a, tr.f + h * BLOCK_MAP * tr.e, tr.f],
                   origin="upper", cmap=RISK_CMAP, vmin=0, vmax=vmax, interpolation="nearest", zorder=2)
    minx, miny, maxx, maxy = gdf.total_bounds
    ax.set_facecolor(OUTSIDE)
    gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
    if ti is not None:
        ax.legend([draw_ti(ax, ti)], ["Indigenous territory"], loc="upper left", frameon=False,
                  fontsize=9.5, labelcolor=INK_PRIMARY)
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.03, extend="max")
    ticks = [t for t in cb.get_ticks() if 0 <= t <= vmax]
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]] + [f"≥{ticks[-1]:g}"])
    cb.set_label(f"Predicted Fire Probability, {year} (%)", fontsize=10.5, color=INK_SECONDARY)
    cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    cb.outline.set_edgecolor(GRID)
    if title:
        ax.text(0.0, 1.01, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
    if note:
        ax.text(0.02, 0.03, note, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, color=INK_PRIMARY, zorder=4)

    save_figure(fig, out_png, "forecast_fig", tight=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--pred", default=None, help="default <PRED_ROOT>/<year>/preds_out.tif")
    ap.add_argument("--level_chips", nargs="+", default=None,
                    help="with --calibrator '': val-year chip dirs for the level factor")
    ap.add_argument("--level_factor", type=float, default=None,
                    help="with --calibrator '': use this level factor")
    ap.add_argument("--calibrator", default=CALIBRATOR, metavar="NPZ",
                    help="frozen Platt calibrator; '' = deflate + level factor")
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--clim_years", default=None, help="default 2013-<year - 1>")
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--risk_vmax", type=float, default=None,
                    help="panel A max in %%; default 98th percentile")
    ap.add_argument("--diff_vmax", type=float, default=None,
                    help="panel B +/- limit in pp; default 98th percentile")
    ap.add_argument("--ref_years", type=int, nargs="*", default=[],
                    help="extra panels: difference from these years' actual burned area")
    ap.add_argument("--extra_preds", nargs="*", default=[], metavar="YEAR=TIF",
                    help="extra panels: other years' forecasts (same grid) on panel A's scale")
    ap.add_argument("--actual_years", type=int, nargs="*", default=[],
                    help="extra panels: these years' actual burned fraction on panel A's scale")
    ap.add_argument("--annotate_total", action="store_true",
                    help="label panels with fire-affected area: change vs climatology and "
                         "--ref_years, and (with --extra_preds/--actual_years) every absolute panel")
    ap.add_argument("--interval", type=float, default=None, metavar="COVERAGE",
                    help="with --errors: prediction interval on panel A's note, e.g. 0.8")
    ap.add_argument("--errors", nargs="+", default=None, metavar="CSV",
                    help="held-out errors from ti_forecast_errors.py over the same region, first wins per year")
    ap.add_argument("--interval_cap", type=float, default=None, metavar="RATIO",
                    help="--interval: cap the upper end at RATIO x the climatology total, e.g. 2.21 "
                         "= MapBiomas Brazilian Amazon 1985-2025 max year / mean")
    ap.add_argument("--titles", nargs="*", default=None,
                    help="panel titles in plot order, replacing the A/B/C letters")
    ap.add_argument("--footer", default=None, help="small bold italic note in panel A's bottom-right corner")
    ap.add_argument("--single", action="store_true",
                    help="forecast panel only, right-hand colorbar, note = change vs climatology; "
                         "uses --titles[0] if given, ignores the other panel/footer options")
    ap.add_argument("--ti_shp", nargs="?", const=TI_SHP, default=None,
                    help=f"outline indigenous territories (bare flag = {TI_SHP})")
    ap.add_argument("--biome", default=None,
                    help=f"restrict to the basin ∩ this IBGE 'Bioma' in {BIOME_SHP} (e.g. Amazônia)")
    ap.add_argument("--out_png", default=None, help="default out/figures/fig_forecast_<year>.png")
    a = ap.parse_args()

    if not a.calibrator and a.level_factor is None and not a.level_chips:
        ap.error("--calibrator '' needs --level_factor or --level_chips")
    cal = load_calibrator(a.calibrator) if a.calibrator else None
    if cal is not None:
        level = None
        print(f"[forecast_fig] calibrator {a.calibrator}")
    else:
        level = a.level_factor or level_factor(a.level_chips, a.pos_weight)
        print(f"[forecast_fig] level factor (deflated expected / actual) = {level:.3f}")
    lo, _, hi = (a.clim_years or f"2013-{a.year - 1}").partition("-")
    clim_years = list(range(int(lo), int(hi or lo) + 1))
    if max(clim_years) >= a.year:
        raise ValueError(f"climatology {clim_years[0]}-{clim_years[-1]} reaches the forecast year {a.year}")
    pred_path = a.pred or os.path.join(PRED_ROOT, str(a.year), "preds_out.tif")
    out_png = a.out_png or f"out/figures/fig_forecast_{a.year}.png"
    if a.year in a.ref_years + a.actual_years:
        raise ValueError("a reference/actual year cannot be the forecast year")
    pred, clim, obs, tr, gdf = load(pred_path, a.label_dir, clim_years,
                                    sorted(set(a.ref_years) | set(a.actual_years)), a.shp,
                                    a.pos_weight, level, cal, a.biome)
    refs = {y: obs[y] for y in a.ref_years}
    import rasterio as rio
    absolutes = []
    for item in a.extra_preds:
        y, path = item.split("=", 1)
        with rio.open(path) as s:
            if s.transform != tr or s.shape != pred.shape:
                raise ValueError(f"{path} is not on the prediction grid")
            q = np.clip(s.read(1).astype(np.float64), 0, 1)
        extra = np.where(np.isnan(pred), np.nan, to_prob(q, a.pos_weight, level, cal))
        absolutes.append((f"Predicted Fire Probability, {y} (%)", extra))
        print(f"[forecast_fig] {y} forecast basin burned fraction: {np.nanmean(extra):.4f}")
    absolutes += [(f"Actual Burned Fraction, {y} (%)", obs[y]) for y in a.actual_years]
    print(f"[forecast_fig] basin burned fraction: forecast {np.nanmean(pred):.4f}, "
          f"climatology {np.nanmean(clim):.4f} (ratio {np.nanmean(pred) / np.nanmean(clim):.2f})")
    clim_label = f"{clim_years[0]}–{clim_years[-1]} mean"
    comparisons = [(f"{clim_years[0]}–{clim_years[-1]} Mean", clim, clim_label)]
    comparisons += [(f"{y} Actual", r, f"{y} actual") for y, r in refs.items()]
    comparisons = [(label, ref, "Fire affected: {}\nvs {} ({})".format(
        f"{np.nanmean(pred) / np.nanmean(ref) - 1:+.0%}".replace("-", "−"), note,
        area_label(map_km2(ref, tr))))
        for label, ref, note in comparisons]
    for _, ref, note in comparisons:
        print(f"[forecast_fig] {note.splitlines()[1]}: {np.nanmean(ref):.4f} ({note.splitlines()[0]})")
    for y in a.actual_years:
        print(f"[forecast_fig] {y} actual burned fraction: {np.nanmean(obs[y]):.4f}")
    ti = load_ti(a.ti_shp, gdf) if a.ti_shp else None
    interval = None
    if a.interval:
        if not a.errors:
            ap.error("--interval needs --errors")
        from make_ti_bar_figure import interval_factors
        lo, hi = interval_factors(a.errors, "total", a.interval, "t")
        if a.interval_cap:
            hi = min(hi, a.interval_cap * map_km2(clim, tr) / map_km2(pred, tr))
            print(f"[forecast_fig] capped upper multiplier x{hi:.2f} ({a.interval_cap} x climatology)")
        interval = (lo, hi)
    if a.single:
        change = f"{np.nanmean(pred) / np.nanmean(clim) - 1:+.0%}".replace("-", "−")
        plot_single(pred, tr, gdf, out_png, a.year, a.risk_vmax, f"{change} vs {clim_label}",
                    a.titles[0] if a.titles else None, ti)
        return
    plot(pred, comparisons, tr, gdf, out_png, a.year, a.risk_vmax, a.diff_vmax,
         a.annotate_total, absolutes, a.titles, a.footer, ti,
         # the biome's NW corner (Roraima) fills the upper left; use the empty SW corner
         dict(loc="lower left", bbox_to_anchor=(0, 0.13), label="Indigenous\nterritory")
         if a.biome else None, interval)


if __name__ == "__main__":
    main()
