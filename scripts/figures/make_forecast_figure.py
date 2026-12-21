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
from style import (BIOME_SHP, CALIBRATOR, DIFF_CMAP, GRID, INK_PRIMARY, INK_SECONDARY, LABEL_DIR, MAP_BLOCK,
                   OUTSIDE, RISK_CMAP, SHADE, SHP, SURFACE, TI_COLOR, TI_SHP, panel_box, save_figure, smooth_outline,
                   talk_png, talk_scale)

PRED_ROOT = "out/cv/preds/factored_v3p_union4_monthlyattn_wide_yeargain/final_all"
DPI = 300             # PNG resolution; --dpi overrides
BLOCK_MAP = BLOCK_DIFF = MAP_BLOCK    # ~5 km; also smooths the k/13 steps of a 13-year pixel climatology
MASKED_COLOR = "#cfcdc6"    # --forest_only: in-region pixels masked out (non-forest)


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


def forest_climatology(label_dir, years, region, tr, forest_dir):
    """(mean yearly burned forest fraction per pixel, burned share of forest per BLOCK_DIFF block) over
    `years`, each year inside its own previous-year forest."""
    from make_ti_bar_figure import forest_masks, read_grid
    burned, forest = (np.zeros(region.shape, np.float32) for _ in range(2))
    for y in years:
        f = forest_masks(y, tr, region.shape, forest_dir)[0] & region
        burned += (read_grid(os.path.join(label_dir, f"label_{y}.tif"), tr, region.shape) > 0) & f
        forest += f
    share = block_nanmean(forest, BLOCK_DIFF)
    blocks = np.divide(block_nanmean(burned, BLOCK_DIFF), share, out=np.full(share.shape, np.nan), where=share > 0)
    return np.where(region, burned / len(years), np.nan), blocks


def mask_blocks(blocks, masked, b):
    """NaN the b x b blocks where most of the region's pixels are masked out (`masked` =
    (region, label, keep)); block means otherwise come from the kept pixels only."""
    if masked is None:
        return blocks
    region, _, keep = masked
    share = block_nanmean(np.where(region, keep, np.nan).astype(np.float32), b)
    return np.where(share >= 0.5, blocks, np.nan)


def draw_masked(ax, masked, tr, b, label):
    """Grey under the data layer wherever the region has pixels (data NaN there = masked out);
    returns a legend handle."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    under = block_nanmean(np.where(masked, 1.0, np.nan).astype(np.float32), b)
    h, w = under.shape
    ax.imshow(under, extent=[tr.c, tr.c + w * b * tr.a, tr.f + h * b * tr.e, tr.f], origin="upper",
              cmap=ListedColormap([MASKED_COLOR]), vmin=0, vmax=2, interpolation="nearest",
              zorder=1.9)
    return Patch(facecolor=MASKED_COLOR, edgecolor="none", label=label)


def plot(pred, comparisons, tr, gdf, out_png, year, risk_vmax=None, diff_vmax=None,
         annotate=False, absolutes=(), titles=None, footer=None, ti=None, ti_legend=None,
         interval=None, talk=False, countries=None, masked=None, pred_label=None):
    """countries: GeoDataFrame of country polygons (gdf's CRS), drawn as thin outlines.
    Panel A = forecast; one difference panel per (label, reference map or its BLOCK_DIFF
    blocks, basin note); one
    panel per (colorbar label, map) on panel A's scale. `titles` replace the panel letters;
    `footer` goes in small bold italic text in panel A's bottom-right corner; `ti` = TI outlines,
    `ti_legend` = their legend placement kwargs (default upper left); `interval` = (lo, hi)
    multipliers on panel A's total; `masked` = (region mask, legend label): grey where the
    region's data are NaN (e.g. non-forest)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    risk = mask_blocks(block_nanmean(pred, BLOCK_MAP) * 100, masked, BLOCK_MAP)
    pred_d = block_nanmean(pred, BLOCK_DIFF)
    diffs = [mask_blocks((pred_d - (block_nanmean(ref, BLOCK_DIFF) if ref.shape == pred.shape else ref)) * 100,
                         masked, BLOCK_DIFF) for _, ref, _ in comparisons]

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
               pred_label or f"Predicted Fire Probability, {year} (%)", "max",
               pred_note if annotate and (absolutes or talk) else None)]
    dmax = diff_vmax if diff_vmax is not None else float(np.nanpercentile(np.abs(diffs[0]), 98))
    cmap = LinearSegmentedColormap.from_list("diff", DIFF_CMAP)
    for ax, diff, (label, _, note) in zip(axes[1:], diffs, comparisons):
        im = ax.imshow(diff, extent=extent(diff, BLOCK_DIFF), origin="upper", cmap=cmap,
                       norm=TwoSlopeNorm(0, -dmax, dmax), interpolation="nearest", zorder=2)
        panels.append((ax, im, f"Difference from {label} (Percentage Points)", "both",
                       note if annotate else None))
    for ax, (label, m) in zip(axes[1 + len(comparisons):], absolutes):
        shown = mask_blocks(block_nanmean(m, BLOCK_MAP) * 100, masked, BLOCK_MAP)
        im = ax.imshow(shown, extent=extent(shown, BLOCK_MAP), origin="upper",
                       cmap=RISK_CMAP, vmin=0, vmax=vmax, interpolation="nearest", zorder=2)
        panels.append((ax, im, label, "max",
                       f"Fire affected:\n{area_label(map_km2(m, tr))}" if annotate else None))

    minx, miny, maxx, maxy = gdf.total_bounds
    if footer or any(p[4] for p in panels):    # room below the basin for the notes
        miny -= (0.2 if footer else 0.14) * (maxy - miny)
    if countries is not None:
        # widen to show the continent's west coast (within the view's latitudes), with the
        # same basin-to-frame margin on the east
        from shapely.geometry import box as _box
        import geopandas as gpd
        parts = gpd.GeoSeries([countries.union_all()], crs=countries.crs).explode(index_parts=False)
        mainland = parts.iloc[[int(np.argmax(parts.area.to_numpy()))]]    # the continent, no islands
        band = mainland.clip(_box(minx - (maxx - minx), miny, maxx, maxy))
        pad = minx - band.total_bounds[0] + 0.015 * (maxx - minx)
        if pad > 0:
            minx, maxx = minx - pad, maxx + pad
        # keep the figure's proportions: pad the short side (equally) to COUNTRIES_MAP_ASPECT, panels pulled together, figure height set so each map fills its
        # cell (colorbar = map width)
        dy = ((maxx - minx) / COUNTRIES_MAP_ASPECT - (maxy - miny)) / 2
        if dy >= 0:
            miny, maxy = miny - dy, maxy + dy
        else:    # too tall: widen instead, equally on both sides
            dx = ((maxy - miny) * COUNTRIES_MAP_ASPECT - (maxx - minx)) / 2
            minx, maxx = minx - dx, maxx + dx
        wspace = 0.12    # room for the colorbars' end tick labels
        fig.subplots_adjust(wspace=wspace)
        sp = fig.subplotpars
        cell_w = fig.get_figwidth() * (sp.right - sp.left) / (ncol + wspace * (ncol - 1))
        map_h = cell_w * (maxy - miny) / (maxx - minx)
        fig.set_figheight(nrow * map_h / (1 - 0.05 - 0.04) / (sp.top - sp.bottom))
    if titles and len(titles) != len(panels):
        raise ValueError(f"{len(titles)} titles for {len(panels)} panels")
    # notes sit over the country lines: give them a background
    note_box = (dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5) if countries is not None
                else None)
    for (ax, im, label, extend, basin_note), letter in zip(panels, titles or "ABCDEFGH"):
        if masked is not None:
            mask_handle = draw_masked(ax, masked[0], tr, BLOCK_MAP if extend == "max" else BLOCK_DIFF,
                                      masked[1])
        ax.set_facecolor(OUTSIDE)
        if countries is not None:    # ocean white, land outside the basin grey
            ax.set_facecolor("white")
            countries.plot(ax=ax, color=SHADE, edgecolor="none", zorder=1)
            countries.boundary.plot(ax=ax, color=COUNTRY_LINE, linewidth=0.4, zorder=2.5)
        gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
        if ti is not None:
            handle = draw_ti(ax, ti)
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        panel_box(ax)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        bound_ticks(cb, extend)
        cb.set_label(label, fontsize=10.5, color=INK_SECONDARY)
        cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        cb.outline.set_visible(False)
        if countries is not None and not titles:    # letter inside the frame, top right
            ax.text(0.98, 0.975, letter, transform=ax.transAxes, ha="right", va="top",
                    fontsize=15, fontweight="bold", color=INK_PRIMARY, zorder=4)
        else:
            ax.text(0.0, 1.01, letter, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=13, fontweight="bold", color=INK_PRIMARY)
        if basin_note:
            ax.text(0.02, 0.03, basin_note, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=11, color=INK_PRIMARY, zorder=4, bbox=note_box)
    if ti is not None:
        ti_legend = ti_legend or dict(loc="upper left")
        panels[0][0].legend([handle], [ti_legend.pop("label", "Indigenous territory")],
                            frameon=False, fontsize=9.5, labelcolor=INK_PRIMARY, **ti_legend)
    elif masked is not None:
        panels[0][0].legend(handles=[mask_handle], loc="upper left", frameon=False, fontsize=9.5,
                            labelcolor=INK_PRIMARY)
    if footer:
        first = panels[0][0]
        first.text(0.98, 0.03, footer, transform=first.transAxes, ha="right", va="bottom",
                   fontsize=9, fontweight="bold", style="italic", color=INK_PRIMARY, zorder=4,
                   bbox=note_box)

    if talk:
        talk_scale(fig, lines=1.3)
        out_png = talk_png(out_png)
    save_figure(fig, out_png, "forecast_fig", tight=True, dpi=DPI)
    plt.close(fig)


def plot_single(pred, tr, gdf, out_png, year, risk_vmax=None, note=None, title=None, ti=None,
                cb_label=None, talk=False, masked=None):
    """Forecast panel only, vertical colorbar on the right with a ≥ top tick; `note` bottom-left.
    `pred` can be any fraction map (e.g. an actual year, with its own `cb_label`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    risk = mask_blocks(block_nanmean(pred, BLOCK_MAP) * 100, masked, BLOCK_MAP)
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
    elif masked is not None:
        ax.legend(handles=[draw_masked(ax, masked[0], tr, BLOCK_MAP, masked[1])], loc="upper left",
                  frameon=False, fontsize=9.5, labelcolor=INK_PRIMARY)
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    panel_box(ax)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.03, extend="max")
    ticks = [t for t in cb.get_ticks() if 0 <= t <= vmax]
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]] + [f"≥{ticks[-1]:g}"])
    cb.set_label(cb_label or f"Predicted Fire Probability, {year} (%)", fontsize=10.5,
                 color=INK_SECONDARY)
    cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    cb.outline.set_edgecolor(GRID)
    if title:
        ax.text(0.0, 1.01, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
    if note:
        # talk: two lines, so the note stays in the empty SW corner
        ax.text(0.02, 0.03, note.replace(": ", ":\n", 1) if talk else note, transform=ax.transAxes,
                ha="left", va="bottom",
                fontsize=11, color=INK_PRIMARY, zorder=4)

    if talk:
        talk_scale(fig, lines=1.3)
        out_png = talk_png(out_png)
    save_figure(fig, out_png, "forecast_fig", tight=True, dpi=DPI)
    plt.close(fig)


NE_ADMIN1 = "../data/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"
SA_ALBERS = "+proj=aea +lat_0=-32 +lon_0=-60 +lat_1=-5 +lat_2=-42 +datum=WGS84 +units=m +no_defs"
SA_BBOX = (-82.0, -56.5, -34.0, 13.0)    # lon/lat; fire stays basin-only, this is context


def plot_single_context(pred, tr, gdf, out_png, year, admin_shp, risk_vmax=None, note=None,
                        title=None, cb_label=None, talk=False):
    """plot_single zoomed out to South America with country outlines (SA Albers equal-area)."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    from shapely.geometry import box

    risk = (block_nanmean(pred, BLOCK_MAP) * 100).astype(np.float32)
    h, w = risk.shape
    src_tr = tr * Affine.scale(BLOCK_MAP)
    src_crs = gdf.crs
    dst_tr, dw, dh = calculate_default_transform(
        src_crs, SA_ALBERS, w, h, *rio_bounds(src_tr, w, h))
    risk_sa = np.full((dh, dw), np.nan, np.float32)
    reproject(risk, risk_sa, src_transform=src_tr, src_crs=src_crs, dst_transform=dst_tr,
              dst_crs=SA_ALBERS, resampling=Resampling.nearest, src_nodata=np.nan,
              dst_nodata=np.nan)
    basin = gdf.to_crs(SA_ALBERS)

    adm = gpd.read_file(admin_shp, bbox=SA_BBOX)
    adm = adm[adm["admin"] != "South Georgia and the Islands"]
    adm = gpd.clip(adm.set_geometry(adm.make_valid()), box(*SA_BBOX))    # drops metropolitan France etc.
    countries = adm.dissolve("admin").to_crs(SA_ALBERS)
    view = gpd.GeoSeries([box(*SA_BBOX)], crs="EPSG:4326").to_crs(SA_ALBERS).total_bounds

    vmax = risk_vmax if risk_vmax is not None else float(np.nanpercentile(risk, 98))
    fig, ax = plt.subplots(figsize=(6.6, 8.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    countries.plot(ax=ax, color=OUTSIDE_LAND, edgecolor="none", zorder=1)
    im = ax.imshow(risk_sa, extent=[dst_tr.c, dst_tr.c + dw * dst_tr.a,
                                    dst_tr.f + dh * dst_tr.e, dst_tr.f],
                   origin="upper", cmap=RISK_CMAP, vmin=0, vmax=vmax, interpolation="nearest",
                   zorder=2)
    countries.boundary.plot(ax=ax, color=COUNTRY_LINE, linewidth=0.6, zorder=3)
    basin.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.8, zorder=4)
    ax.set_xlim(view[0], view[2])
    ax.set_ylim(view[1], view[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    panel_box(ax)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.03, extend="max",
                      shrink=0.6)
    ticks = [t for t in cb.get_ticks() if 0 <= t <= vmax]
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]] + [f"≥{ticks[-1]:g}"])
    cb.set_label(cb_label or f"Predicted Fire Probability, {year} (%)", fontsize=10.5,
                 color=INK_SECONDARY)
    cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    cb.outline.set_edgecolor(GRID)
    if title:
        ax.text(0.0, 1.01, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
    if note:    # the Atlantic in the SE corner is empty
        ax.text(0.97, 0.03, note.replace(": ", ":\n", 1), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11, color=INK_PRIMARY, zorder=5)
    if talk:
        talk_scale(fig, lines=1.3)
        out_png = talk_png(out_png)
    save_figure(fig, out_png, "forecast_fig", tight=True, dpi=DPI)
    plt.close(fig)


COUNTRIES_MAP_ASPECT = 1.05    # --countries: map width / height (sets the figure's proportions)
OUTSIDE_LAND = "#e9e7e2"
COUNTRY_LINE = "#9a9893"


def load_countries(admin_shp, crs, gdf):
    """Natural Earth admin-1 dissolved to countries around the basin, in `crs` (local file, no download)."""
    import geopandas as gpd
    from shapely.geometry import box
    w, so, e, n = gdf.to_crs("EPSG:4326").total_bounds
    bbox = (w - 25, so - 25, e + 25, n + 25)    # well past any zoomed-out view
    adm = gpd.read_file(admin_shp, bbox=bbox)
    adm = gpd.clip(adm.set_geometry(adm.make_valid()), box(*bbox))
    return adm.dissolve("admin").to_crs(crs)


def rio_bounds(transform, w, h):
    from rasterio.transform import array_bounds
    return array_bounds(h, w, transform)    # (west, south, east, north)


def main():
    global DPI, BLOCK_MAP, BLOCK_DIFF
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
    ap.add_argument("--smooth_outline", action="store_true",
                    help="draw the region outline smoothed (for the biogeographic limit)")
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
    ap.add_argument("--single_actual", action="store_true",
                    help="with --single and one --actual_years Y: map Y's actual burned fraction "
                         "instead of the forecast (note = its fire-affected area)")
    ap.add_argument("--talk", action="store_true",
                    help="presentation pass (bigger text/lines) -> *_talk.png")
    ap.add_argument("--south_america", nargs="?", const=NE_ADMIN1, default=None, metavar="ADMIN1_SHP",
                    help="with --single: zoom out to South America + country outlines")
    ap.add_argument("--countries", nargs="?", const=NE_ADMIN1, default=None, metavar="ADMIN1_SHP",
                    help=f"multi-panel layout: thin country outlines (bare flag = {NE_ADMIN1})")
    ap.add_argument("--forest_only", action="store_true",
                    help="mask out non-forest (grey); totals are forest only. Every year, past ones "
                         "included, uses its own previous-year MapBiomas forest (>= 50%%; 2023 is the "
                         "newest, used after 2024, as in the model inputs)")
    ap.add_argument("--forest_dir", default=None, help="default make_ti_bar_figure.FOREST_DIR")
    ap.add_argument("--block", type=int, default=BLOCK_MAP,
                    help="map cell in 463 m pixels: 8 = 3.7 km, 11 = 5.1 km, 22 = 10.2 km (totals unaffected)")
    ap.add_argument("--dpi", type=int, default=DPI, help="PNG resolution (poster: 600)")
    ap.add_argument("--observed", action="store_true",
                    help="panel A = --year's actual fire-affected fraction (labels, no model or calibrator) "
                         "instead of a forecast; the mean may include --year")
    a = ap.parse_args()
    DPI = a.dpi
    BLOCK_MAP = BLOCK_DIFF = a.block

    if not a.calibrator and a.level_factor is None and not a.level_chips:
        ap.error("--calibrator '' needs --level_factor or --level_chips")
    cal = load_calibrator(a.calibrator) if a.calibrator else None
    if a.observed:
        cal, a.pred = (lambda q: q), os.path.join(a.label_dir, f"label_{a.year}.tif")    # labels as 0/1
    if cal is not None:
        level = None
        print(f"[forecast_fig] calibrator {a.calibrator}")
    else:
        level = a.level_factor or level_factor(a.level_chips, a.pos_weight)
        print(f"[forecast_fig] level factor (deflated expected / actual) = {level:.3f}")
    lo, _, hi = (a.clim_years or f"2013-{a.year - 1}").partition("-")
    clim_years = list(range(int(lo), int(hi or lo) + 1))
    if max(clim_years) >= a.year and not a.observed:
        raise ValueError(f"climatology {clim_years[0]}-{clim_years[-1]} reaches the forecast year {a.year}")
    pred_path = a.pred or os.path.join(PRED_ROOT, str(a.year), "preds_out.tif")
    out_png = a.out_png or f"out/figures/fig_forecast_{a.year}.png"
    if a.year in a.ref_years + a.actual_years:
        raise ValueError("a reference/actual year cannot be the forecast year")
    pred, clim, obs, tr, gdf = load(pred_path, a.label_dir, clim_years,
                                    sorted(set(a.ref_years) | set(a.actual_years)), a.shp,
                                    a.pos_weight, level, cal, a.biome)
    if a.smooth_outline:
        gdf = smooth_outline(gdf)
    masked, clim_map = None, clim
    if a.forest_only:
        from make_ti_bar_figure import FOREST_DIR, forest_masks
        region = ~np.isnan(pred)
        forest, _ = forest_masks(a.year, tr, pred.shape, a.forest_dir or FOREST_DIR)
        print(f"[forecast_fig] forest only: {(region & forest).sum() / region.sum():.1%} of the "
              f"region's pixels")
        pred = np.where(forest, pred, np.nan)
        fdir = a.forest_dir or FOREST_DIR
        clim, clim_map = forest_climatology(a.label_dir, clim_years, region, tr, fdir)
        obs = {y: np.where(forest_masks(y, tr, pred.shape, fdir)[0], r, np.nan).astype(np.float32)
               for y, r in obs.items()}
        masked = (region, "Non-forest", forest)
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
    pred_km2 = map_km2(pred, tr)
    print(f"[forecast_fig] fire affected: forecast {pred_km2 / 1e3:.1f}k km², climatology "
          f"{map_km2(clim, tr) / 1e3:.1f}k km² (ratio {pred_km2 / map_km2(clim, tr):.2f})")
    clim_label = f"{clim_years[0]}–{clim_years[-1]} mean"
    comparisons = [(f"{clim_years[0]}–{clim_years[-1]} Mean", clim, clim_label)]
    comparisons += [(f"{y} Actual", r, f"{y} actual") for y, r in refs.items()]
    comparisons = [(label, clim_map if ref is clim else ref, "Fire affected: {}\nvs {} ({})".format(
        f"{pred_km2 / map_km2(ref, tr) - 1:+.0%}".replace("-", "−"), note,
        area_label(map_km2(ref, tr))))
        for label, ref, note in comparisons]
    for _, _, note in comparisons:
        print("[forecast_fig] " + " ".join(note.splitlines()))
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
    if a.single and a.single_actual:
        if len(a.actual_years) != 1:
            ap.error("--single_actual needs exactly one --actual_years")
        y = a.actual_years[0]
        if a.south_america:
            plot_single_context(obs[y], tr, gdf, out_png, y, a.south_america, a.risk_vmax,
                                f"Fire affected: {area_label(map_km2(obs[y], tr))}",
                                a.titles[0] if a.titles else None,
                                cb_label=f"Fire-Affected Fraction, {y} (%)", talk=a.talk)
            return
        plot_single(obs[y], tr, gdf, out_png, y, a.risk_vmax,
                    f"Fire affected: {area_label(map_km2(obs[y], tr))}",
                    a.titles[0] if a.titles else None, ti,
                    cb_label=f"Fire-Affected Fraction, {y} (%)", talk=a.talk)
        return
    if a.single:
        change = f"{pred_km2 / map_km2(clim, tr) - 1:+.0%}".replace("-", "−")
        plot_single(pred, tr, gdf, out_png, a.year, a.risk_vmax, f"{change} vs {clim_label}",
                    a.titles[0] if a.titles else None, ti, talk=a.talk, masked=masked)
        return
    plot(pred, comparisons, tr, gdf, out_png, a.year, a.risk_vmax, a.diff_vmax,
         a.annotate_total, absolutes, a.titles, a.footer, ti,
         # the biome's NW corner (Roraima) fills the upper left; use the empty SW corner
         dict(loc="lower left", bbox_to_anchor=(0, 0.13), label="Indigenous\nterritory")
         if a.biome else None, interval, talk=a.talk,
         countries=load_countries(a.countries, gdf.crs, gdf) if a.countries else None,
         masked=masked, pred_label=f"Fire-Affected Fraction, {a.year} (%)" if a.observed else None)


if __name__ == "__main__":
    main()
