"""Per-year figure: calibrated risk (A) and per-group Shapley maps (B..) with shared colour scales.

Reads make_shapley_figure.py's block-mean cache. Shapley values are relative to a synthetic
grid-average pixel and on the deflated scale; A is calibrated.
Usage: make_shapley_maps.py [--years 2024] [--attr_root DIR --cache NPZ --out_prefix NAME]
                            [--groups shapley_land_use_human ...] [--talk]"""

import argparse
import os

import numpy as np

from make_shapley_figure import ATTR_ROOT, CACHE, OLD_BLOCK, cached_groups, compute, outline
from style import (CALIBRATOR, DIFF_CMAP, GRID, INK_PRIMARY, INK_SECONDARY, OUTSIDE,
                   RISK_CMAP, SHP, SURFACE, panel_box, save_figure, smooth_outline)


def load_cache(years, attr_root, cache, calibrator, shp):
    if os.path.exists(cache):
        data = dict(np.load(cache))
        missing = [y for y in years if f"blocks_{y}" not in data]
        if not missing:
            return data, outline(shp)
        print(f"[shapley_maps] cache lacks {missing}; rebuilding")
    data, gdf = compute(years, attr_root, calibrator, shp)
    np.savez_compressed(cache, **data)
    return data, gdf


def plot_year(data, gdf, year, risk_vmax, shap_vmax, out_png, groups=None, talk=False,
              talk_layout="2x2"):
    """groups: cache group keys to draw (default all, in cache order); talk: 2x2 presentation
    layout (risk + 3 groups), no letters, larger text, plain-language Shapley colorbar;
    talk_layout="row": the 3 groups side by side, no risk panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    a, c, e, f = (data["transform"][i] for i in (0, 2, 4, 5))
    blocks = data[f"blocks_{year}"]
    h, w = blocks.shape[1:]
    block = int(data.get("block", OLD_BLOCK))
    extent = [c, c + w * block * a, f + h * block * e, f]
    minx, miny, maxx, maxy = gdf.total_bounds
    diff_cmap = LinearSegmentedColormap.from_list("diff", DIFF_CMAP)
    diff_norm = TwoSlopeNorm(0, -shap_vmax, shap_vmax)

    panels = [(blocks[0] * 100, "Burn Probability", RISK_CMAP, None)]
    panels += [(blocks[gi + 1] * 100, label, diff_cmap, diff_norm)
               for gi, (key, label, _) in enumerate(cached_groups(data))
               if groups is None or key in groups]
    if talk and talk_layout == "row":
        return _plot_talk_row(panels[1:], extent, gdf, out_png)
    if talk:
        return _plot_talk(panels, extent, gdf, risk_vmax, out_png)
    if len(panels) <= 3:
        fig = plt.figure(figsize=(13.2, 4.9), facecolor=SURFACE)
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.035], hspace=0.12, wspace=0.05)
        axes = np.array([fig.add_subplot(gs[0, k]) for k in range(len(panels))])
        risk_cax, shap_cax = gs[1, 0], gs[1, 1:]
    else:
        fig = plt.figure(figsize=(13.2, 9.4), facecolor=SURFACE)
        gs = fig.add_gridspec(5, 3, height_ratios=[1, 0.035, 0.17, 1, 0.035],
                              hspace=0.12, wspace=0.05)
        axes = np.array([[fig.add_subplot(gs[r, k]) for k in range(3)] for r in (0, 3)])
        risk_cax, shap_cax = gs[1, 0], gs[4, 1]
    ims = []
    for k, (ax, (arr, label, cmap, norm)) in enumerate(zip(axes.flat, panels)):
        ax.set_facecolor(OUTSIDE)
        kw = {"norm": norm} if norm is not None else {"vmin": 0, "vmax": risk_vmax}
        ims.append(ax.imshow(np.ma.masked_invalid(arr), extent=extent, origin="upper", cmap=cmap,
                             interpolation="nearest", zorder=2, **kw))
        gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.6, zorder=3)
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        panel_box(ax)
        ax.text(0.0, 1.015, "ABCDEF"[k], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=13, fontweight="bold", color=INK_PRIMARY)
        ax.text(0.065, 1.015, label, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, color=INK_PRIMARY)

    def colorbar(im, cax, label, extend):
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend)
        cb.set_label(label, fontsize=10.5, color=INK_SECONDARY)
        cb.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        cb.outline.set_edgecolor(GRID)

    colorbar(ims[0], fig.add_subplot(risk_cax), "Calibrated Burn Probability (%)", "max")
    colorbar(ims[1], fig.add_subplot(shap_cax), "Shapley Value (Percentage Points)", "both")

    save_figure(fig, out_png, "shapley_maps", tight=True)
    plt.close(fig)


def _talk_map(ax, arr, cmap, norm, extent, gdf, title, kw):
    """One talk-style map panel (shared by the 2x2 and row layouts)."""
    minx, miny, maxx, maxy = gdf.total_bounds
    ax.set_facecolor(OUTSIDE)
    im = ax.imshow(np.ma.masked_invalid(arr), extent=extent, origin="upper", cmap=cmap,
                   interpolation="nearest", zorder=2, norm=norm, **kw)
    gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    panel_box(ax)
    ax.set_title(title, fontsize=17, color=INK_PRIMARY, pad=6)
    return im


def _shap_colorbar(fig, im, cax):
    """Plain-language Shapley colorbar (talk layouts)."""
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Effect on Fire Probability (Percentage Points)", fontsize=18, color=INK_PRIMARY,
                 labelpad=8)
    cb.ax.tick_params(colors=INK_PRIMARY, labelsize=16, length=0, pad=5)
    cb.outline.set_visible(False)
    lo, hi = im.norm.vmin, im.norm.vmax
    cb.set_ticks([lo, lo / 2, 0, hi / 2, hi],
                 labels=[f"≤−{abs(lo):.0f}\nLowers Risk", f"−{abs(lo) / 2:.0f}", "0", f"+{hi / 2:.0f}",
                         f"≥+{hi:.0f}\nRaises Risk"])
    return cb


SIMPLE_PANELS = [("shapley_land_use_human", "Land Use / Human"), ("shapley_fire_history", "Fire History"),
                 ("shapley_climate_weather", "Climate & Weather"), ("shapley_vegetation", "Vegetation Trends")]


def plot_simple(data, gdf, year, shap_vmax, out_png):
    """Paper 2x2: the four main driver groups (no risk map, no Terrain + Water), one colorbar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    a, c, e, f = (data["transform"][i] for i in (0, 2, 4, 5))
    blocks, block = data[f"blocks_{year}"], int(data.get("block", OLD_BLOCK))
    h, w = blocks.shape[1:]
    extent = [c, c + w * block * a, f + h * block * e, f]
    keys = [g[0] for g in cached_groups(data)]
    cmap = LinearSegmentedColormap.from_list("diff", DIFF_CMAP)
    norm = TwoSlopeNorm(0, -shap_vmax, shap_vmax)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 10.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.14, hspace=0.12, wspace=0.04)
    for ax, letter, (key, label) in zip(axes.flat, "ABCD", SIMPLE_PANELS):
        im = _talk_map(ax, blocks[keys.index(key) + 1] * 100, cmap, norm, extent, gdf, "", {})
        ax.text(0.0, 1.015, letter, transform=ax.transAxes, va="bottom", fontsize=18,
                fontweight="bold", color=INK_PRIMARY)
        ax.text(0.065, 1.015, label, transform=ax.transAxes, va="bottom", fontsize=16, color=INK_PRIMARY)
    _shap_colorbar(fig, im, fig.add_axes([0.2, 0.095, 0.6, 0.022]))
    save_figure(fig, out_png, "shapley_maps", tight=True)
    plt.close(fig)


def _plot_talk_row(panels, extent, gdf, out_png):
    """1x3: the three Shapley group maps side by side, one Shapley colorbar centred underneath."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(panels) != 3:
        raise SystemExit(f"--talk_layout row draws 3 groups; got {len(panels)}")
    fig = plt.figure(figsize=(16.5, 5.6), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, wspace=0.04)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    ims = [_talk_map(ax, arr, cmap, norm, extent, gdf, label, {})
           for ax, (arr, label, cmap, norm) in zip(axes, panels)]
    for ax, letter in zip(axes, "ABC"):
        ax.text(0.97, 0.97, letter, transform=ax.transAxes, ha="right", va="top", fontsize=22,
                fontweight="bold", color=INK_PRIMARY, zorder=4)
    # Equal-aspect maps don't fill their grid cell: hang the colorbar off the drawn map bottom.
    for ax in axes:
        ax.apply_aspect()
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    bottom = min(ax.get_position().y0 for ax in axes)
    width = 0.6 * (right - left)
    cax = fig.add_axes([left + 0.2 * (right - left), bottom - 0.10, width, 0.055])
    _shap_colorbar(fig, ims[0], cax)
    save_figure(fig, out_png, "shapley_maps", tight=True)
    plt.close(fig)


def _plot_talk(panels, extent, gdf, risk_vmax, out_png):
    """2x2: risk | group 1 / group 2 | group 3; risk colorbar under A, Shapley under the bottom row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(panels) != 4:
        raise SystemExit(f"--talk draws risk + 3 groups; got {len(panels) - 1} groups")
    minx, miny, maxx, maxy = gdf.total_bounds
    fig = plt.figure(figsize=(11.0, 11.0), facecolor=SURFACE)
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 0.06, 0.34, 1, 0.06], hspace=0.10, wspace=0.04)
    axes = [fig.add_subplot(gs[r, k]) for r in (0, 3) for k in (0, 1)]
    ims = []
    for ax, (arr, label, cmap, norm) in zip(axes, panels):
        ax.set_facecolor(OUTSIDE)
        kw = {"norm": norm} if norm is not None else {"vmin": 0, "vmax": risk_vmax}
        ims.append(ax.imshow(np.ma.masked_invalid(arr), extent=extent, origin="upper", cmap=cmap,
                             interpolation="nearest", zorder=2, **kw))
        gdf.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.7, zorder=3)
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        panel_box(ax)
        ax.set_title("Fire Probability" if norm is None else label, fontsize=17,
                     color=INK_PRIMARY, pad=6)

    def colorbar(im, cax, label, ticks_fmt=None):
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=18, color=INK_PRIMARY, labelpad=8)
        cb.ax.tick_params(colors=INK_PRIMARY, labelsize=16, length=0, pad=5)
        cb.outline.set_visible(False)
        return cb

    cb = colorbar(ims[0], fig.add_subplot(gs[1, 0]), "Predicted Fire Probability (%)")
    step = 10 if risk_vmax >= 30 else 5
    ticks = list(np.arange(0, risk_vmax - 0.4 * step, step)) + [risk_vmax]
    cb.set_ticks(ticks, labels=[f"{t:.0f}" for t in ticks[:-1]] + [f"≥{ticks[-1]:.0f}"])
    shap_cax = fig.add_subplot(gs[4, :])
    pos = shap_cax.get_position()
    shap_cax.set_position([pos.x0 + pos.width * 0.1, pos.y0, pos.width * 0.8, pos.height])
    cb = colorbar(ims[1], shap_cax, "Effect on Fire Probability (Percentage Points)")
    lo, hi = ims[1].norm.vmin, ims[1].norm.vmax
    cb.set_ticks([lo, lo / 2, 0, hi / 2, hi],
                 labels=[f"≤−{abs(lo):.0f}\nLowers Risk", f"−{abs(lo) / 2:.0f}", "0", f"+{hi / 2:.0f}",
                         f"≥+{hi:.0f}\nRaises Risk"])
    save_figure(fig, out_png, "shapley_maps", tight=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--risk_vmax", type=float, default=None,
                    help="%%; default pooled 98th percentile")
    ap.add_argument("--shap_vmax", type=float, default=None,
                    help="pp; default pooled 98th percentile of |value|")
    ap.add_argument("--attr_root", default=ATTR_ROOT)
    ap.add_argument("--cache", default=CACHE, help="block-mean cache; one per attr_root")
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--smooth_outline", action="store_true",
                    help="draw the region outline smoothed (for the biogeographic limit)")
    ap.add_argument("--out_dir", default="out/figures")
    ap.add_argument("--out_prefix", default="fig_shapley_maps", help="writes <prefix>_<year>.png")
    ap.add_argument("--groups", nargs="+", default=None,
                    help="group keys to draw, e.g. shapley_land_use_human shapley_fire_history "
                         "shapley_climate_weather (default all)")
    ap.add_argument("--talk", action="store_true",
                    help="2x2 presentation layout (needs exactly 3 --groups) -> <prefix>_<year>_talk.png")
    ap.add_argument("--talk_layout", choices=["2x2", "row"], default="2x2",
                    help="--talk: row = the 3 groups side by side, no risk map -> <prefix>_<year>_row_talk.png")
    ap.add_argument("--simple", action="store_true",
                    help="paper 2x2 of the four main groups only -> <prefix>_<year>_simple.png")
    a = ap.parse_args()

    data, gdf = load_cache(a.years, a.attr_root, a.cache, a.calibrator, a.shp)
    if a.smooth_outline:
        gdf = smooth_outline(gdf)
    cached = [int(y) for y in data["years"]]
    stack = np.stack([data[f"blocks_{y}"] for y in cached])
    risk_vmax = a.risk_vmax or float(np.nanpercentile(stack[:, 0] * 100, 98))
    shap_vmax = a.shap_vmax or float(np.nanpercentile(np.abs(stack[:, 1:]) * 100, 98))
    print(f"[shapley_maps] shared scales over {cached}: risk 0-{risk_vmax:.1f}%, "
          f"Shapley +/-{shap_vmax:.1f} pp")
    for y in a.years:
        if a.simple:
            plot_simple(data, gdf, y, shap_vmax, os.path.join(a.out_dir, f"{a.out_prefix}_{y}_simple.png"))
            continue
        row = a.talk and a.talk_layout == "row"
        name = f"{a.out_prefix}_{y}{'_row' if row else ''}{'_talk' if a.talk else ''}.png"
        plot_year(data, gdf, y, risk_vmax, shap_vmax, os.path.join(a.out_dir, name),
                  groups=a.groups, talk=a.talk, talk_layout=a.talk_layout)


if __name__ == "__main__":
    main()
