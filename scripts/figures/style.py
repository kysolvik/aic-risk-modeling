"""House style shared by the manuscript figure scripts."""

import os

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "white"            # page background: pure white, never tinted
GRID = "#e4e3de"
OUTSIDE = "white"            # map background outside the basin; use panel_box() to frame the panel
SHADE = "#f2f1ee"            # grey that means something: land on context maps, forecast-year bands
RISK_CMAP = "YlOrRd"
MAP_BLOCK = 11               # map cell in 463 m pixels: 11 = 5.1 km, the standard for every map
DIFF_CMAP = ["#0072b2", "#f7f7f7", "#d55e00"]   # below -> zero -> above

SHP = "../data/Limites_RAISG_2025/Lim_Raisg.shp"
BIOGEO_SHP = "../data/Limites_RAISG_2025/Lim_Biogeografico.shp"    # Amazon biome (biogeographic limit)
CALIBRATOR = "out/cv/calibrator_platt_cv2018_2023.npz"
LABEL_DIR = "out/label_mosaics_v3p_union4"
TI_SHP = "../data/terras_indigenas/Tis_junho2026/Tis_TerritoriosIndigenas.shp"    # RAISG
BIOME_SHP = "../data/biomes/lm_bioma_250.shp"    # IBGE 1:250k
ECOREGION_SHP = "../data/ecoregions/Biomes_and_Ecoregions_2017.shp"    # RESOLVE 2017 (updated WWF), CC-BY 4.0
TI_COLOR = "#6a3d9a"    # purple: distinct from both the risk and difference colormaps


def use_arial():
    """Arial for all text (house font for every figure); fonttype 42 keeps PDF text editable."""
    import matplotlib
    matplotlib.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})


use_arial()    # on import, so every figure script gets it


def smooth_outline(gdf, d=10_000):
    """Region outline for drawing only (masks use the exact limit): closed then opened by `d` m, else
    the biogeographic limit's fjord-like Andean edge prints as a thick smear."""
    out = gdf[["geometry"]].copy()
    out["geometry"] = gdf.buffer(d).buffer(-2 * d).buffer(d).simplify(463)
    return out


def panel_box(ax):
    """Thin frame around a map panel (instead of background shading)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK_SECONDARY)
        sp.set_linewidth(0.8)


def style_axes(ax, grid_axis="both"):
    """Surface background, light grid behind the data, left/bottom spines only."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)


def talk_scale(fig, font=1.35, lines=1.5):
    """Presentation pass on a finished figure: scale every text, line width and marker size
    (explicit fontsize= values included, which rcParams can't reach). Re-check layout after."""
    import numpy as np
    from matplotlib.collections import Collection, LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * font)
    for ln in fig.findobj(Line2D):
        ln.set_linewidth(ln.get_linewidth() * lines)
        ln.set_markersize(ln.get_markersize() * lines)
        ln.set_markeredgewidth(ln.get_markeredgewidth() * lines)
    for c in fig.findobj(Collection):
        if isinstance(c, LineCollection):
            c.set_linewidths(np.asarray(c.get_linewidths()) * lines)
            continue
        sizes = c.get_sizes() if hasattr(c, "get_sizes") else []
        if len(sizes):
            c.set_sizes(sizes * lines ** 2)


def talk_ink(fig):
    """Every grey or faded text (labels, ticks, legends, notes) becomes INK_PRIMARY.
    Coloured text (e.g. orange/blue year labels) and white text are left alone."""
    from matplotlib.colors import to_rgba
    from matplotlib.text import Text

    def grey(c):
        r, g, b, a = to_rgba(c)
        return max(r, g, b) - min(r, g, b) < 0.06 and max(r, g, b) < 0.9

    for ax in fig.axes:    # future ticks too (tick labels are rebuilt at draw time)
        for axis in (ax.xaxis, ax.yaxis):
            labels = axis.get_ticklabels()
            if not labels or grey(labels[0].get_color()):
                axis.set_tick_params(labelcolor=INK_PRIMARY)
    for t in fig.findobj(Text):
        if grey(t.get_color()):
            t.set_color(INK_PRIMARY)
            t.set_alpha(None)


def talk_png(out_png):
    """`fig.png` -> `fig_talk.png` (the paper figure stays untouched)."""
    stem, ext = os.path.splitext(out_png)
    return f"{stem}_talk{ext}"


def save_figure(fig, out_png, tag, tight=False, dpi=300):
    """Write `out_png` at `dpi` (default 300) plus a matching .pdf. Text is black by default:
    talk_ink turns grey text black whichever script drew it (coloured and white text stay)."""
    talk_ink(fig)
    kw = {"facecolor": SURFACE}
    if tight:
        kw["bbox_inches"] = "tight"
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi, **kw)
    fig.savefig(os.path.splitext(out_png)[0] + ".pdf", **kw)
    print(f"[{tag}] wrote {out_png} (+ .pdf)")
