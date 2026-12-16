"""Talk slide: a deliberately simple MTSViT diagram, same style as make_simple_architecture_figure.py.

inputs -> temporal transformer (per 1.9 km patch, cross-attends to climate indices) + pixel
encoders -> spatial transformer (patches across the chip) -> upsample + conv head (with the
full-res pixel features) -> + frozen year offset -> fire probability.
Matches the v58_gamma recipe (configs/cv/mtsvit_v3p_union4_gamma, src/.../train/mtsvit.py).
Usage: make_simple_mstvit_figure.py [--out_png PATH]"""

import argparse

from make_architecture_figure import ENCODER_FILL, INPUT_FILL, OUTPUT_FILL, TERM_FILL
from make_simple_architecture_figure import (BODY_PT, BOX_LW, EDGE, FIRE, HEADER_PT, LAND_USE,
                                             TITLE_PT, WEATHER, arrow, box)
from style import INK_PRIMARY, SURFACE, save_figure

W, H = 110.0, 40.0          # canvas units: 1 unit = 0.1 in

INPUTS = [
    ([("Land use", LAND_USE), (" + ", INK_PRIMARY), ("fire history", FIRE)], "10 years"),
    ([("Weather", WEATHER), (" + vegetation", INK_PRIMARY)], "12 months"),
    ([("Climate indices", WEATHER)], "ENSO, Atlantic"),
    ("Terrain + vegetation", "Static + last year"),
    ("Location", "Chip center"),
]


def cbox(ax, x0, y0, x1, y1, title, body, fill):
    """Centred multi-line box: bold title over a smaller body."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=fill, edgecolor=EDGE, linewidth=BOX_LW, zorder=2))
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    nt, nb = title.count("\n") + 1, (body.count("\n") + 1) if body else 0
    # Rough vertical centring: title lines ~2.4 units, body lines ~1.9 units, 0.8 gap.
    total = 2.4 * nt + (0.8 + 1.9 * nb if nb else 0)
    top = ym + total / 2
    ax.text(xm, top, title, ha="center", va="top", fontsize=TITLE_PT, fontweight="bold",
            color=INK_PRIMARY, linespacing=1.15, zorder=3)
    if body:
        ax.text(xm, top - 2.4 * nt - 0.8, body, ha="center", va="top", fontsize=BODY_PT,
                color=INK_PRIMARY, linespacing=1.25, zorder=3)


def draw(ax):
    from matplotlib.patches import Circle
    top, bottom, gap = 35.4, 0.6, 1.2
    for x, label in ((14.0, "Inputs"), (41.0, "Time"), (62.0, "Space"), (81.0, "Pixels"),
                     (102.0, "Output")):
        ax.text(x, 38.4, label, ha="center", va="center", fontsize=HEADER_PT,
                fontweight="bold", color=INK_PRIMARY)

    n = len(INPUTS)
    bh = (top - bottom - gap * (n - 1)) / n
    rows = []
    for i, (t, b) in enumerate(INPUTS):
        y1 = top - i * (bh + gap)
        box(ax, 0.5, y1 - bh, 27.5, y1, t, b, INPUT_FILL)
        rows.append((y1 - bh, y1, y1 - bh / 2))

    # Time: temporal transformer beside the first three inputs; pixel encoders beside the last two
    tt = (32.0, rows[2][0], 50.0, top)
    cbox(ax, *tt, "Temporal\ntransformer", "Each 1.9 km patch,\nacross years/months;\nreads climate indices",
         ENCODER_FILL)
    pe = (32.0, bottom, 50.0, rows[3][1])
    cbox(ax, *pe, "Pixel\nencoders", "U-Net, location,\npixel MLPs", ENCODER_FILL)
    for k in range(3):
        arrow(ax, [(27.5, rows[k][2]), (tt[0], rows[k][2])])
    for k in (3, 4):
        arrow(ax, [(27.5, rows[k][2]), (pe[0], rows[k][2])])

    # Space: spatial transformer over the upper part, so the full-res skip can pass beneath it
    st = (54.0, rows[2][0], 70.0, top)
    cbox(ax, *st, "Spatial\ntransformer", "Patches attend\nacross the\n59 km chip", TERM_FILL)
    yt = (tt[1] + tt[3]) / 2
    arrow(ax, [(tt[2], yt), (st[0], yt)])
    # pixel encoders -> spatial transformer (as patch tokens) and -> head (full resolution)
    yp = (pe[1] + pe[3]) / 2
    xs = 62.0
    arrow(ax, [(pe[2], yp), (xs, yp), (xs, st[1])])

    # Pixels: upsample + conv head spans the full height
    hd = (74.0, bottom + 7.5, 88.0, top)
    cbox(ax, *hd, "Upsample\n+ conv head", "Back to\n463 m pixels", TERM_FILL)
    arrow(ax, [(xs, yp), (hd[0], yp)])
    ax.text((xs + hd[0]) / 2, yp - 1.6, "Full resolution", ha="center", va="top",
            fontsize=BODY_PT - 1, style="italic", color=INK_PRIMARY)
    ys = (st[1] + st[3]) / 2
    arrow(ax, [(st[2], ys), (hd[0], ys)])

    # Year offset + sum -> probability
    sx, sy, r = 91.0, ys, 2.0
    ax.add_patch(Circle((sx, sy), r, facecolor=SURFACE, edgecolor=EDGE,
                        linewidth=BOX_LW, zorder=3))
    ax.text(sx, sy, "Σ", ha="center", va="center", fontsize=16, color=INK_PRIMARY, zorder=4)
    arrow(ax, [(hd[2], sy), (sx - r, sy)])
    yr = (89.5, bottom, 109.5, bottom + 6.5)
    cbox(ax, *yr, "Year", "Basin-wide shift", TERM_FILL)
    arrow(ax, [(sx, yr[3]), (sx, sy - r)])
    out = (94.5, sy - 3.0, 109.5, top)
    cbox(ax, *out, "Fire\nprobability", "463 m pixels,\nnext year", OUTPUT_FILL)
    arrow(ax, [(sx + r, sy), (out[0], sy)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_png", default="out/figures/fig_architecture_mstvit_simple_talk.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / 10, H / 10), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    draw(ax)
    save_figure(fig, a.out_png, "simple_mstvit")
    plt.close(fig)


if __name__ == "__main__":
    main()
