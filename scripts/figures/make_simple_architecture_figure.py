"""A deliberately simple Factored Fusion diagram (11 x 4 in), for the talk and the paper.

inputs -> encoders -> four logit terms, fine to coarse (ignition / spread / regional intensity /
year) -> sum. --model operational (default, the 2027 model): 17 x 17 spread conv, year term from Nino 4.
--model paper (the evaluated model): 9 x 9, year term from SOI + last year's burned area. For the detailed version see
make_architecture_figure.py / make_operational_architecture_figure.py.
A *_talk.png output keeps the talk's coloured inputs and term names (Ignition, Spread).
Usage: make_simple_architecture_figure.py [--model paper] [--out_png PATH]"""

import argparse
import os

from make_architecture_figure import ARROW, ENCODER_FILL, INPUT_FILL
from style import INK_PRIMARY, SURFACE, save_figure

W, H = 110.0, 40.0          # canvas units: 1 unit = 0.1 in
TITLE_PT, BODY_PT, HEADER_PT = 13.5, 11.0, 14.0
EDGE, BOX_LW = "#7a7872", 1.9                   # box outlines (talk: bolder than the paper figure)
# Input-name colours, by driver family (the rest stay black)
LAND_USE, WEATHER, FIRE = "#a6761d", "#0072b2", "#c04e00"   # yellow-brown, blue, burnt orange
TERM_FILLS = ["#fdd49e", "#fdbb84", "#fc9e72", "#f8845c"]   # orange-red, light -> dark, fine -> coarse
DPI = 300             # PNG resolution; --dpi overrides
OUTPUT_FILL = "#e0452f"                                    # red (black text keeps ~5:1 contrast)

INPUTS = [  # (title, body); the first four feed the encoders, the last goes to "Regional Intensity"
    ([("Land use", LAND_USE), (" + ", INK_PRIMARY), ("fire history", FIRE)], "10 years"),
    ([("Weather", WEATHER)], "12 months"),
    ("Terrain + vegetation", "Static + last year"),
    ("Location", "Chip center"),
    ([("Climate indices", WEATHER)], "ENSO, Atlantic"),
]
TERMS = [  # fine to coarse; the climate indices feed the last two
    ("Ignition", "Per-pixel MLP"),
    ("Spread", "17×17 conv, center-masked"),
    ("Regional Intensity", "32×32 pool"),
    ("Year", "Basin-wide regression\nfrom Niño 4 index"),
]
PAPER_TERMS = [TERMS[0], ("Spread", "9×9 conv, center-masked"), TERMS[2],
               ("Year", "Basin-wide regression from\nSOI + last year's burned area")]


def rich_text(ax, x, y, parts, fontsize, ha="left"):
    """Bold one-line title whose words carry their own colours: parts = [(text, colour), ...]."""
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    row = HPacker(children=[TextArea(t, textprops=dict(color=c, fontsize=fontsize,
                                                       fontweight="bold"))
                            for t, c in parts], pad=0, sep=0, align="baseline")
    ax.add_artist(AnnotationBbox(row, (x, y), xycoords="data", frameon=False, pad=0,
                                 box_alignment=({"left": 0, "center": 0.5}[ha], 0.5), zorder=3))


def box(ax, x0, y0, x1, y1, title, body, fill, center=False):
    """Rounded box, bold title over an optional body. title: str, or [(text, colour), ...]."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=fill, edgecolor=EDGE, linewidth=BOX_LW, zorder=2))
    parts = [(title, INK_PRIMARY)] if isinstance(title, str) else title
    xt, ha = ((x0 + x1) / 2, "center") if center else (x0 + 1.0, "left")
    ym = (y0 + y1) / 2
    k = body.count("\n") if body else 0    # extra body lines: title up, body down, gap kept
    kt = title.count("\n") if isinstance(title, str) else 0    # extra title lines, likewise
    yt = ym + ((1.3 if center else 0.9) if body else 0) + 0.45 * k + 0.9 * kt
    if kt:    # multi-line plain title: ordinary text, lines aligned like the box
        ax.text(xt, yt, title, ha=ha, va="center", multialignment=ha, fontsize=TITLE_PT,
                fontweight="bold", color=INK_PRIMARY, zorder=3)
    elif parts[0][0]:
        rich_text(ax, xt, yt, parts, TITLE_PT, ha)
    if body:
        ax.text(xt, ym - (1.6 if center else 1.3) - 0.4 * k - 0.5 * kt, body, ha=ha,
                va="center", fontsize=BODY_PT, color=INK_PRIMARY, zorder=3)


def arrow(ax, pts):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=ARROW, linewidth=1.3, zorder=1, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, linewidth=1.3,
                                shrinkA=0, shrinkB=0, mutation_scale=13))


PAPER_NAMES = {"Ignition": "Pixel History", "Spread": "Nearby Effects"}


def draw(ax, terms=TERMS, talk=True):
    """talk: coloured input names and the talk's term names; else black inputs and PAPER_NAMES."""
    if not talk:
        terms = [(PAPER_NAMES.get(t, t), b) for t, b in terms]
    from matplotlib.patches import Circle
    top, bottom, gap = 35.4, 0.6, 1.2
    hdr_y = 38.4
    for x, label in ((14.0, "Inputs"), (41.0, "Encoders"), (68.0, "Four terms (logits)"),
                     (99.5, "Output")):
        ax.text(x, hdr_y, label, ha="center", va="center", fontsize=HEADER_PT,
                fontweight="bold", color=INK_PRIMARY)

    # Inputs
    n = len(INPUTS)
    bh = (top - bottom - gap * (n - 1)) / n
    in_y = []
    for i, (t, b) in enumerate(INPUTS):
        y1 = top - i * (bh + gap)
        if not talk and not isinstance(t, str):
            t = "".join(word for word, _ in t)
        box(ax, 0.5, y1 - bh, 27.5, y1, t, b, INPUT_FILL)
        in_y.append(y1 - bh / 2)

    # Encoders: temporal transformers beside the two time series, MLPs beside the two static
    # inputs; their outputs join on one line (concatenated) that feeds the first three terms
    encs = [((32.5, in_y[1] - bh / 2, 49.5, top), "Temporal\ntransformers"),
            ((32.5, in_y[3] - bh / 2, 49.5, in_y[2] + bh / 2), "MLPs")]
    for enc, label in encs:
        box(ax, *enc, "", None, ENCODER_FILL, center=True)
        ax.text((enc[0] + enc[2]) / 2, (enc[1] + enc[3]) / 2, label, ha="center", va="center",
                fontsize=TITLE_PT, color=INK_PRIMARY, linespacing=1.35, zorder=3)
    enc = encs[0][0]
    for y in in_y[:4]:
        arrow(ax, [(27.5, y), (enc[0], y)])

    # Terms
    m = len(terms)
    th = (top - bottom - gap * (m - 1)) / m
    term_y = []
    for i, (t, b) in enumerate(terms):
        y1 = top - i * (th + gap)
        box(ax, 55.0, y1 - th, 81.0, y1, t, b, TERM_FILLS[i])
        term_y.append(y1 - th / 2)
    xj = 51.2    # join line, left of the climate-index branch at 52.2
    enc_mid = [(e[1] + e[3]) / 2 for e, _ in encs]
    for y in enc_mid:
        ax.plot([enc[2], xj], [y, y], color=ARROW, linewidth=1.3, zorder=1, solid_capstyle="butt")
    ax.plot([xj, xj], [min(enc_mid + term_y[:3]), max(enc_mid + term_y[:3])], color=ARROW,
            linewidth=1.3, zorder=1, solid_capstyle="projecting")
    for y in term_y[:3]:
        arrow(ax, [(xj, y), (55.0, y)])
    # Climate indices -> Year (straight across: the input row sits inside the Year box's span)
    # and -> Regional Intensity (as context, branching up to enter below the encoder arrow)
    assert term_y[3] - th / 2 < in_y[4] < term_y[3] + th / 2
    xc = 52.2
    y_where = term_y[2] - th / 2 + 1.4
    arrow(ax, [(27.5, in_y[4]), (55.0, in_y[4])])
    arrow(ax, [(xc, in_y[4]), (xc, y_where), (55.0, y_where)])

    # Sum -> sigmoid -> probability
    sx, sy, r = 85.0, (top + bottom) / 2, 2.1
    ax.add_patch(Circle((sx, sy), r, facecolor=SURFACE, edgecolor=EDGE,
                        linewidth=BOX_LW, zorder=3))
    ax.text(sx, sy, "Σ", ha="center", va="center", fontsize=16, color=INK_PRIMARY, zorder=4)
    for y in term_y:
        arrow(ax, [(81.0, y), (sx - r * 0.9, sy + (y - sy) * 0.12)])
    out = (89.5, sy - 6.0, 109.5, sy + 6.0)
    box(ax, *out, "Next-Year\nFire Probability", "463 m", OUTPUT_FILL, center=True)
    arrow(ax, [(sx + r, sy), (out[0], sy)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_png", default="out/figures/fig_architecture_simple_talk.png")
    ap.add_argument("--model", choices=["operational", "paper"], default="operational")
    ap.add_argument("--dpi", type=int, default=DPI, help="PNG resolution (poster: 600)")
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
    draw(ax, PAPER_TERMS if a.model == "paper" else TERMS,
         talk=os.path.splitext(a.out_png)[0].endswith("_talk"))
    save_figure(fig, a.out_png, "simple_arch", dpi=a.dpi)
    plt.close(fig)


if __name__ == "__main__":
    main()
