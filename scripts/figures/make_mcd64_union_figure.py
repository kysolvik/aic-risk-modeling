"""SM figure: yearly MCD64A1 burned area vs union-of-4 fire-affected area inside the RAISG border.

MCD64A1 = tiles whose centre is inside (panel_raisg.parquet, as in the Nino 4 figure; no MCD64-only pixel
maps before 2022); union of 4 = exact pixel clip of the label mosaics, as in the results table. The two
rules differ by < 1% on the union totals. Fit statistics are printed for the caption, not drawn.
Usage: make_mcd64_union_figure.py [--years 2013-2025] [--from_csv CSV]"""

import argparse
import os

import numpy as np
import pandas as pd

from style import INK_PRIMARY, INK_SECONDARY, SURFACE, save_figure, style_axes

PANEL = "out/target_panel/panel_raisg.parquet"
PIXEL_KM2 = 0.463312716528 ** 2
POINT = "#0072b2"
# Label offsets in points where the default (right of the point) would collide: (dx, dy, ha)
OFFSETS = {2013: (7, -6, "left"), 2014: (-7, 2, "right"), 2015: (-7, 4, "right"), 2016: (-4, 10, "right"),
           2018: (-7, 5, "right"), 2022: (-8, 2, "right"), 2023: (-7, -3, "right")}


def build(years):
    from make_burn_bars_figure import annual_km2
    d = pd.read_parquet(PANEL, columns=["year", "burn_bd"])
    return pd.DataFrame({"mcd64_km2": d.groupby("year").burn_bd.sum().loc[years] * PIXEL_KM2,
                         "union4_km2": annual_km2(years)})


def plot(t, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = t.mcd64_km2.to_numpy() / 1e3, t.union4_km2.to_numpy() / 1e3
    fig, ax = plt.subplots(figsize=(6.2, 6.2), facecolor=SURFACE)
    style_axes(ax)
    lim = 600    # same range on both axes
    b, a = np.polyfit(x, y, 1)
    xs = np.array([50, x.max()])    # starts a little below the lowest year (84)
    ax.plot(xs, a + b * xs, "--", color=INK_SECONDARY, linewidth=1.5, label="Linear Regression", zorder=2)
    ax.scatter(x, y, s=52, color=POINT, edgecolor=SURFACE, linewidth=0.8, zorder=4)
    for yr, xi, yi in zip(t.index, x, y):
        dx, dy, ha = OFFSETS.get(yr, (7, 0, "left"))
        ax.annotate(str(yr), (xi, yi), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=9, color=INK_PRIMARY, zorder=5)
    ax.set(xlim=(0, lim), ylim=(0, lim), xticks=range(0, lim + 1, 100), yticks=range(0, lim + 1, 100))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=9.5, length=0)
    ax.set_xlabel("MCD64A1 Burned Area (Thousand km²)", fontsize=11)
    ax.set_ylabel("Union of Four Products, Fire-Affected Area (Thousand km²)", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    save_figure(fig, out_png, "mcd64_union", tight=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2013-2025")
    ap.add_argument("--from_csv", default=None)
    ap.add_argument("--out_png", default="out/figures/fig_sm_mcd64_vs_union4_raisg.png")
    a = ap.parse_args()
    if a.from_csv:
        t = pd.read_csv(a.from_csv, index_col="year")
    else:
        lo, hi = map(int, a.years.split("-"))
        t = build(list(range(lo, hi + 1)))
        t.to_csv(os.path.splitext(a.out_png)[0] + ".csv", float_format="%.1f")
    from scipy.stats import pearsonr, spearmanr
    b, c = np.polyfit(t.mcd64_km2, t.union4_km2, 1)
    ratio = t.union4_km2 / t.mcd64_km2
    print((t / 1e3).round(1).assign(ratio=ratio.round(2)).to_string())
    print(f"[mcd64_union] n {len(t)}, Pearson r {pearsonr(*t.T.values)[0]:.3f}, Spearman {spearmanr(*t.T.values)[0]:.3f}, "
          f"fit y = {c / 1e3:.0f}k + {b:.2f} x, ratio {ratio.min():.2f}-{ratio.max():.2f}, "
          f"mean of totals {t.union4_km2.sum() / t.mcd64_km2.sum():.2f}")
    plot(t, a.out_png)


if __name__ == "__main__":
    main()
