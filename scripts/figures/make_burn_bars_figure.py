"""Talk figure: annual fire-affected area in the Amazon basin (union-of-4 labels), one year highlighted.

Same quantity as the timeline / forecast notes (463 m fire-affected pixels x pixel area, RAISG basin).
Usage: make_burn_bars_figure.py [--years 2013-2025] [--highlight 2024] [--from_csv CSV]"""

import argparse
import os

import numpy as np

from style import INK_PRIMARY, INK_SECONDARY, LABEL_DIR, SHP, SURFACE, save_figure, style_axes

BAR = "#b9b6ae"
HIGHLIGHT = "#d55e00"
DPI = 300             # PNG resolution; --dpi overrides
GRID_REF = "out/operational/preds/factored_v5cut_nocwd_yeargain/2027/preds_out.tif"   # grid only


def annual_km2(years, label_dir=LABEL_DIR, shp=SHP, grid_ref=GRID_REF):
    import pandas as pd
    import rasterio as rio
    from aic_risk_modeling.eval.chips import basin_mask
    from make_ti_bar_figure import actual_km2
    with rio.open(grid_ref) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    region, _ = basin_mask(shp, crs, tr, shape)
    px_km2 = abs(tr.a * tr.e) / 1e6
    return pd.Series({y: actual_km2(label_dir, y, region, tr, shape, px_km2) for y in years},
                     name="fire_affected_km2").rename_axis("year")


def plot(s, highlight, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = s.to_numpy() / 1e3
    years = s.index.to_numpy()
    fig, ax = plt.subplots(figsize=(10.0, 5.2), facecolor=SURFACE)
    style_axes(ax, grid_axis="y")
    ax.bar(years, v, width=0.72, color=[HIGHLIGHT if y == highlight else BAR for y in years],
           zorder=3)
    mean = v.mean()
    ax.axhline(mean, color=INK_SECONDARY, linewidth=1.8, linestyle=":", zorder=4)
    ax.text(1.01, mean, f"Mean\n{years[0]}–{str(years[-1])[2:]}", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=14, color=INK_SECONDARY, clip_on=False)
    if highlight in s.index:
        h = s[highlight] / 1e3
        ax.annotate(f"{h:.0f}k km²", (highlight, h), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=16, fontweight="bold", color=HIGHLIGHT)
    ax.set_xticks(years[::2])
    ax.set_xlim(years[0] - 0.6, years[-1] + 0.6)
    ax.set_ylim(0, v.max() * 1.14)
    ax.tick_params(colors=INK_SECONDARY, labelsize=14, length=0)
    ax.set_ylabel("Fire-Affected Area,\nAmazon Basin (Thousand km²)", fontsize=15, color=INK_SECONDARY)
    save_figure(fig, out_png, "burn_bars", tight=True, dpi=DPI)
    plt.close(fig)


def main():
    global DPI
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2013-2025")
    ap.add_argument("--highlight", type=int, default=2024)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--from_csv", default=None)
    ap.add_argument("--out_png", default="out/figures/fig_burn_bars_talk.png")
    ap.add_argument("--dpi", type=int, default=DPI, help="PNG resolution (poster: 600)")
    a = ap.parse_args()
    DPI = a.dpi
    if a.from_csv:
        import pandas as pd
        s = pd.read_csv(a.from_csv, index_col="year")["fire_affected_km2"]
    else:
        lo, _, hi = a.years.partition("-")
        s = annual_km2(range(int(lo), int(hi or lo) + 1), a.label_dir)
        s.to_csv(os.path.splitext(a.out_png)[0] + ".csv")
    print((s / 1e3).round(1).to_string())
    r = s.rank(ascending=False).astype(int)
    print(f"[burn_bars] {a.highlight}: {s[a.highlight] / 1e3:.1f}k km², rank {r[a.highlight]} of {len(s)}, "
          f"x{s[a.highlight] / s.mean():.2f} the mean; next highest {s.drop(a.highlight).max() / 1e3:.1f}k")
    plot(s, a.highlight, a.out_png)


if __name__ == "__main__":
    main()
