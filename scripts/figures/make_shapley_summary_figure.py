#!/usr/bin/env python
"""Figure: share of the total Shapley effect per driver group, whole region vs the riskiest 10% of area.

Share = the group's mean absolute Shapley value over pixels / the sum over groups. The CSV also has the
means in percentage points (uncalibrated model probability) and each group's share of the map's variance.
Usage: make_shapley_summary_figure.py [--year 2027] [--attr_root DIR] [--from_csv]"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from make_shapley_maps import SIMPLE_PANELS
from style import INK_PRIMARY, SHP, SURFACE, save_figure, style_axes

ATTR_ROOT = "out/operational/attr/factored_v5cut_nocwd_yeargain"
LABELS = dict(SIMPLE_PANELS, shapley_terrain_water="Terrain & Water")
TOP = 0.10
SERIES = [("share_all", "Whole Region", "#5b8fc7"), ("share_top", "Riskiest 10% of Area", "#b10026")]


def summarize(path, shp):
    import rasterio
    from aic_risk_modeling.eval.chips import basin_mask
    with rasterio.open(path) as s:
        names = list(s.descriptions)
        inside, _ = basin_mask(shp, s.crs, s.transform, s.shape)

    def band(name):
        with rasterio.open(path) as s:
            return s.read(names.index(name) + 1)[inside]

    groups = [n for n in names if n.startswith("shapley_")]
    with ThreadPoolExecutor(3) as ex:
        risk, base, *vals = ex.map(band, ["risk", "risk_all_drivers_baseline", *groups])
    ok = np.isfinite(risk)
    risk = risk[ok].astype("f8")
    top = risk >= np.quantile(risk, 1 - TOP)
    dev, total = risk - risk.mean(), base[ok].astype("f8")
    rows = []
    for g, v in zip(groups, vals):
        v = v[ok].astype("f8")
        total += v
        rows.append({"group": g, "mean_pp": v.mean() * 100, "mean_abs_pp": np.abs(v).mean() * 100,
                     "mean_abs_top_pp": np.abs(v[top]).mean() * 100,
                     "variance_share": 100 * (v * dev).mean() / (dev ** 2).mean()})
    if np.abs(total - risk).max() > 1e-4:
        raise SystemExit("Shapley values do not add up to the predicted risk")
    t = pd.DataFrame(rows)
    t["share_all"] = 100 * t.mean_abs_pp / t.mean_abs_pp.sum()
    t["share_top"] = 100 * t.mean_abs_top_pp / t.mean_abs_top_pp.sum()
    return t.sort_values("mean_abs_pp", ascending=False)


def plot(t, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.3), facecolor=SURFACE)
    style_axes(ax)
    y, h = np.arange(len(t))[::-1], 0.36
    for k, (col, label, color) in enumerate(SERIES):
        at = y + (0.5 - k) * (h + 0.03)
        ax.barh(at, t[col], h, color=color, label=label, zorder=3)
        for yy, v in zip(at, t[col]):
            ax.text(v + 0.7, yy, f"{v:.0f}%", va="center", fontsize=10.5, color=INK_PRIMARY)
    ax.set_yticks(y, [LABELS[g] for g in t.group], fontsize=12, color=INK_PRIMARY)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 52)
    ax.set_xlabel("Share of Total Effect on Predicted Fire Probability (%)", fontsize=11.5, color=INK_PRIMARY)
    ax.tick_params(length=0)
    ax.legend(facecolor=SURFACE, edgecolor="none", framealpha=1, fontsize=11, loc="lower right")
    save_figure(fig, out_png, "shapley_summary", tight=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--attr_root", default=ATTR_ROOT)
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--out_png", default=None, help="default out/figures/fig_shapley_summary_<year>.png")
    ap.add_argument("--from_csv", action="store_true", help="redraw from the CSV next to --out_png")
    a = ap.parse_args()
    out = a.out_png or f"out/figures/fig_shapley_summary_{a.year}.png"
    csv = os.path.splitext(out)[0] + ".csv"
    if a.from_csv:
        t = pd.read_csv(csv)
    else:
        t = summarize(os.path.join(a.attr_root, str(a.year), "attr_shap.tif"), a.shp)
        t.to_csv(csv, index=False, float_format="%.5g")
    print(t.round(2).to_string(index=False))
    plot(t, out)


if __name__ == "__main__":
    main()
