"""Box-and-whisker version of the results table: spread over the 10 validation fold-years, with the
2024 and 2025 test years marked (models with a test score only).

Whiskers run from the lowest to the highest fold-year (no outlier rule: n = 10). A single year has no
RMSE of totals, so that panel shows each year's absolute error after calibration (platt_totals_region.py);
the table's RMSE is the root mean square of these.
A dashed line separates baselines and models; the table's Random row is left out.
Numbers come from the same files as scripts/analysis/make_results_table.py."""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import INK_PRIMARY, INK_SECONDARY, save_figure, style_axes

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
from make_results_table import KKM2_PER_PX, N_FOLD_YEARS, REF, ROWS

YEAR_COLORS = {2024: "#d55e00", 2025: "#0072b2"}
BOX = "#d5d4cf"
PANELS = [("pr_auc", "PR-AUC"), ("top10_pct", "Fire in Riskiest 10% of Area (%)"),
          ("eco_r2", "Ecoregion R²"), ("abs_err", "Error in Annual Fire-Affected Area (Thousand km²)")]


def load(cv):
    """One row per (arch, stage, fold, year) with the per-year scores."""
    keys = ["arch", "stage", "fold_id", "year"]
    s = pd.read_csv(f"{cv}/protocol_scores.csv")
    refs = [s[s.arch == REF].assign(arch=k, pr_auc=lambda d, k=k: d[f"{k}_pr_auc"]) for k in ("persist", "clim")]
    df = pd.concat([s, *refs])[keys + ["pr_auc"]]
    pl = pd.read_csv(f"{cv}/platt_totals.csv")
    eco = pd.read_csv(f"{cv}/ecoregion_scores.csv")
    px = pd.read_csv(f"{cv}/pixel_scores.csv")
    pl["abs_err"] = (pl.E_platt - pl.A).abs() * KKM2_PER_PX
    px["top10_pct"] = 100 * px.top10_capture
    for t, col in ((px, "top10_pct"), (eco, "eco_r2"), (pl, "abs_err")):
        df = df.merge(t[keys + [col]], on=keys, how="left", validate="1:1")
    assert df.notna().all().all(), df[df.isna().any(axis=1)]
    return df

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv_dir", default="out/cv/region_raisg")
    ap.add_argument("--out", default="out/figures/fig_scores_boxplot_raisg.png")
    a = ap.parse_args()
    df = load(a.cv_dir)
    rows = [(n, k) for n, k, _ in ROWS if k in set(df.arch)]    # table order, top to bottom
    n_base = sum(kind == "ref" for _, k, kind in ROWS if k in set(df.arch))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True)
    for ax, letter, (col, label) in zip(axes.flat, "ABCD", PANELS):
        style_axes(ax, "x")
        ax.axhline(n_base - 0.5, color=INK_SECONDARY, linewidth=1, linestyle=(0, (5, 4)), zorder=1)
        for y, (name, key) in enumerate(rows):
            d = df[df.arch == key]
            val, test = d[d.stage == "folds"][col], d[d.stage == "final"].set_index("year")[col]
            assert len(val) == N_FOLD_YEARS and len(test) in (0, 2), (name, len(val), len(test))
            line = {"color": INK_SECONDARY, "linewidth": 1.1}
            ax.boxplot(val, positions=[y], orientation="horizontal", widths=0.5, whis=(0, 100),
                       patch_artist=True, manage_ticks=False, zorder=2,
                       boxprops={"facecolor": BOX, "edgecolor": INK_SECONDARY, "linewidth": 1.1},
                       medianprops={"color": INK_PRIMARY, "linewidth": 1.8}, whiskerprops=line, capprops=line)
            for yr, v in test.items():
                ax.plot(v, y, "o", ms=9, color=YEAR_COLORS[yr], mec="white", mew=1, zorder=5)
            print(f"{col:11s} {name:17s} val [{val.min():.3f}, {val.max():.3f}]", "test", test.round(3).to_dict())
        ax.set_xlabel(label, fontsize=13)
        ax.locator_params(axis="x", nbins=6)
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=15)
        ax.tick_params(length=0, labelsize=12)
    axes[0, 0].set_yticks(range(len(rows)), [n for n, _ in rows])
    axes[0, 0].set_ylim(len(rows) - 0.4, -0.6)
    axes[1, 1].set_xlim(left=0)

    def mark(marker, face, edge, label):
        return Line2D([], [], ls="", marker=marker, ms=9, mfc=face, mec=edge, label=label)
    fig.legend(handles=[Patch(facecolor=BOX, edgecolor=INK_SECONDARY, label="Validation, 2018–2023"),
                        *(mark("o", c, "white", f"Test {yr}") for yr, c in YEAR_COLORS.items())],
               loc="lower center", ncol=3, frameon=False, fontsize=12.5)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.2, w_pad=1.5)
    save_figure(fig, a.out, "scores_boxplot")


if __name__ == "__main__":
    main()
