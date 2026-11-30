"""Figures: MapBiomas Brazilian Amazon annual burned area vs Jun-Sep Niño 4 and Niño 3.4.

One time-series + scatter figure per index, plus capture curves: flagging years by descending
index (high = El Niño, assumed to raise fire), what share of the top X% fire years is caught at
each index percentile threshold.
`--lag 1` (default) pairs fire year Y with the index of Y-1, as in gamma; `--lag 0` uses Y itself.
Usage: make_mapbiomas_enso_figure.py [--lag 0|1] [--top_pcts 10,25,50]"""

import argparse
import os

import numpy as np
import pandas as pd

from make_soi_burn_figure import plot as plot_timeseries
from style import INK_PRIMARY, INK_SECONDARY, GRID, SURFACE, save_figure, style_axes

BURN_CSV = "../data/mb_fire/annual_burned_brazil_amazon_1985-2025.csv"
BURN_ROW = "Total queimado"
MONTHS = (6, 7, 8, 9)
INDICES = {"nino4": ("Jun–Sep Niño 4 (°C)", "Niño 4", "#0072b2", "-"),
           "nino34": ("Jun–Sep Niño 3.4 (°C)", "Niño 3.4", "#d55e00", "--")}
OUT_DIR = "out/figures"


def load_burn(path=BURN_CSV):
    """Annual burned area in km², indexed by fire year (source is hectares)."""
    row = pd.read_csv(path, encoding="utf-8-sig", index_col=0).loc[BURN_ROW]
    row.index = row.index.astype(int)
    return row.astype(float).rename("burned_km2") / 100.0


def load_index(name, first, last, lag, months=MONTHS):
    """Mean of `months` per fire year, taken from year Y-lag."""
    from aic_risk_modeling.preprocess.climate_indices import download_clim_indices
    m = download_clim_indices(name, first - lag, last - lag, last_month=max(months))["metric"]
    sel = m[m.index.month.isin(months)]
    n = sel.groupby(sel.index.year).size()
    if (n != len(months)).any():
        raise ValueError(f"incomplete {name}: {n[n != len(months)].to_dict()}")
    out = sel.groupby(sel.index.year).mean()
    out.index = out.index + lag
    return out


def top_years(burn, pct):
    """Boolean mask of the top `pct`% of years by burned area (at least one)."""
    n = max(1, int(round(len(burn) * pct / 100.0)))
    return burn.rank(ascending=False, method="first").to_numpy() <= n


def capture_curve(idx, is_top):
    """(flagged share, captured share of top years), flagging by descending index."""
    idx = np.asarray(idx)
    thresholds = np.unique(idx)[::-1]
    flagged = np.array([0.0] + [(idx >= t).mean() for t in thresholds])
    caught = np.array([0.0] + [is_top[idx >= t].sum() / is_top.sum() for t in thresholds])
    return flagged, caught


def curve_auc(x, y):
    """Trapezoid area under the capture curve; no-skill 0.5, perfect 1 - prevalence/2."""
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def percentile_needed(flagged, caught, frac):
    """Index percentile a year must reach to catch at least `frac` of the top years."""
    return 100.0 * (1.0 - flagged[np.argmax(caught >= frac - 1e-9)])


def score(t, top_pcts):
    """One row per index and top-year definition."""
    from scipy.stats import mannwhitneyu
    rows = []
    for name, (_, short, _, _) in INDICES.items():
        for pct in top_pcts:
            is_top = top_years(t.burned_km2, pct)
            x, y = capture_curve(t[name], is_top)
            res = mannwhitneyu(t[name][is_top], t[name][~is_top], alternative="greater")
            rows.append({
                "index": short, "top_pct": pct, "n_top": int(is_top.sum()),
                "capture_auc": curve_auc(x, y),
                "perfect_auc": 1.0 - is_top.mean() / 2.0,
                "roc_auc": res.statistic / (is_top.sum() * (~is_top).sum()),
                "p_one_sided": res.pvalue,
                "pctile_for_50": percentile_needed(x, y, 0.5),
                "pctile_for_80": percentile_needed(x, y, 0.8),
                "pctile_for_100": percentile_needed(x, y, 1.0),
            })
    return pd.DataFrame(rows)


def plot_capture(t, scores, top_pcts, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(top_pcts), figsize=(4.2 * len(top_pcts), 4.4), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for i, (ax, pct) in enumerate(zip(axes[0], top_pcts)):
        style_axes(ax)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        is_top = top_years(t.burned_km2, pct)
        p = is_top.mean()
        ax.plot([0, 100], [0, 100], color=INK_SECONDARY, linewidth=1.0, linestyle=":",
                label="No Skill", zorder=2)
        ax.plot([0, 100 * p, 100], [0, 100, 100], color=GRID, linewidth=2.0,
                label="Perfect Index", zorder=2)
        for name, (_, short, color, ls) in INDICES.items():
            x, y = capture_curve(t[name], is_top)
            r = scores[(scores["index"] == short) & (scores.top_pct == pct)].iloc[0]
            ax.plot(100 * x, 100 * y, color=color, linewidth=2.0, linestyle=ls,
                    drawstyle="steps-post", zorder=3,
                    label=f"{short}: AUC {r.capture_auc:.2f} (p = {r.p_one_sided:.3f})")
        ticks = np.arange(0, 101, 20)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(100 - v) for v in ticks])
        ax.set_yticks(ticks)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Index Percentile Threshold", fontsize=10.5, color=INK_SECONDARY)
        if i == 0:
            ax.set_ylabel("Top Fire Years Captured (%)", fontsize=10.5, color=INK_SECONDARY)
        ax.text(0.5, 1.03, f"Top {pct}% Fire Years (n = {is_top.sum()})", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10.5, color=INK_PRIMARY)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY)
    save_figure(fig, out_png, "mb_enso", tight=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--burn_csv", default=BURN_CSV)
    ap.add_argument("--lag", type=int, default=1, choices=[0, 1],
                    help="index year = fire year - lag")
    ap.add_argument("--top_pcts", default="10,25,50")
    ap.add_argument("--out_dir", default=OUT_DIR)
    a = ap.parse_args()

    burn = load_burn(a.burn_csv)
    first, last = int(burn.index.min()), int(burn.index.max())
    t = pd.DataFrame({"burned_km2": burn})
    for name in INDICES:
        t[name] = load_index(name, first, last, a.lag)
    if t.isna().any().any():
        raise ValueError(f"missing values:\n{t[t.isna().any(axis=1)]}")
    t = t.rename_axis("year")

    tag = f"lag{a.lag}"
    os.makedirs(a.out_dir, exist_ok=True)
    t.to_csv(os.path.join(a.out_dir, f"fig_mb_enso_{tag}.csv"))

    from scipy.stats import spearmanr
    when = "Previous Year" if a.lag else "Same Year"
    for name, (label, short, _, _) in INDICES.items():
        rho, pval = spearmanr(t[name], t.burned_km2)
        print(f"[mb_enso] {short} ({when}): Spearman rho = {rho:.3f}, p = {pval:.2g}, n = {len(t)}")
        panel = t[["burned_km2"]].assign(soi_prev=t[name])
        plot_timeseries(panel, os.path.join(a.out_dir, f"fig_mb_burn_{name}_{tag}.png"), label, when)

    top_pcts = [int(p) for p in a.top_pcts.split(",")]
    scores = score(t, top_pcts)
    scores.to_csv(os.path.join(a.out_dir, f"fig_mb_capture_{tag}.csv"), index=False)
    print(scores.round(3).to_string(index=False))
    plot_capture(t, scores, top_pcts, os.path.join(a.out_dir, f"fig_mb_capture_{tag}.png"))


if __name__ == "__main__":
    main()
