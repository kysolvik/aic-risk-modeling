"""Plot calibrated expected vs actual burned pixels per year, with split regions and a rank table."""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from style import GRID, INK_PRIMARY, INK_SECONDARY, SHP, SURFACE, talk_ink

# Okabe-Ito, matching CHIP_COLORS in make_risk_figure_2024.py
EXPECTED = "#0072b2"
ACTUAL = "#d55e00"
SPLIT = "#8a8880"


def draw_splits(ax, boundaries, labels, start_year, end_year):
    """Rules after each `boundaries` year, and one label per region."""
    edges = [start_year - 0.5] + [b + 0.5 for b in boundaries] + [end_year + 0.5]
    for b in boundaries:
        if start_year - 0.5 < b + 0.5 < end_year + 0.5:
            ax.axvline(b + 0.5, color=SPLIT, linewidth=1.0, linestyle=(0, (5, 4)),
                       zorder=1)
    for lo, hi, name in zip(edges[:-1], edges[1:], labels):
        mid = 0.5 * (max(lo, start_year - 0.5) + min(hi, end_year + 0.5))
        ax.text(mid, 0.975, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=INK_SECONDARY,
                clip_on=False, zorder=3,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))


def table_totals(path):
    """The paper model's yearly totals (thousand km²) from a platt_totals_region.py CSV: each validation
    year from the fold that held it out one year ahead (2023: two), 2024-2025 from final_all."""
    from make_ecoregion_error_figure import CV_RUNS
    from make_results_table import KKM2_PER_PX, REF
    t = pd.read_csv(path)
    t = t[(t.arch == REF) & (t.fold_id == t.year.map(CV_RUNS).fillna("final_all"))]
    return pd.DataFrame({"year": t.year.to_numpy(), "expected_adj": t.E_platt.to_numpy() * KKM2_PER_PX,
                         "actual": t.A.to_numpy() * KKM2_PER_PX})


def forecast_total(path, platt_csv, shp):
    """Calibrated total (thousand km²) of an unlabelled final_all forecast inside `shp`, with the table's fit."""
    import numpy as np
    import rasterio as rio
    from aic_risk_modeling.eval.calibration import apply_platt
    from aic_risk_modeling.eval.chips import basin_mask
    from make_results_table import KKM2_PER_PX, REF
    t = pd.read_csv(platt_csv)
    fit = t[(t.arch == REF) & (t.stage == "final")].iloc[0]
    with rio.open(path) as s:
        inside, _ = basin_mask(shp, s.crs, s.transform, s.shape)
        q = np.clip(s.read(1)[inside], 0, 1)
    return float(apply_platt(q, fit["a"], fit["b"]).sum(dtype=np.float64)) * KKM2_PER_PX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="out/expected_actual.csv")
    parser.add_argument("--platt_csv", default=None,
                        help="instead of --csv: results-table totals (platt_totals_region.py), in km²")
    parser.add_argument("--forecast", default=None, metavar="YEAR=TIF",
                        help="with --platt_csv: add an unlabelled year's final_all forecast")
    parser.add_argument("--shp", default=SHP, help="--forecast: region outline, must match --platt_csv")
    parser.add_argument("--out", default="out/expected_actual_plot.png")
    parser.add_argument("--start-year", type=int, default=2013)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=150,
                        help="raster DPI")
    parser.add_argument("--train-end", type=int, default=2022)
    parser.add_argument("--val-end", type=int, default=2024)
    parser.add_argument("--test-end", type=int, default=2025)
    parser.add_argument("--boundaries", nargs="+", type=int, default=None,
                        help="last year of each region but the last")
    parser.add_argument("--region-labels", nargs="+", default=None,
                        help="one label per region")
    parser.add_argument("--ymax", type=float, default=2_000_000,
                        help="upper y-limit")
    args = parser.parse_args()

    df = table_totals(args.platt_csv) if args.platt_csv else pd.read_csv(args.csv)
    if args.forecast:
        if not args.platt_csv:
            parser.error("--forecast needs --platt_csv")
        year, _, path = args.forecast.partition("=")
        df.loc[len(df)] = {"year": int(year), "actual": float("nan"),
                           "expected_adj": forecast_total(path, args.platt_csv, args.shp)}
        df = df.astype({"year": int})
    df = df[(df["year"] >= args.start_year) & (df["year"] <= args.end_year)]
    df = df.sort_values("year")

    df["exp_rank"] = df["expected_adj"].rank(ascending=False, method="min")
    df["act_rank"] = df["actual"].rank(ascending=False, method="min")

    scored = df.dropna(subset=["actual"])
    rho_all = scored["expected_adj"].corr(scored["actual"], method="spearman")

    fig, (ax, ax_tbl) = plt.subplots(
        1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [3, 1]},
        facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(df["year"], df["expected_adj"], marker="o", color=EXPECTED,
            linewidth=1.8, markersize=6, label="Expected", zorder=4)
    actual = df.dropna(subset=["actual"])
    ax.plot(actual["year"], actual["actual"], marker="s", color=ACTUAL,
            linewidth=1.8, markersize=6, label="Actual", zorder=4)

    missing = df[df["actual"].isna()]
    for _, row in missing.iterrows():
        ax.annotate("?", xy=(row["year"], row["expected_adj"]),
                    xytext=(0, 12), textcoords="offset points", color=ACTUAL,
                    fontsize=20, fontweight="bold", ha="center", va="center")

    boundaries = args.boundaries or [args.train_end, args.val_end, args.test_end]
    region_labels = args.region_labels or ["Training", "Validation", "Test",
                                           "Forecast"]
    if len(region_labels) != len(boundaries) + 1:
        parser.error("--region-labels needs one more entry than --boundaries")
    draw_splits(ax, boundaries, region_labels, args.start_year, args.end_year)

    ax.set_xlabel("Year", fontsize=11.5, color=INK_SECONDARY)
    ax.set_ylabel("Fire-Affected Area (Thousand km²)" if args.platt_csv else "Burned Pixels", fontsize=11.5, color=INK_SECONDARY)
    ax.set_xticks(df["year"])
    ax.set_xlim(args.start_year - 0.5, args.end_year + 0.5)
    if args.ymax:
        ax.set_ylim(top=args.ymax)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9.5, length=0)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.ticklabel_format(axis="y", style="plain")
    ax.legend(loc="upper left", frameon=False, fontsize=10,
              labelcolor=INK_PRIMARY)

    ax.text(0.02, 0.82, f"Spearman ρ (Expected vs Actual): {rho_all:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            color=INK_SECONDARY,
            bbox=dict(boxstyle="round", facecolor=SURFACE, edgecolor=GRID,
                      alpha=0.95))

    ax_tbl.axis("off")
    cell_text = []
    for _, r in df.iterrows():
        act = "—" if pd.isna(r["act_rank"]) else str(int(r["act_rank"]))
        cell_text.append([str(int(r["year"])), str(int(r["exp_rank"])), act])
    table = ax_tbl.table(cellText=cell_text,
                         colLabels=["Year", "Expected", "Actual"],
                         cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_text_props(color=INK_PRIMARY)
    for col in range(3):
        table[0, col].set_text_props(fontweight="bold", color=INK_PRIMARY)
    # Flag rank disagreements >= 2 (off-by-one is noise).
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        if pd.notna(r["act_rank"]) and abs(r["exp_rank"] - r["act_rank"]) >= 2:
            for col in range(3):
                table[i, col].set_facecolor("#f6ece1")
    ax_tbl.set_title(f"Rank (1 = Highest)\n out of {len(df)} Years",
                     fontsize=10, color=INK_SECONDARY)

    fig.tight_layout()
    talk_ink(fig)    # black text
    fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE)
    fig.savefig(args.out.rsplit(".", 1)[0] + ".pdf", facecolor=SURFACE)
    print(df.round(1).to_string(index=False))
    print(f"Wrote {args.out}")
    print(f"Spearman rho (Exp vs Act): {rho_all:.3f}")


if __name__ == "__main__":
    main()
