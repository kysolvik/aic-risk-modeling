"""Figure: a previous-year climate index vs basin MCD64 burned area, as time series (A, B) and a scatter (C).

Illustrates the ENSO signal behind gamma; extreme years highlighted. Default is October SOI; the
operational gamma regressor is `--index nino4 --months 7,8,9 --label "Jul–Sep Niño 4 (°C)"`.
`--forecast_years` adds fire years with the index but no burn data yet (dashed/hollow in B, lines in C).
Usage: make_soi_burn_figure.py [--index NAME --months M,M --label TEXT] [--forecast_years Y,Y]
                               [--from_csv CSV]"""

import argparse
import os

import numpy as np
import pandas as pd

from style import (INK_PRIMARY, INK_SECONDARY, SHADE, SURFACE, save_figure, style_axes, talk_ink, talk_png,
                   talk_scale)

LINE = "#52514e"
HIGH = "#d55e00"
LOW = "#0072b2"
HIGH_BAND = "#f3d9c6"
LOW_BAND = "#d3e3ef"

INDEX = "soi"
MONTHS = (10,)
LABEL = "October SOI"
POLY_ORDER = 1
N_EXTREME = 3
POSTER_SIZE = (4.47, 5.3)    # inches: the Fig 2 slot on the AGU poster, so text prints at its pt size
POSTER_FONT = 1.6            # text scale over the paper sizes (axis labels 10.5 -> ~17 pt)
PANEL = "out/target_panel/panel.parquet"
PIXEL_KM2 = 0.463312716528 ** 2


def build_table(panel, first, last, index=INDEX, months=MONTHS, label=LABEL, forecast=()):
    """Per fire year: burned_km2 (NaN for `forecast` years) and the Y-1 index mean."""
    from aic_risk_modeling.preprocess.climate_indices import download_clim_indices
    d = pd.read_parquet(panel, columns=["year", "burn_bd"])
    burn = d.groupby("year")["burn_bd"].sum().loc[first:last]
    end = max([last, *forecast])
    # one spare leading year: NOAA SOI lacks Jan 2000, and an edge gap is not filled
    soi = download_clim_indices(index, first - 2, end - 1, last_month=max(months))["metric"]
    sel = soi[soi.index.month.isin(months)]
    n = sel.groupby(sel.index.year).size()
    if (n != len(months)).any():
        raise ValueError(f"incomplete {label}: {n[n != len(months)].to_dict()}")
    so = sel.groupby(sel.index.year).mean()
    so.index = so.index + 1                         # months of Y-1 -> fire year Y
    years = sorted(set(range(first, last + 1)) | set(forecast))
    t = pd.DataFrame({"burned_km2": burn * PIXEL_KM2, "soi_prev": so}).reindex(years)
    bad = t.soi_prev.isna() | (t.burned_km2.isna() & ~t.index.isin(forecast))
    if bad.any():
        raise ValueError(f"missing values:\n{t[bad]}")
    return t.rename_axis("year")


def _style(ax, grid_axis="y"):
    style_axes(ax, grid_axis)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)


def _letter(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=13, fontweight="bold", color=INK_PRIMARY)


def _draw_timelines(a1, a2, years, burn, soi, colors, high, low, fc, all_years, label, when,
                    bands, talk, notes=True):
    """Panels A (burned area by year) and B (index by year)."""

    for ax in (a1, a2):
        _style(ax)
        for y in years:
            if bands and (y in high or y in low):
                ax.axvspan(y - 0.42, y + 0.42, color=HIGH_BAND if y in high else LOW_BAND,
                           linewidth=0, zorder=1)
        if len(fc):
            ax.axvspan(fc.index.min() - 0.5, fc.index.max() + 0.5, color=SHADE, linewidth=0,
                       zorder=1)

    a1.plot(years, burn, color=LINE, linewidth=2.0, zorder=3)
    a1.scatter(years, burn, s=34, color=colors, edgecolor=SURFACE, linewidth=0.8, zorder=4)
    a1.set_ylim(0, burn.max() * 1.08)
    a1.set_ylabel("Burned Area\n(Thousand km²)", fontsize=10.5, color=INK_SECONDARY)
    a1.tick_params(labelbottom=False)
    if len(fc) and notes and not talk:
        a1.text((fc.index.min() + fc.index.max()) / 2, 0.04 * burn.max(), "No Burn\nData Yet",
                ha="center", va="bottom", fontsize=8.5, color=INK_SECONDARY, zorder=5)

    a2.axhline(0, color=INK_SECONDARY, linewidth=0.8, zorder=2)
    a2.plot(years, soi, color=LINE, linewidth=1.6, zorder=3)
    a2.scatter(years, soi, s=34, color=colors, edgecolor=SURFACE, linewidth=0.8, zorder=4)
    if len(fc):
        a2.plot(np.r_[years[-1], fc.index], np.r_[soi[-1], fc.soi_prev], color=LINE,
                linewidth=1.6, linestyle="--", zorder=3)
        a2.scatter(fc.index, fc.soi_prev, s=34, facecolor=SURFACE, edgecolor=LINE,
                   linewidth=1.2, zorder=4)
    a2.set_ylabel(f"{label},\n{when}", fontsize=10.5, color=INK_SECONDARY)
    a2.set_xlabel("Fire Year", fontsize=10.5, color=INK_SECONDARY)
    a2.set_xticks(all_years[::(4 if talk else 2) if len(all_years) <= 30 else 5])
    a2.set_xlim(all_years[0] - 0.6, all_years[-1] + 0.6)


def plot(t, out_png, label=LABEL, when="Previous Year", bands=True, letters=True, talk=False,
         scatter_fc=None, poster=False, notes=True):
    """bands: shade top/bottom years in A/B; scatter_fc: forecast years drawn in C (None = all);
    notes: write the correlation in the scatter and "No Burn Data Yet" over the forecast years;
    talk: presentation pass (talk_scale, letters A/B) written to *_talk.png.
    poster: talk styling, scatter only, at POSTER_SIZE with POSTER_FONT text -> *_poster.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import spearmanr

    fc = t[t.burned_km2.isna()]
    t = t.dropna()
    years = t.index.to_numpy()
    burn = t.burned_km2.to_numpy() / 1e3
    soi = t.soi_prev.to_numpy()
    all_years = np.concatenate([years, fc.index.to_numpy()])
    ranked = t.burned_km2.sort_values()
    high, low = set(ranked.index[-N_EXTREME:]), set(ranked.index[:N_EXTREME])
    colors = np.array([HIGH if y in high else LOW if y in low else LINE for y in years])

    if poster:    # scatter (C) alone, drawn at its printed size
        fig = plt.figure(figsize=POSTER_SIZE, facecolor=SURFACE)
        a3 = fig.add_subplot()
    else:
        fig = plt.figure(figsize=(13.0, 5.8), facecolor=SURFACE)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.9, 1.0], hspace=0.14, wspace=0.2)
        a1 = fig.add_subplot(gs[0, 0])
        a2 = fig.add_subplot(gs[1, 0], sharex=a1)
        a3 = fig.add_subplot(gs[:, 1])
        _draw_timelines(a1, a2, years, burn, soi, colors, high, low, fc, all_years, label, when,
                        bands, talk, notes)

    _style(a3, grid_axis="both")
    a3.axvline(0, color=INK_SECONDARY, linewidth=0.8, zorder=2)
    xs = np.linspace(soi.min(), soi.max(), 200)
    trend = np.polyval(np.polyfit(soi, burn, POLY_ORDER), xs)
    if not (np.all(np.diff(trend) <= 0) or np.all(np.diff(trend) >= 0)):
        print(f"[soi_burn] WARNING: order-{POLY_ORDER} trend is not monotonic over the data")
    a3.plot(xs, trend, color=INK_SECONDARY, linewidth=1.4, linestyle="--", zorder=3)
    rho, pval = spearmanr(soi, burn)
    ptxt = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
    rho_txt = f"Spearman ρ = {rho:.2f}" + ("" if talk else f"\n({ptxt})")    # talk: no p-value
    if notes:
        a3.text(0.03, 0.04, rho_txt.replace("-", "−"),
                transform=a3.transAxes, ha="left", va="bottom", fontsize=9.5,
                color=INK_SECONDARY, zorder=6,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.0))
    order = np.argsort([c != LINE for c in colors], kind="stable")
    a3.scatter(soi[order], burn[order], s=46, color=colors[order],
               edgecolor=SURFACE, linewidth=0.8, zorder=4)
    # Label each extreme on the first side whose text box holds no other point.
    lab = 1.5 if poster else 1.0    # label box size grows with the text/axes ratio
    w, h = lab * 0.14 * np.ptp(soi), lab * 0.035 * burn.max()
    x_hi = soi.max() + 0.05 * np.ptp(soi)    # default right x-limit: labels stay inside
    sides = [((6, 0), "left", "center", (0.01 * w, w), (-h / 2, h / 2)),
             ((-6, 0), "right", "center", (-w, -0.01 * w), (-h / 2, h / 2)),
             ((0, -7), "center", "top", (-w / 2, w / 2), (-1.6 * h, -0.3 * h)),
             ((0, 7), "center", "bottom", (-w / 2, w / 2), (0.3 * h, 1.6 * h))]
    placed = []
    for y, x, v in zip(years, soi, burn):
        if y not in high and y not in low:
            continue
        others = (years != y)
        for off, ha, va, (x0, x1), (y0, y1) in sides:
            inside = ((soi > x + x0) & (soi < x + x1) & (burn > v + y0) & (burn < v + y1))
            hits = any(x + x0 < bx1 and x + x1 > bx0 and v + y0 < by1 and v + y1 > by0
                       for bx0, bx1, by0, by1 in placed)
            if not np.any(inside & others) and not hits and x + x1 <= x_hi:
                placed.append((x + x0, x + x1, v + y0, v + y1))
                break
        a3.annotate(str(y), (x, v), xytext=off, textcoords="offset points", ha=ha, va=va,
                    fontsize=8.5, color=HIGH if y in high else LOW, zorder=5)
    for y, x in fc.soi_prev.items():
        if scatter_fc is not None and y not in scatter_fc:
            continue
        # stop short of the legend
        a3.axvline(x, ymax=0.62, color=INK_SECONDARY, linewidth=1.1, linestyle=":", zorder=3)
        a3.annotate(str(y), (x, 0.62), xycoords=a3.get_xaxis_transform(), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                    color=INK_SECONDARY, zorder=5)
    a3.set_ylim(0, burn.max() * 1.08)
    a3.set_xlabel(f"{label}, {when}", fontsize=10.5, color=INK_SECONDARY)
    a3.set_ylabel("Burned Area (Thousand km²)", fontsize=10.5, color=INK_SECONDARY)
    a3.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=HIGH, markersize=7,
               label=f"Top {N_EXTREME} Fire Years"),
        Line2D([], [], marker="o", linestyle="", color=LOW, markersize=7,
               label=f"Bottom {N_EXTREME} Fire Years")]
        + ([Line2D([], [], color=INK_SECONDARY, linestyle=":", linewidth=1.1,
                   label="Forecast Years (Index Only)")]
           if len(fc) and scatter_fc != set() and not talk else []),
        loc="upper left" if rho > 0 else "upper right", frameon=talk, fontsize=9,
        labelcolor=INK_SECONDARY,
        **(dict(facecolor=SURFACE, edgecolor="none", framealpha=1.0) if talk else {}))

    if poster:
        talk_scale(fig, font=POSTER_FONT, lines=1.3)
        for txt in a3.get_legend().get_texts():    # compact legend: clear of the 2010 point
            txt.set_fontsize(13)
        from matplotlib.ticker import MultipleLocator
        a3.xaxis.set_major_locator(MultipleLocator(0.5))
        talk_ink(fig)
        fig.tight_layout(pad=0.3)
        save_figure(fig, os.path.splitext(out_png)[0] + "_poster.png", "soi_burn")
        plt.close(fig)
        return
    if letters and not talk:
        for ax, s in ((a1, "A"), (a2, "B"), (a3, "C")):
            _letter(ax, s)
    elif letters:    # talk: A = the two timelines, B = the scatter
        for ax, s, x in ((a1, "A", -0.16), (a3, "B", -0.20)):
            ax.text(x, 1.0, s, transform=ax.transAxes, ha="right", va="top", fontsize=16,
                    fontweight="bold", color=INK_PRIMARY)
    fig.align_ylabels([a1, a2])
    if talk:
        talk_scale(fig)
        out_png = talk_png(out_png)
    save_figure(fig, out_png, "soi_burn", tight=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default=PANEL)
    ap.add_argument("--index", default=INDEX, help="download_clim_indices name")
    ap.add_argument("--months", default=",".join(map(str, MONTHS)),
                    help="months of Y-1 to average, e.g. 7,8,9")
    ap.add_argument("--label", default=LABEL)
    ap.add_argument("--years", default="2001-2025")
    ap.add_argument("--forecast_years", default="",
                    help="fire years to add without burn data, e.g. 2026,2027")
    ap.add_argument("--from_csv", default=None)
    ap.add_argument("--out_png", default="out/figures/fig_soi_burn.png")
    ap.add_argument("--no_bands", action="store_true", help="no top/bottom-year shading in A/B")
    ap.add_argument("--no_notes", action="store_true",
                    help="leave out the correlation and \"No Burn Data Yet\" text (put them in the caption)")
    ap.add_argument("--scatter_forecast_years", default=None,
                    help="forecast years to mark in C, e.g. 2027 (default: all; '' = none)")
    ap.add_argument("--poster", action="store_true",
                    help="poster version: scatter only, sized for the poster slot -> *_poster.png")
    ap.add_argument("--talk", action="store_true",
                    help="presentation version (bigger text, letters A/B) -> *_talk.png")
    a = ap.parse_args()
    if a.from_csv:
        t = pd.read_csv(a.from_csv, index_col="year")
    else:
        first, _, last = a.years.partition("-")
        months = tuple(int(m) for m in a.months.split(","))
        forecast = tuple(int(y) for y in a.forecast_years.split(",") if y)
        t = build_table(a.panel, int(first), int(last or first), a.index, months, a.label,
                        forecast)
        t.to_csv(os.path.splitext(a.out_png)[0] + ".csv")
    from scipy.stats import spearmanr
    obs = t.dropna()
    rho, pval = spearmanr(obs.soi_prev, obs.burned_km2)
    print(t.round(2).to_string())
    print(f"[soi_burn] Spearman rho({a.label} Y-1, burned area Y) = {rho:.3f}, "
          f"p = {pval:.2g}, n = {len(obs)}")
    scatter_fc = (None if a.scatter_forecast_years is None
                  else {int(y) for y in a.scatter_forecast_years.split(",") if y})
    plot(t, a.out_png, a.label, bands=not a.no_bands, talk=a.talk or a.poster,
         scatter_fc=scatter_fc, poster=a.poster, notes=not a.no_notes)


if __name__ == "__main__":
    main()
