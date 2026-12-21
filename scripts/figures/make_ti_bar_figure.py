"""Figure: forecast expected vs one year's actual fire-affected area, inside vs outside
indigenous territories (RAISG), within one IBGE biome (default the Brazilian Amazon).
--timeline instead plots inside-TI area per year as a line: actual for --actual_years, expected
for --forecast_years (--total adds the whole region as a second line; --share plots the % of the
region's fire-affected area that is inside TIs; --interval adds prediction intervals to the TI
forecasts from held-out log(actual / expected) errors). Grid is sinusoidal (equal-area), so
area = pixel count (or summed probability) x pixel area.
Usage: make_ti_bar_figure.py [--year 2027 --pred TIF] [--ref_year 2024] [--biome Amazônia] [--timeline [--total | --share] [--interval 0.8] [--backtest CSV]]"""

import argparse
import os

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask
from style import (BIOME_SHP, CALIBRATOR, INK_PRIMARY, INK_SECONDARY, LABEL_DIR, SHADE, SHP,
                   SURFACE, TI_COLOR, TI_SHP, save_figure, style_axes, talk_png,
                   talk_scale)

PRED = "out/operational/preds/factored_v5cut_nocwd_yeargain/{year}/preds_out.tif"
ACTUAL_COLOR = "#0072b2"
FORECAST_COLOR = "#d55e00"
REGION_NAMES = {"Amazônia": "Brazilian Amazon", "": "Amazon Basin"}
ERRORS = ["out/operational/ti_errors_lead2.csv", "out/operational/ti_errors_lead1.csv"]
FOREST_DIR = "out/forest_mapbiomas_463m"    # export_mapbiomas_forest_463m.py: forest_<year>.tif
FOREST_LAST = 2023    # last MapBiomas collection 6 year; later years reuse it, as the model inputs do
STRATUM_NAMES = {"forest": "Forest", "non_forest": "Non-Forest"}
DPI = 300             # PNG resolution; --dpi overrides


def rasterize_shp(path, crs, transform, shape, field=None, value=None):
    """Mask of a shapefile's polygons (optionally only rows with field == value) on the grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    g = gpd.read_file(path)
    if field:
        g = g[g[field] == value]
        if g.empty:
            raise ValueError(f"no {field} == {value!r} in {path}")
    g = g.to_crs(crs)
    return rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8") > 0


def read_grid(path, tr, shape):
    """Band 1 of a raster that must be on the prediction grid (origins may differ by centimetres)."""
    import rasterio as rio
    with rio.open(path) as s:
        if not s.transform.almost_equals(tr, precision=0.1) or s.shape != shape:
            raise ValueError(f"{path} is not on the prediction grid")
        return s.read(1)


def forest_masks(year, tr, shape, forest_dir=FOREST_DIR, cutoff=50):
    """(forest, non_forest) for fire year `year`: the previous year's MapBiomas forest percent
    (FOREST_LAST after 2023) >= / < cutoff; pixels outside MapBiomas coverage are in neither."""
    f = read_grid(os.path.join(forest_dir, f"forest_{min(year - 1, FOREST_LAST)}.tif"), tr, shape)
    valid = f != 255
    return valid & (f >= cutoff), valid & (f < cutoff)


def expected_km2(path, m, tr, shape, pos_weight, cal, px_km2):
    """Summed calibrated probability over mask `m`, in km²."""
    q = np.clip(read_grid(path, tr, shape)[m].astype(np.float64), 0, 1)
    return to_prob(q, pos_weight, None, cal).sum() * px_km2


def actual_km2(label_dir, year, m, tr, shape, px_km2):
    """Burned pixels in mask `m`, in km²."""
    return (read_grid(os.path.join(label_dir, f"label_{year}.tif"), tr, shape)[m] > 0).sum() * px_km2


def interval_factors(csvs, region, coverage, method="rms"):
    """(lo, hi) multipliers on a forecast from held-out log errors: t prediction interval about 0
    using the RMS ("rms") or about the mean using the SD ("t"). One error per year (earlier CSVs
    win; same-year errors across leads are near-duplicates)."""
    import pandas as pd
    from scipy import stats
    errs = {}
    for path in csvs:
        d = pd.read_csv(path)
        if region == "total":    # inside + outside
            g = d.groupby("year")[["expected_kkm2", "actual_kkm2"]].sum()
            d = pd.DataFrame({"year": g.index, "region": region,
                              "log_ratio": np.log(g.actual_kkm2 / g.expected_kkm2)})
        for y, r in d.loc[d.region == region, ["year", "log_ratio"]].itertuples(index=False):
            errs.setdefault(y, r)
    r = np.array(list(errs.values()))
    n = len(r)
    center, spread = (r.mean(), r.std(ddof=1)) if method == "t" else (0.0, np.sqrt(np.mean(r ** 2)))
    h = stats.t.ppf(0.5 + coverage / 2, n - 1) * spread * np.sqrt(1 + 1 / n)
    lo, hi = np.exp(center - h), np.exp(center + h)
    print(f"[ti_bar_fig] {region} errors {sorted(errs)} (n={n}): {coverage:.0%} {method} interval "
          f"x{lo:.2f}-{hi:.2f}")
    return lo, hi


def plot_bars(rows, year, ref_year, out_png):
    """rows = [(group label, ref 10³ km², forecast 10³ km²)]; grouped bars, relative change above."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 4.6), facecolor=SURFACE)
    style_axes(ax, grid_axis="y")
    x = np.arange(len(rows))
    w = 0.36
    ref = [r[1] for r in rows]
    fc = [r[2] for r in rows]
    b1 = ax.bar(x - w / 2 - 0.01, ref, w, color=ACTUAL_COLOR, label=f"{ref_year} Actual", zorder=3)
    b2 = ax.bar(x + w / 2 + 0.01, fc, w, color=FORECAST_COLOR, label=f"{year} Forecast", zorder=3)
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f", fontsize=9.5, color=INK_SECONDARY, padding=2)
    top = max(ref + fc)
    for xi, r, f in zip(x, ref, fc):
        change = f"{f / r - 1:+.0%}".replace("-", "−")
        ax.text(xi, max(r, f) + 0.11 * top, change, ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=INK_PRIMARY)
    ax.set_ylim(0, top * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=11, color=INK_PRIMARY)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9.5, length=0)
    ax.set_ylabel("Fire-Affected Area (Thousand km²)", fontsize=10.5, color=INK_SECONDARY)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)
    save_figure(fig, out_png, "ti_bar_fig", tight=True, dpi=DPI)
    plt.close(fig)


def plot_timeline(series, ylabel, out_png, fmt="{:.0f}", interval_label=None):
    """series = [(label, color, {year: actual}, {year: forecast}, {year: (lo, hi)} or None)];
    one line each, solid through the actual years, dashed + hollow markers into the forecasts
    (shaded, labelled with `fmt`, whiskers = intervals), dotted line = mean of the actual years."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8.4, 4.4), facecolor=SURFACE)
    style_axes(ax, grid_axis="y")
    top = max(max([*(a | f).values(), *(hi for _, hi in (iv or {}).values())])
              for _, _, a, f, iv in series)
    for label, color, actual, forecast, iv in series:
        ya = sorted(actual)
        ax.plot(ya, [actual[y] for y in ya], color=color, linewidth=1.8, marker="o",
                markersize=4.5, zorder=4, label=label)
        yf = sorted(forecast)
        ax.plot([ya[-1]] + yf, [actual[ya[-1]]] + [forecast[y] for y in yf], color=color,
                linewidth=1.8, linestyle=(0, (4, 2.5)), zorder=4)
        ax.plot(yf, [forecast[y] for y in yf], linestyle="none", marker="o", markersize=5.5,
                markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=1.6, zorder=5)
        if iv:
            v = np.array([forecast[y] for y in yf])
            ax.errorbar(yf, v, yerr=[v - [iv[y][0] for y in yf], [iv[y][1] for y in yf] - v],
                        fmt="none", ecolor=color, elinewidth=1.3, capsize=4, capthick=1.3, zorder=4)
        for y in yf:
            # below right of the marker when a whisker runs through it, else above
            ax.annotate(fmt.format(forecast[y]), (y, forecast[y]),
                        xytext=(7, -5) if iv else (0, 8), ha="left" if iv else "center",
                        va="top" if iv else "baseline",
                        textcoords="offset points", fontsize=9.5, color=INK_SECONDARY,
                        zorder=6, bbox=dict(boxstyle="square,pad=0.15", fc=SHADE, ec="none"))
        ax.axhline(np.mean(list(actual.values())), color=color, linewidth=0.9, alpha=0.7,
                   linestyle=(0, (1, 2)), zorder=3)
    actual_years = sorted(set().union(*(a for _, _, a, _, _ in series)))
    forecast_years = sorted(set().union(*(f for _, _, _, f, _ in series)))
    years = sorted(set(actual_years) | set(forecast_years))
    right = forecast_years[-1] + (0.8 if any(iv for *_, iv in series) else 0.5)    # room for labels
    ax.axvspan(forecast_years[0] - 0.5, right, color=SHADE, zorder=0.2, lw=0)    # under the grid
    ax.text((forecast_years[0] - 0.5 + right) / 2, top * 1.13, "Forecast", ha="center",
            va="top", fontsize=9.5, color=INK_SECONDARY)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontsize=9.5, color=INK_SECONDARY)
    ax.set_xlim(years[0] - 0.5, right)
    ax.set_ylim(0, top * 1.15)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9.5, length=0)
    ax.set_ylabel(ylabel, fontsize=10.5, color=INK_SECONDARY)
    # a lone series is named by the y label
    handles = ax.get_legend_handles_labels()[0] if len(series) > 1 else []
    handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=0.9, linestyle=(0, (1, 2)),
                          label=f"{actual_years[0]}–{actual_years[-1]} Mean"))
    if interval_label:
        handles.append(ax.errorbar(np.nan, np.nan, yerr=1, fmt="none", ecolor=INK_SECONDARY,
                                   elinewidth=1.3, capsize=4, capthick=1.3, label=interval_label))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5,
              labelcolor=INK_SECONDARY)
    save_figure(fig, out_png, "ti_bar_fig", tight=True, dpi=DPI)
    plt.close(fig)


def plot_pred_vs_actual(actual, pred, iv, forecast_years, ylabel, out_png, interval_label, talk=False):
    """Actual and predicted lines (same axis), interval ribbon on the predictions, issue years shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 4.4), facecolor=SURFACE)
    style_axes(ax, grid_axis="y")
    ya, yp = sorted(actual), sorted(pred)
    v, lo, hi = (np.array(x) for x in zip(*[(pred[y], *iv[y]) for y in yp]))
    ax.fill_between(yp, lo, hi, color=FORECAST_COLOR, alpha=0.16, lw=0, zorder=2, label=interval_label)
    ax.plot(ya, [actual[y] for y in ya], color=ACTUAL_COLOR, linewidth=1.8, marker="o",
            markersize=5, zorder=4, label="Actual")
    ax.plot(yp, v, color=FORECAST_COLOR, linewidth=1.8, marker="o", markersize=5, zorder=5,
            label="Predicted")
    fy = [y for y in yp if y in forecast_years]
    ax.plot(fy, [pred[y] for y in fy], linestyle="none", marker="o", markersize=5.5,
            markerfacecolor=SURFACE, markeredgecolor=FORECAST_COLOR, markeredgewidth=1.6, zorder=6)
    for y in fy:
        ax.annotate(f"{pred[y]:.0f}", (y, pred[y]), xytext=(0, 8), ha="center",
                    textcoords="offset points", fontsize=9.5, color=INK_SECONDARY, zorder=7)
    top = hi.max()
    right = yp[-1] + 0.5
    ax.axvspan(fy[0] - 0.5, right, color=SHADE, zorder=0.2, lw=0)
    ax.text((fy[0] - 0.5 + right) / 2, top * 1.13, "Forecast", ha="center", va="top", fontsize=9.5,
            color=INK_SECONDARY)
    years = sorted(set(ya) | set(yp))
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontsize=9.5, color=INK_SECONDARY)
    ax.set_xlim(years[0] - 0.5, right)
    ax.set_ylim(0, top * 1.15)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9.5, length=0)
    ax.set_ylabel(ylabel, fontsize=10.5, color=INK_SECONDARY)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(n) for n in ("Actual", "Predicted", interval_label)]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", facecolor=SURFACE,
              edgecolor="none", framealpha=1, fontsize=9.5, labelcolor=INK_SECONDARY).set_zorder(8)
    if talk:
        ax.set_xticks(years[::2])
        ax.set_xticklabels([str(y) for y in years[::2]], fontsize=9.5, color=INK_SECONDARY)
        talk_scale(fig, lines=1.4)
        out_png = talk_png(out_png)
    save_figure(fig, out_png, "ti_bar_fig", tight=True, dpi=DPI)
    plt.close(fig)


def years_arg(s):
    """'2013-2025' -> [2013, ..., 2025]."""
    lo, _, hi = s.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main():
    global DPI
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--pred", default=None, help=f"default {PRED}")
    ap.add_argument("--ref_year", type=int, default=2024)
    ap.add_argument("--timeline", action="store_true", help="inside-TI area per year instead")
    ap.add_argument("--total", action="store_true",
                    help="--timeline: also plot the whole region (inside + outside TIs)")
    ap.add_argument("--share", action="store_true",
                    help="--timeline: %% of the region's fire-affected area inside TIs instead")
    ap.add_argument("--interval", type=float, default=None, metavar="COVERAGE",
                    help="--timeline: prediction interval (e.g. 0.8) on the TI forecasts")
    ap.add_argument("--interval_method", default="rms", choices=("rms", "t"),
                    help="rms = symmetric about the forecast; t = mean + SD of the log errors")
    ap.add_argument("--backtest", default=None, metavar="ARCH",
                    help="--timeline --interval: actual and predicted TI lines, predicted = ARCH's "
                         "folds + --forecast_years, all with --calibrator")
    ap.add_argument("--backtest_lead", type=int, default=2, choices=(1, 2),
                    help="2 = cut_Y on Y; 1 = cut_Y+1 on Y where it exists, else lead 2")
    ap.add_argument("--backtest_total", action="store_true",
                    help="--backtest: the whole region instead of inside TIs")
    ap.add_argument("--forest_stratum", default=None, choices=("forest", "non_forest"),
                    help="--backtest: this stratum of the whole region (previous-year MapBiomas "
                         "forest, per year) instead of inside TIs; --errors from "
                         "ti_forecast_errors.py --split forest")
    ap.add_argument("--forest_dir", default=FOREST_DIR)
    ap.add_argument("--backtest_years", type=years_arg, default=None,
                    help="default 2019-2025 at lead 2, 2018-2025 at lead 1")
    ap.add_argument("--interval_cap", type=float, default=None, metavar="RATIO",
                    help="--backtest: cap the forecast years' upper bound at RATIO x the mean of "
                         "--actual_years (as make_forecast_figure.py --interval_cap)")
    ap.add_argument("--talk", action="store_true", help="--backtest: presentation version -> *_talk.png")
    ap.add_argument("--dpi", type=int, default=DPI, help="PNG resolution")
    ap.add_argument("--ti_color", default=TI_COLOR, help="--timeline: TI series color")
    ap.add_argument("--errors", nargs="+", default=ERRORS,
                    help="ti_forecast_errors.py CSVs; per year the first file holding it wins")
    ap.add_argument("--actual_years", type=years_arg, default=years_arg("2013-2025"),
                    help="--timeline: years from labels (default 2013-2025)")
    ap.add_argument("--forecast_years", type=years_arg, default=years_arg("2026-2027"),
                    help=f"--timeline: years from {PRED} (default 2026-2027)")
    ap.add_argument("--calibrator", default=CALIBRATOR, metavar="NPZ")
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--label_dir", default=LABEL_DIR)
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--ti_shp", default=TI_SHP)
    ap.add_argument("--biome_shp", default=BIOME_SHP)
    ap.add_argument("--biome", default="Amazônia", help="IBGE 'Bioma' value; '' = whole RAISG basin")
    ap.add_argument("--region_name", default=None,
                    help="region name in axis labels (default from --biome, e.g. 'Amazon Basin')")
    ap.add_argument("--out_png", default=None, help="default out/figures/fig_ti_bars_<year>.png "
                    "or fig_ti_timeline_<first>_<last>[_total].png")
    a = ap.parse_args()
    DPI = a.dpi

    import rasterio as rio
    pred_path = a.pred or PRED.format(year=a.year)
    with rio.open(pred_path) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
    cal = load_calibrator(a.calibrator)
    px_km2 = abs(tr.a * tr.e) / 1e6
    region, _ = basin_mask(a.shp, crs, tr, shape)
    if a.biome:
        biome = rasterize_shp(a.biome_shp, crs, tr, shape, "Bioma", a.biome)
        print(f"[ti_bar_fig] {a.biome}: {biome.sum() * px_km2:,.0f} km² on grid, "
              f"{(biome & ~region).sum() / biome.sum():.2%} outside the RAISG basin (dropped)")
        region &= biome
    inside = rasterize_shp(a.ti_shp, crs, tr, shape)

    if a.timeline:
        if a.total and a.share:
            ap.error("--total and --share are exclusive")
        if a.interval and a.share:
            ap.error("--interval needs errors in the share itself; not built")
        if a.backtest:
            if not a.interval or a.total or a.share:
                ap.error("--backtest needs --interval, without --total or --share")
            m = region if a.backtest_total else region & inside
            mask_of = lambda y: m    # noqa: E731
            if a.forest_stratum:
                if a.backtest_total:
                    ap.error("--forest_stratum and --backtest_total are exclusive")
                i = ("forest", "non_forest").index(a.forest_stratum)
                mask_of = lambda y: region & forest_masks(y, tr, shape, a.forest_dir)[i]  # noqa: E731
            actual = {y: actual_km2(a.label_dir, y, mask_of(y), tr, shape, px_km2) / 1e3
                      for y in a.actual_years}
            root = f"out/operational/cv/preds/{a.backtest}"
            lead1 = a.backtest_lead == 1
            paths = {}
            for y in a.backtest_years or years_arg("2018-2025" if lead1 else "2019-2025"):
                p = f"{root}/cut_{y + 1}/{y}/preds_out.tif"
                paths[y] = p if lead1 and os.path.exists(p) else f"{root}/cut_{y}/{y}/preds_out.tif"
                print(f"[ti_bar_fig]   {y} from {paths[y]}")
            paths |= {y: PRED.format(year=y) for y in a.forecast_years}
            pred = {y: expected_km2(p, mask_of(y), tr, shape, a.pos_weight, cal, px_km2) / 1e3
                    for y, p in paths.items()}
            lo, hi = interval_factors(a.errors, a.forest_stratum or
                                      ("total" if a.backtest_total else "inside"), a.interval,
                                      a.interval_method)
            iv = {y: (v * lo, v * hi) for y, v in pred.items()}
            if a.interval_cap:
                cap = a.interval_cap * np.mean(list(actual.values()))
                iv |= {y: (iv[y][0], min(iv[y][1], cap)) for y in a.forecast_years}
                print(f"[ti_bar_fig] forecast upper bounds capped at {cap:.1f}k "
                      f"({a.interval_cap} x {min(actual)}-{max(actual)} mean)")
            for y, v in sorted(pred.items()):
                print(f"[ti_bar_fig]   {y} predicted {v:.1f}k ({iv[y][0]:.1f}–{iv[y][1]:.1f}k), "
                      f"actual {actual[y]:.1f}k" if y in actual else
                      f"[ti_bar_fig]   {y} predicted {v:.1f}k ({iv[y][0]:.1f}–{iv[y][1]:.1f}k)")
            rname = a.region_name or REGION_NAMES.get(a.biome, a.biome)
            ylabel = (f"Fire-Affected Area in the\n{rname} (Thousand km²)"
                      if a.backtest_total else
                      "Fire-Affected Area in Indigenous\nTerritories (Thousand km²)")
            if a.forest_stratum:
                ylabel = (f"Fire-Affected {STRATUM_NAMES[a.forest_stratum]} Area in the\n"
                          f"{rname} (Thousand km²)")
            kind = a.forest_stratum or ("total" if a.backtest_total else "ti")
            plot_pred_vs_actual(actual, pred, iv, a.forecast_years, ylabel,
                                a.out_png or f"out/figures/fig_{kind}_pred_vs_actual"
                                             f"{'_lead1' if lead1 else ''}"
                                             f"_{min(actual)}_{max(pred)}.png",
                                f"{a.interval:.0%} Prediction Interval", talk=a.talk)
            return
        region_name = REGION_NAMES.get(a.biome, a.biome)
        masks = [("Indigenous Territories", a.ti_color, region & inside)]
        if a.total or a.share:
            masks.insert(0, (region_name, INK_SECONDARY, region))
        series = []
        for label, color, m in masks:
            print(f"[ti_bar_fig] {label}: {m.sum() * px_km2:,.0f} km²")
            actual = {y: actual_km2(a.label_dir, y, m, tr, shape, px_km2) / 1e3
                      for y in a.actual_years}
            forecast = {y: expected_km2(PRED.format(year=y), m, tr, shape, a.pos_weight, cal,
                                        px_km2) / 1e3 for y in a.forecast_years}
            for y, v in sorted((actual | forecast).items()):
                print(f"[ti_bar_fig]   {y} {'expected' if y in forecast else 'actual'}: {v:.1f}k km²")
            iv = None
            if a.interval and m is not region:    # held-out errors exist for the TI series only
                lo, hi = interval_factors(a.errors, "inside", a.interval)
                iv = {y: (v * lo, v * hi) for y, v in forecast.items()}
                for y, (l, h) in sorted(iv.items()):
                    print(f"[ti_bar_fig]   {y} {a.interval:.0%} interval: {l:.1f}–{h:.1f}k km²")
            series.append((label, color, actual, forecast, iv))
        fmt, suffix = "{:.0f}", "_total" if a.total else ""
        ylabel = ("Fire-Affected Area (Thousand km²)" if a.total else
                  "Fire-Affected Area in Indigenous\nTerritories (Thousand km²)")
        if a.share:
            (_, _, ra, rf, _), (label, color, ta, tf, _) = series
            series = [(f"Indigenous Territories ({region_name})", color,
                       {y: 100 * ta[y] / ra[y] for y in ta}, {y: 100 * tf[y] / rf[y] for y in tf},
                       None)]
            print(f"[ti_bar_fig] TIs = {100 * (region & inside).sum() / region.sum():.1f}% of "
                  f"{region_name} area")
            for y, v in sorted((series[0][2] | series[0][3]).items()):
                print(f"[ti_bar_fig]   {y} share inside TIs: {v:.1f}%")
            print(f"[ti_bar_fig]   actual-year mean: {np.mean(list(series[0][2].values())):.1f}%")
            fmt, suffix = "{:.1f}%", "_share"
            ylabel = "Share of Fire-Affected Area in\nIndigenous Territories (%)"
        years = a.actual_years + a.forecast_years
        suffix += f"_pi{round(100 * a.interval)}" if a.interval else ""
        out = f"out/figures/fig_ti_timeline_{min(years)}_{max(years)}{suffix}.png"
        plot_timeline(series, ylabel, a.out_png or out, fmt,
                      f"{a.interval:.0%} Prediction Interval" if a.interval else None)
        return

    rows = []
    for label, m in [("Inside Indigenous\nTerritories", region & inside),
                     ("Outside Indigenous\nTerritories", region & ~inside)]:
        r = actual_km2(a.label_dir, a.ref_year, m, tr, shape, px_km2) / 1e3
        f = expected_km2(pred_path, m, tr, shape, a.pos_weight, cal, px_km2) / 1e3
        rows.append((label, r, f))
        print(f"[ti_bar_fig] {label.replace(chr(10), ' ')}: {m.sum() * px_km2:,.0f} km² "
              f"({m.sum() / region.sum():.1%}), {a.ref_year} actual {r:.1f}k km², "
              f"{a.year} expected {f:.1f}k km² ({f / r - 1:+.1%})")
    r, f = sum(x[1] for x in rows), sum(x[2] for x in rows)
    print(f"[ti_bar_fig] total: {a.ref_year} actual {r:.1f}k km², {a.year} expected {f:.1f}k km² "
          f"({f / r - 1:+.1%})")
    plot_bars(rows, a.year, a.ref_year, a.out_png or f"out/figures/fig_ti_bars_{a.year}.png")


if __name__ == "__main__":
    main()
