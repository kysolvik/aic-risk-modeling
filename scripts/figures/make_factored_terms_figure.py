"""Factored-model decomposition figure: ignition (s), spread (c), region (m), climate (year).

Left: basin map of the climate term gamma(t) * (1 + g_res(x)) at every chip -- the year
offset with the per-location year_gain folded in. It depends only on chip location and
year, so it is computed straight from the checkpoint (no data pass) and is constant within
a chip. Right: example chips (rows) x [actual burn | predicted probability | ignition s |
spread c | region m], each log-odds term on its own symmetric scale shared down the column
(c's range dwarfs s's, so a single scale washes s out).

Chip rasters come from scripts/predict/predict_terms.py (terms_<x>-<y>.tif + mask_<x>-<y>.tif).

    PYTHONPATH=scripts/figures .venv/bin/python scripts/figures/make_factored_terms_figure.py \
        --terms_dir out/terms/factored_v5cut_nocwd_yeargain/2024 --year 2024 \
        --checkpoint out/operational/models/factored_v5cut_nocwd_yeargain/final_2027.pt \
        --gamma_json out/operational/gamma_nino4cut_burn_2002_2025.json \
        --stats out/operational/stats_2013_2025.json \
        --chip_dir out/operational/attr/factored_v5cut_nocwd_yeargain/2027/chips \
        --out_png out/figures/fig_factored_terms_2024.png

2027 (no labels): --terms_dir .../2027 --year 2027 --forecast --out_png .../fig_factored_terms_2027.png
"""

import argparse
import glob
import os
import re

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from style import (INK_PRIMARY, INK_SECONDARY, OUTSIDE, RISK_CMAP, SHP, SURFACE, save_figure, talk_png,
                   talk_scale)

CHIP_RE = re.compile(r"_(-?[\d.]+)-(-?[\d.]+)\.tif$")
TERM_COLS = [("ignition_s", "Ignition (s)\nown pixel"),
             ("spread_c", "Spread (c)\nneighbourhood"),
             ("coarse_m", "Region (m)\ncoarse intensity")]
LETTERS = "ABCDEFGH"
PX_M = 463.3127          # native pixel size (assets/example_v3.tif)


def chip_xy(path):
    m = CHIP_RE.search(os.path.basename(path))
    return float(m.group(1)), float(m.group(2))


# --------------------------------------------------------------------------- climate term

def load_factored(checkpoint, gamma_json=None):
    """load_model, but with the gamma coeffs_path swapped for a local copy (no GCS read).
    The table is overwritten by the state dict anyway; the file only sizes it."""
    from aic_risk_modeling.train.trainer import build_all_models, build_decoder
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    dcfg = dict(cfg.get("decoder_config") or {})
    if gamma_json and dcfg.get("year_offset", {}).get("coeffs_path"):
        dcfg["year_offset"] = {**dcfg["year_offset"], "coeffs_path": gamma_json}
    model = build_decoder(cfg["decoder"], build_all_models(cfg["input_features"]), dcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def norm_stats(stats_path, name):
    import json
    with open(stats_path) as f:
        s = json.load(f)
    s = s.get("features", s)[name]
    return s["mean"], s["stddev"]


def climate_term(model, xs, ys, year, stats_path):
    """gamma(year) * (1 + g_res(x, y)) at raw chip centres (same path as forward_terms)."""
    if model.year is None:
        raise ValueError("model has no year offset")
    if model.year_gain is not None and model.year_gain.input_name != "md_single":
        raise ValueError(f"year_gain reads {model.year_gain.input_name}, expected md_single")
    (mx, sx), (my, sy) = norm_stats(stats_path, "md_x"), norm_stats(stats_path, "md_y")
    coords = torch.tensor(np.stack([(xs - mx) / sx, (ys - my) / sy], 1),
                          dtype=torch.float32)[:, None, :]          # (N, 1, 2) like md_single
    with torch.no_grad():
        gamma = model.year(torch.full((len(xs), 1), float(year))).flatten()
        g_res = (model.year_gain(coords).flatten() if model.year_gain is not None
                 else torch.zeros_like(gamma))
    return float(gamma[0]), (gamma * (1 + g_res)).numpy()


def grid_raster(xs, ys, vals, chip_m):
    """Chip-centre values onto a regular grid (one cell per chip) + its transform."""
    x0, y1 = xs.min() - chip_m / 2, ys.max() + chip_m / 2
    ci = np.round((xs - xs.min()) / chip_m).astype(int)
    ri = np.round((ys.max() - ys) / chip_m).astype(int)
    out = np.full((ri.max() + 1, ci.max() + 1), np.nan)
    out[ri, ci] = vals
    return out, (x0, x0 + out.shape[1] * chip_m, y1 - out.shape[0] * chip_m, y1)


# --------------------------------------------------------------------------- chips

def load_chip(terms_path):
    with rio.open(terms_path) as src:
        names = list(src.descriptions)
        bands = {n: src.read(i + 1) for i, n in enumerate(names)}
        crs = src.crs
    d, f = os.path.split(terms_path)
    mask_path = os.path.join(d, "mask_" + f[len("terms_"):])
    with rio.open(mask_path) as src:
        bands["actual"] = src.read(1)
    return bands, crs


def shares(b):
    mag = {k: float(np.abs(b[k]).mean()) for k in ("ignition_s", "spread_c", "coarse_m")}
    tot = sum(mag.values()) or 1.0
    return {k: v / tot for k, v in mag.items()}


def fire_amount(b, forecast):
    """Burned px (labelled years), or the raw model's sum of probabilities (--forecast: the
    labels are placeholders). Raw = uncalibrated, so sum(p) overstates expected burned px."""
    return float(b["prob"].sum()) if forecast else int((b["actual"] > 0).sum())


def select_chips(chips, mode, n, min_burn, coarse_min_burn, forecast=False):
    """chips: {path: bands}. Returns [(path, regime label)]."""
    burn = {p: fire_amount(b, forecast) for p, b in chips.items()}
    if mode == "burn":
        top = sorted(chips, key=burn.get, reverse=True)[:n]
        return [(p, "") for p in top]
    sh = {p: shares(b) for p, b in chips.items()}
    elig = [p for p in chips if burn[p] >= min_burn]
    if not elig:
        raise SystemExit(f"no chip has fire amount >= {min_burn} (max {max(burn.values()):.0f})")
    picks = []

    def take(pool, key, label):
        pool = [p for p in pool if p not in [q for q, _ in picks]]
        if pool:
            picks.append((max(pool, key=key), label))

    take(elig, lambda p: sh[p]["ignition_s"], "Ignition-led")
    take(elig, lambda p: sh[p]["spread_c"], "Spread-led")
    take([p for p in chips if burn[p] >= coarse_min_burn] or elig,
         lambda p: sh[p]["coarse_m"], "Region-led")
    take(elig, lambda p: -max(sh[p].values()), "Balanced")
    return picks


# --------------------------------------------------------------------------- figure

def sym_lim(arrs, pct=99.5):
    return float(np.percentile(np.abs(np.concatenate([a.ravel() for a in arrs])), pct)) or 1.0


def plot(picks, chips, clim_map, clim_ext, gamma, year, basin, out_png, chip_m, forecast=False):
    nrow = len(picks)
    cols = ([] if forecast else ["actual"]) + ["prob"] + [k for k, _ in TERM_COLS]
    titles = ([] if forecast else ["Actual burn"]) + ["Predicted probability"] + [t for _, t in TERM_COLS]
    ncol = len(cols)
    fig = plt.figure(figsize=(4.2 + 2.0 * ncol, 0.9 + 2.0 * nrow), facecolor=SURFACE)
    left_w = 0.30
    gs_map = fig.add_gridspec(1, 1, left=0.02, right=left_w - 0.02, bottom=0.40, top=0.92)
    gs = fig.add_gridspec(nrow + 1, ncol, left=left_w + 0.10, right=0.99, bottom=0.07, top=0.92,
                          wspace=0.06, hspace=0.06, height_ratios=[1] * nrow + [0.06])

    # --- climate map
    ax = fig.add_subplot(gs_map[0])
    ax.set_facecolor(OUTSIDE)
    lim = float(np.nanmax(np.abs(clim_map)))
    im = ax.imshow(clim_map, extent=clim_ext, origin="upper", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   interpolation="nearest")
    basin.boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=0.6)
    for k, (p, _) in enumerate(picks):
        x, y = chip_xy(p)
        ax.add_patch(Rectangle((x - chip_m / 2, y - chip_m / 2), chip_m, chip_m, fill=False,
                               edgecolor=INK_PRIMARY, linewidth=1.4))
        ax.annotate(LETTERS[k], (x + chip_m / 2, y + chip_m / 2), xytext=(2, 2),
                    textcoords="offset points", fontsize=10, fontweight="bold", color=INK_PRIMARY)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")    # geopandas >=1.2 adds Easting/Northing
    ax.set_anchor("N")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Climate (γ · (1 + g)), {year}", fontsize=11, color=INK_PRIMARY)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label(f"Log-odds (basin mean γ = {gamma:+.2f})", fontsize=9)

    # --- chip grid
    lims = {k: sym_lim([chips[p][k] for p, _ in picks]) for k, _ in TERM_COLS}
    pmax = float(max(np.percentile(chips[p]["prob"], 99.5) for p, _ in picks))
    burn_cmap = ListedColormap(["#efefef", "#b30000"])
    last = {}
    for r, (p, label) in enumerate(picks):
        b = chips[p]
        for c, key in enumerate(cols):
            a = fig.add_subplot(gs[r, c])
            if key == "actual":
                last[key] = a.imshow(b[key] > 0, cmap=burn_cmap, vmin=0, vmax=1, interpolation="nearest")
            elif key == "prob":
                last[key] = a.imshow(b[key], cmap=RISK_CMAP, vmin=0, vmax=pmax, interpolation="nearest")
            else:
                last[key] = a.imshow(b[key], cmap="RdBu_r", vmin=-lims[key], vmax=lims[key],
                                     interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_color(INK_SECONDARY); s.set_linewidth(0.6)
            if r == 0:
                a.set_title(titles[c], fontsize=10, color=INK_PRIMARY)
            if c == 0:
                sh = shares(b)
                clim = float(b["gamma"].flat[0] + b["year_gain"].flat[0])
                txt = (f"{LETTERS[r]}" + (f"  {label}" if label else "")
                       + (f"\nSum of p {fire_amount(b, True):,.0f} px" if forecast
                          else f"\nBurned {fire_amount(b, False):,} px")
                       + f"\nClimate {clim:+.2f}"
                       + f"\ns/c/m {sh['ignition_s']:.2f}/{sh['spread_c']:.2f}/{sh['coarse_m']:.2f}")
                a.text(-0.06, 0.5, txt, transform=a.transAxes, ha="right", va="center",
                       fontsize=8.5, color=INK_PRIMARY)
            if r == nrow - 1 and key != "actual":
                cbar = fig.colorbar(last[key], cax=fig.add_subplot(gs[nrow, c]),
                                    orientation="horizontal")
                cbar.ax.tick_params(labelsize=7.5)
                cbar.locator = plt.MaxNLocator(4, symmetric=key != "prob")
                cbar.update_ticks()
                cbar.set_label("Probability" if key == "prob" else "Log-odds", fontsize=8.5)
    save_figure(fig, out_png, "factored_terms")
    return fig


ADMIN1_SHP = "../data/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"
SIN_R = 6371007.181      # MODIS sinusoidal sphere radius


def place_name(x, y, admin_shp=ADMIN1_SHP):
    """'State, Country' for a sinusoidal chip centre (local Natural Earth admin-1, no download)."""
    from shapely.geometry import Point
    lat = np.degrees(y / SIN_R)
    lon = np.degrees(x / (SIN_R * np.cos(np.radians(lat))))
    try:
        adm = gpd.read_file(admin_shp, bbox=(lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01))
        hit = adm[adm.contains(Point(lon, lat))]
        if len(hit):
            return f"{hit.iloc[0]['name']}, {hit.iloc[0]['admin']}"
    except Exception as e:   # missing shapefile -> fall back to coordinates
        print(f"[factored_terms] place lookup failed: {e}")
    return f"{abs(lat):.1f}\u00b0{'S' if lat < 0 else 'N'}, {abs(lon):.1f}\u00b0W"


def load_rgb(rgb_dir, x, y):
    """rgb_<x>-<y>.tif from export_chip_rgb.py -> (H, W, 3) float in [0, 1] (2-98% stretch), or None."""
    hits = [p for p in glob.glob(os.path.join(rgb_dir, "rgb_*.tif"))
            if np.allclose(chip_xy(p), (x, y), atol=1.0)]
    if not hits:
        print(f"[factored_terms] no RGB for chip {x},{y} in {rgb_dir}")
        return None
    with rio.open(hits[0]) as src:
        a = src.read().astype(np.float64)          # (3, H, W) reflectance x 1e4
        a[a <= 0] = np.nan
    lo, hi = np.nanpercentile(a, 2), np.nanpercentile(a, 98)
    rgb = np.clip((a - lo) / (hi - lo), 0, 1) ** 0.8
    return np.nan_to_num(np.moveaxis(rgb, 0, -1), nan=0.0)


def latlon_label(x, y):
    """'7.2°S, 72.4°W' for a sinusoidal chip centre."""
    lat = np.degrees(y / SIN_R)
    lon = np.degrees(x / (SIN_R * np.cos(np.radians(lat))))
    return (f"{abs(lat):.1f}\u00b0{'S' if lat < 0 else 'N'}, "
            f"{abs(lon):.1f}\u00b0{'W' if lon < 0 else 'E'}")


def plot_chips_only(picks, chips, out_png, cal=None, prob_vmax=50, talk=False, term_vmax=None,
                    row_labels=None, rgb_dir=None):
    """Chip maps only, one row per example: Actual Burn | Predicted Risk | Ignition | Spread |
    Regional. Regional = m + gamma*g_res (coarse term + the chip's location-specific year gain;
    the basin-wide gamma is left out, being the same everywhere). Each term has its own
    symmetric scale: term_vmax[key] if given (saturating), else the 99.5th pct of |value|."""
    nrow = len(picks)
    regional = {p: chips[p]["coarse_m"] + chips[p]["year_gain"] for p, _ in picks}
    cols = [("actual", "Actual Burn"), ("prob", "Predicted Risk"),
            ("ignition_s", "Ignition"), ("spread_c", "Spread"), ("regional", "Regional")]
    vals = {k: [regional[p] if k == "regional" else chips[p][k] for p, _ in picks]
            for k in ("ignition_s", "spread_c", "regional")}
    fixed = {k: v for k, v in (term_vmax or {}).items() if v}
    lims = {k: fixed.get(k) or sym_lim(v) for k, v in vals.items()}
    for k, v in vals.items():
        a = np.abs(np.concatenate([x.ravel() for x in v]))
        print(f"[factored_terms] {k}: scale +-{lims[k]:.2f}, max |v| {a.max():.2f}, "
              f"{100 * (a > lims[k]).mean():.1f}% px beyond")
    burn_cmap = ListedColormap(["#efefef", "#b30000"])
    fig = plt.figure(figsize=(13.6, 0.95 + 2.55 * nrow), facecolor=SURFACE)
    gs = fig.add_gridspec(nrow + 1, len(cols), left=0.075, right=0.985, bottom=0.13,
                          top=0.90, wspace=0.05, hspace=0.06,
                          height_ratios=[1] * nrow + [0.07])
    ims = {}
    any_rgb = False
    for r, (p, _) in enumerate(picks):
        b = chips[p]
        x, y = chip_xy(p)
        rgb = load_rgb(rgb_dir, x, y) if rgb_dir else None
        for c, (key, title) in enumerate(cols):
            a = fig.add_subplot(gs[r, c])
            ext = (0, 128, 128, 0)
            if key == "actual" and rgb is not None:
                any_rgb = True
                a.imshow(rgb, extent=ext, interpolation="bilinear")
                burn = np.ma.masked_where(b[key] <= 0, np.ones_like(b[key], dtype=float))
                a.imshow(burn, extent=ext, cmap=ListedColormap(["#ff2a00"]), vmin=0, vmax=1,
                         alpha=0.75, interpolation="nearest")
            elif key == "actual":
                a.imshow(b[key] > 0, extent=ext, cmap=burn_cmap, vmin=0, vmax=1,
                         interpolation="nearest")
            elif key == "prob":
                q = b["prob"].astype(np.float64)
                ims[key] = a.imshow(100 * (cal(q) if cal is not None else q), extent=ext,
                                    cmap=RISK_CMAP, vmin=0, vmax=prob_vmax, interpolation="nearest")
            else:
                v = regional[p] if key == "regional" else b[key]
                ims[key] = a.imshow(v, extent=ext, cmap="RdBu_r", vmin=-lims[key],
                                    vmax=lims[key], interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(INK_SECONDARY); sp.set_linewidth(0.6)
            if r == 0:
                a.set_title(title, fontsize=12, color=INK_PRIMARY, pad=6)
            if c == 0:
                label = (row_labels[r] if row_labels and r < len(row_labels)
                         else f"{place_name(x, y)}\n{latlon_label(x, y)}")
                a.text(-0.04, 0.5, label, transform=a.transAxes, rotation=90, ha="right",
                       va="center", fontsize=10, color=INK_PRIMARY, linespacing=1.3)

    # legend under Actual Burn, risk colorbar under Predicted Risk, one shared bar under the terms
    lax = fig.add_subplot(gs[nrow, 0]); lax.axis("off")
    lax.legend(handles=[Rectangle((0, 0), 1, 1, color="#ff2a00" if any_rgb else "#b30000")],
               labels=["Burned 2024"], loc="upper center", frameon=False, fontsize=9,
               handlelength=1.2)
    def bar_ax(c, frac=0.8):
        """Colorbar axis under column c, narrowed to `frac` so end labels don't collide."""
        ax = fig.add_subplot(gs[nrow, c])
        pos = ax.get_position()
        ax.set_position([pos.x0 + (1 - frac) / 2 * pos.width, pos.y0, frac * pos.width, pos.height])
        return ax

    cb = fig.colorbar(ims["prob"], cax=bar_ax(1), orientation="horizontal", extend="max")
    ticks = list(np.arange(0, prob_vmax + 1e-9, 10 if prob_vmax > 20 else 5))
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([f"{t:g}" for t in ticks[:-1]] + [f"\u2265{ticks[-1]:g}"])
    cb.ax.tick_params(labelsize=8.5)
    cb.set_label("Fire Probability (%)", fontsize=9)
    for c, key in ((2, "ignition_s"), (3, "spread_c"), (4, "regional")):
        lim = lims[key]
        over = max(float(np.abs(v).max()) for v in vals[key]) > lim
        cb = fig.colorbar(ims[key], cax=bar_ax(c), orientation="horizontal",
                          extend="both" if over else "neither")
        # fixed scales: ticks at the ends (inside the extend arrows); auto: +-t inside the ends
        t = lim if key in fixed else float(f"{0.7 * lim:.1g}")
        cb.set_ticks([-t, 0, t])
        cb.ax.set_xticklabels([f"\u2212{t:g}", "0", f"+{t:g}"])
        cb.ax.tick_params(labelsize=8.5)
        cb.set_label("Risk Contribution", fontsize=9)
    if talk:
        talk_scale(fig, lines=1.3)
    save_figure(fig, out_png, "factored_terms")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms_dir", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--checkpoint", default=None, help="LOCAL .pt (no GCS read); not needed with --chips_only")
    ap.add_argument("--gamma_json", default="out/operational/gamma_nino4cut_burn_2002_2025.json",
                    help="local copy of the config's gamma coeffs_path")
    ap.add_argument("--stats", default="out/operational/stats_2013_2025.json")
    ap.add_argument("--chip_dir", default=None,
                    help="any dir of <prefix>_<x>-<y>.tif on the chip grid (basin map cells)")
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--select", choices=["regimes", "burn"], default="regimes")
    ap.add_argument("--chips", nargs="*", default=None,
                    help="explicit 'x,y' chip centres (overrides --select)")
    ap.add_argument("--n", type=int, default=4, help="rows for --select burn")
    ap.add_argument("--forecast", action="store_true",
                    help="unlabelled year (e.g. 2027): drop the actual-burn column; select and "
                         "label chips by the raw sum of predicted probability instead")
    ap.add_argument("--min_burn", type=float, default=200,
                    help="regime eligibility: burned px, or sum of p with --forecast")
    ap.add_argument("--coarse_min_burn", type=float, default=None)
    ap.add_argument("--out_png", default=None)
    ap.add_argument("--talk", action="store_true",
                    help="presentation pass (bigger text/lines) -> *_talk.png")
    ap.add_argument("--chips_only", action="store_true",
                    help="chip maps only (no basin map/row text): Actual Burn | Predicted Risk | "
                         "Ignition | Spread | Regional (= m + location year gain)")
    ap.add_argument("--calibrator", default=None, metavar="NPZ",
                    help="Platt npz for the Predicted Risk panel in --chips_only (else raw p)")
    ap.add_argument("--prob_vmax", type=float, default=50, help="--chips_only risk scale (%%)")
    ap.add_argument("--ignition_vmax", type=float, default=1.0,
                    help="--chips_only: fixed +- scale for Ignition (0 = auto)")
    ap.add_argument("--spread_vmax", type=float, default=0, help="as --ignition_vmax (0 = auto)")
    ap.add_argument("--regional_vmax", type=float, default=0, help="as --ignition_vmax (0 = auto)")
    ap.add_argument("--row_labels", nargs="*", default=None,
                    help="--chips_only row labels (default admin-1 place + chip-centre lat/lon)")
    ap.add_argument("--rgb_dir", default=None,
                    help="--chips_only: rgb_<x>-<y>.tif (export_chip_rgb.py) under Actual Burn")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.terms_dir, "terms_*.tif")))
    if not paths:
        raise SystemExit(f"no terms_*.tif in {args.terms_dir}")
    chips, crs = {}, None
    for p in paths:
        chips[p], crs = load_chip(p)
    print(f"[factored_terms] {len(chips)} chips from {args.terms_dir}")

    if args.chips:
        want = [tuple(float(v) for v in s.split(",")) for s in args.chips]
        picks = [(next(p for p in paths if np.allclose(chip_xy(p), w)), "") for w in want]
    else:
        picks = select_chips(chips, args.select, args.n, args.min_burn,
                             args.coarse_min_burn or args.min_burn, args.forecast)
    for k, (p, label) in enumerate(picks):
        print(f"  {LETTERS[k]} {label or '-':20s} {os.path.basename(p)} shares {shares(chips[p])}")

    if args.chips_only:
        from aic_risk_modeling.eval.calibration import load_calibrator
        cal = load_calibrator(args.calibrator) if args.calibrator else None
        out_png = args.out_png or f"out/figures/fig_factored_chips_{args.year}.png"
        if args.talk:
            out_png = talk_png(out_png)
        vmax = {"ignition_s": args.ignition_vmax, "spread_c": args.spread_vmax,
                "regional": args.regional_vmax}
        plot_chips_only(picks, chips, out_png, cal, args.prob_vmax, args.talk, vmax,
                        args.row_labels, args.rgb_dir)
        return

    if not (args.checkpoint and args.chip_dir):
        ap.error("--checkpoint and --chip_dir are required unless --chips_only")
    model = load_factored(args.checkpoint, args.gamma_json)
    grid = sorted(glob.glob(os.path.join(args.chip_dir, "*_*-*.tif")))
    grid = [g for g in grid if CHIP_RE.search(g)]
    xs, ys = np.array([chip_xy(g) for g in grid]).T
    chip_m = float(np.median(np.diff(np.unique(np.round(ys, 1)))))
    if not 0.9 < chip_m / (128 * PX_M) < 1.1:
        print(f"[factored_terms] WARNING chip spacing {chip_m:.0f} m != 128 px")
    gamma, clim = climate_term(model, xs, ys, args.year, args.stats)

    # Consistency: the analytic climate term must equal the predict_terms bands.
    cx, cy = np.array([chip_xy(p) for p in paths]).T
    _, clim_chk = climate_term(model, cx, cy, args.year, args.stats)
    band = np.array([chips[p]["gamma"].flat[0] + chips[p]["year_gain"].flat[0] for p in paths])
    err = float(np.abs(clim_chk - band).max())
    print(f"[factored_terms] gamma({args.year}) = {gamma:+.3f}; climate map range "
          f"{clim.min():+.3f}..{clim.max():+.3f}; max |analytic - band| = {err:.2e}")
    assert err < 1e-4, "checkpoint/stats/year do not match the predict_terms run"

    clim_map, ext = grid_raster(xs, ys, clim, chip_m)
    basin = gpd.read_file(args.shp).to_crs(crs)
    out_png = args.out_png or f"out/figures/fig_factored_terms_{args.year}.png"
    if args.talk:
        out_png = talk_png(out_png)
    plot(picks, chips, clim_map, ext, gamma, args.year, basin, out_png, chip_m, args.forecast)


if __name__ == "__main__":
    main()
