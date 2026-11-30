"""Operational (Oct 31 issue) model: inputs + factored architecture, Fig 2 panel A style.

Numbers are read at runtime from the operational config, its gamma JSON and the cutoff
table; check_layout() must print OK.
Usage: make_operational_architecture_figure.py [--out_png PATH]"""

import argparse
import calendar
import json

from make_architecture_figure import (
    COLS, EDGE, ENCODER_FILL, HEADER_PT, INPUT_FILL, OUTPUT_FILL, PIXEL_M, SIGMA_R,
    SIGMA_XY, TERM_FILL, W_UNITS, arrow, check_layout, draw_box, num)
from style import INK_PRIMARY, INK_SECONDARY, SURFACE, save_figure

from aic_risk_modeling.preprocess import cutoff

CONFIG = "configs/operational/factored_v5cut_yeargain_final_2027.json"
GAMMA = "out/operational/gamma_nino4cut_burn_2002_2025.json"

H_UNITS, Y_MIN = 73.0, 8.6
HEADER_Y = 70.0
INPUT_ROWS = [
    ("annual", "im_annual", 55.0, 66.0),
    ("weather", "im_monthly_coarse", 44.2, 53.4),
    ("static", "im_single_cnn", 30.8, 42.6),
    ("location", "md_single", 23.2, 29.0),
]
HEAD_ROWS = {
    "indices": (58.6, 66.0),
    "m": (49.4, 56.7),
    "s": (41.2, 47.5),
    "c": (32.0, 39.3),
    "gamma": (21.0, 29.8),
    "year": (9.2, 14.7),
}
OUTPUT_ROWS = {
    "issue": (51.8, 66.0),
    "sigmoid": (36.6, 42.0),
    "prob": (25.6, 32.4),
    "target": (9.2, 19.4),
}
GRES_Y = 17.3


def month(m):
    return calendar.month_abbr[m]


def load_facts():
    cfg = json.load(open(CONFIG))
    gam = json.load(open(GAMMA))
    dec = cfg["decoder_config"]
    feats = cfg["input_features"]
    chip_px = int(feats["im_annual"]["shape"][0])
    weather = feats["im_monthly_coarse"]["model_kwargs"]
    years = sorted(int(d.rstrip("/").rsplit("_", 1)[1]) for d in cfg["data_dirs"])
    f = {
        "groups": {g: {"n": len(v["feature_names"]), "t": len(v.get("timesteps") or []),
                       "kw": v.get("model_kwargs", {}), "shape": v.get("shape"),
                       "names": v["feature_names"]}
                   for g, v in feats.items()},
        "chip_px": chip_px,
        "chip_km": chip_px * PIXEL_M / 1000,
        "kernel": int(dec["local_kernel"]),
        "kernel_km": int(dec["local_kernel"]) * PIXEL_M / 1000,
        "lattice": int(dec["coarse_grid"]),
        "lattice_km": chip_px / int(dec["coarse_grid"]) * PIXEL_M / 1000,
        "weather_grid": int(weather["grid"]),
        "weather_km": chip_px / int(weather["grid"]) * PIXEL_M / 1000,
        "b_clim": gam["coeffs"]["b_clim"],
        "gamma_fit": (min(gam["fit"]["fit_years"]), max(gam["fit"]["fit_years"])),
        "gamma_terms": gam["terms"],
        "train_years": (years[0], years[-1]),
        "pos_weight": cfg["pos_weight"],
        "targets": cfg["output_features"]["feature_names"],
        "issue": (month(cutoff.ISSUE_MONTH), cutoff.ISSUE_DAY),
        "last": {s: month(m) for s, m in cutoff.LAST_MONTH.items() if m is not None},
        "lag": dict(cutoff.ANNUAL_LAG),
    }
    if f["gamma_terms"] != ["nino4_jas_y1"]:
        raise SystemExit(f"{GAMMA}: expected the Nino 4 Jul-Sep form, got {f['gamma_terms']}")
    if "im_monthly_fine" in feats:
        raise SystemExit(f"{CONFIG} has im_monthly_fine; this figure draws the model without it")
    return f


def print_facts(f):
    print("[op_arch_fig] numbers shown in the figure:")
    for g, v in f["groups"].items():
        print(f"  {g:18s} {v['n']:2d} bands x {v['t']:2d} steps  {v['kw']}")
    print(f"  chip {f['chip_px']} px = {f['chip_km']:.1f} km; weather pool {f['weather_grid']} = "
          f"{f['weather_km']:.1f} km; c kernel {f['kernel']} = {f['kernel_km']:.1f} km; "
          f"m lattice {f['lattice']} = {f['lattice_km']:.1f} km")
    print(f"  gamma {f['gamma_terms']} b_clim {f['b_clim']:+.3f} fit {f['gamma_fit']}; train "
          f"{f['train_years']}; issue {f['issue']}; cutoffs {f['last']}; lags {f['lag']}")


def box_text(f):
    g, last, lag = f["groups"], f["last"], f["lag"]
    an, wx, st, ix = g["im_annual"], g["im_monthly_coarse"], g["im_single_cnn"], g["md_monthly"]
    return {
        "annual": (f"Annual · {an['t']} yr × {an['n']} bands",
                   f"MapBiomas land use (newest t−{lag['mapbiomas_amazonia']}): agriculture,\n"
                   "pasture, forest, mining, urban, water\n"
                   "MCD64A1 burned area · MOD14 active fire\n"
                   "MODIS EVI, NDVI · CHIRPS water deficit\n"
                   "year t−1 cut at each source's cutoff"),
        "weather": (f"Monthly weather · {wx['t']} mo × {wx['n']} bands",
                    "AgERA5 temperature (mean, min, max), VPD,\n"
                    "precipitation · ERA5-Land evaporation,\n"
                    "precipitation, water deficit · CHIRPS deficit\n"
                    f"{wx['t']} months to {last['agera5']} t−1 (ERA5-Land: {last['era5_land']})"),
        "static": (f"Static + previous year · {st['n']} bands",
                   "SRTM elevation, slope · travel time to cities\n"
                   f"Hansen tree cover · protected-area governance\n"
                   f"population (t−{lag['landscan']}) · night lights (t−{lag['nightlights']})\n"
                   f"year t−1: land use (t−{lag['mapbiomas_amazonia']}), EVI, NDVI, deficit,\n"
                   f"burned area (MCD64A1, VNP64A1, to {last['mcd64a1']}),\n"
                   f"VIIRS active fire (to {last['viirs_snpp']})"),
        "location": ("Location", "chip centre (x, y)"),
        "enc_annual": ("Per-pixel temporal transformer",
                       f"attention across {an['t']} years at each pixel\n"
                       f"{an['kw']['depth']} layers · {an['kw']['num_heads']} heads "
                       f"· d = {an['kw']['dim']}"),
        "enc_weather": ("Coarse temporal transformer",
                        f"pool to {f['weather_grid']}×{f['weather_grid']} "
                        f"({f['weather_km']:.1f} km) → attention\n"
                        f"across {wx['t']} months → upsample"),
        "enc_static": ("Pixel MLP", f"pointwise · {st['kw']['out_channels']} channels"),
        "enc_location": ("Fourier location code", "broadcast to every pixel"),
        "indices": (f"Climate indices · {ix['n']} × {ix['shape'][0]} months",
                    "CPC SOI, Niño 3.4, Niño 4 · AMO, MEI, TNA\n"
                    "each to its latest month at issue"),
        "m": ("m · Coarse intensity (where)",
              f"{f['lattice']}×{f['lattice']} lattice ({f['lattice_km']:.0f} km cells),\n"
              "climate indices as context"),
        "s": ("s · Pixel susceptibility (ignition)", "1×1 MLP on the pixel's own features"),
        "c": ("c · Local spread",
              f"{f['kernel']}×{f['kernel']} kernel ({f['kernel_km']:.1f} km), centre pixel\n"
              "masked: neighbours only"),
        "gamma": ("γ(t) · (1 + g_res) · Year term",
                  f"γ = {num(f['b_clim'], '.2f')} Niño 4 (Jul–Sep, t−1)\n"
                  f"standardized; frozen fit {f['gamma_fit'][0]}–{f['gamma_fit'][1]}\n"
                  "g_res: per-chip gain from location"),
        "year": ("Year t", "γ lookup"),
        "issue": (f"Issued {f['issue'][0]} {f['issue'][1]}, year t−1",
                  "every input ends at its source's latest\n"
                  "month published by the issue date;\n"
                  "training years use the same cutoffs\n\n"
                  f"trained on {f['train_years'][0]}–{f['train_years'][1]} targets\n"
                  "(all years, last epoch kept)"),
        "sigmoid": ("Sigmoid", None),
        "prob": ("Burn probability, year t", f"{PIXEL_M:.0f} m pixels · uncalibrated"),
        "target": ("Training target",
                   "burned in any of MCD64A1, VNP64A1,\n"
                   "MOD14, VIIRS active fire\n"
                   "full calendar year t\n"
                   f"weighted BCE (positives ×{f['pos_weight']:g})"),
    }


def draw(fig, ax, f):
    from matplotlib.patches import Circle, FancyBboxPatch
    import numpy as np
    T = box_text(f)
    boxes, texts, paths = {}, [], []
    ax.set_xlim(0, W_UNITS)
    ax.set_ylim(Y_MIN, H_UNITS)
    ax.set_aspect("equal")
    ax.axis("off")

    for col, label in [("inputs", "Inputs"), ("encoders", "Encoders"),
                       ("terms", "Factored head (log-odds)"), ("output", "Output")]:
        x0, x1 = COLS[col]
        t = ax.text((x0 + x1) / 2, HEADER_Y, label, ha="center", va="bottom",
                    fontsize=HEADER_PT, color=INK_SECONDARY, fontweight="bold")
        texts.append((f"hdr_{col}", t))

    ix0, ix1 = COLS["inputs"]
    ex0, ex1 = COLS["encoders"]
    sx0, sx1 = COLS["stack"]
    centers = {}
    for key, _, y0, y1 in INPUT_ROWS:
        title, body = T[key]
        draw_box(ax, key, ix0, y0, ix1, y1, title, body, INPUT_FILL, boxes, texts)
        yc = (y0 + y1) / 2
        centers[key] = yc
        eh = min(y1 - y0, 6.6) / 2
        etitle, ebody = T[f"enc_{key}"]
        draw_box(ax, f"enc_{key}", ex0, yc - eh, ex1, yc + eh, etitle, ebody,
                 ENCODER_FILL, boxes, texts)
        arrow(ax, [(ix1, yc), (ex0, yc)], paths)
        arrow(ax, [(ex1, yc), (sx0, yc)], paths)

    st0, st1 = centers["location"] - 3.0, centers["annual"] + 3.0
    ax.add_patch(FancyBboxPatch((sx0, st0), sx1 - sx0, st1 - st0,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                facecolor="#e8e6df", edgecolor=EDGE, linewidth=0.9, zorder=2))
    boxes["stack"] = (sx0, st0, sx1, st1)
    t = ax.text((sx0 + sx1) / 2, (st0 + st1) / 2,
                f"Pixel feature stack · {f['chip_px']}×{f['chip_px']} px at "
                f"{PIXEL_M:.0f} m ({f['chip_km']:.0f} km chip)",
                rotation=90, ha="center", va="center", fontsize=7.6, color=INK_PRIMARY, zorder=4)
    texts.append(("stack", t))

    tx0, tx1 = COLS["terms"]
    tmid = (tx0 + tx1) / 2
    for key in ("indices", "year"):
        y0, y1 = HEAD_ROWS[key]
        draw_box(ax, key, tx0, y0, tx1, y1, *T[key], INPUT_FILL, boxes, texts)
    for key in ("m", "s", "c", "gamma"):
        y0, y1 = HEAD_ROWS[key]
        draw_box(ax, key, tx0, y0, tx1, y1, *T[key], TERM_FILL, boxes, texts, lw=1.1)
    for key in ("m", "s", "c"):
        y0, y1 = HEAD_ROWS[key]
        arrow(ax, [(sx1, (y0 + y1) / 2), (tx0, (y0 + y1) / 2)], paths)
    arrow(ax, [(tmid, HEAD_ROWS["indices"][0]), (tmid, HEAD_ROWS["m"][1])], paths)
    arrow(ax, [(tmid, HEAD_ROWS["year"][1]), (tmid, HEAD_ROWS["gamma"][0])], paths)
    loc_y0 = INPUT_ROWS[-1][2]
    gy = HEAD_ROWS["gamma"][0] + 2.5
    lx = ix0 + 6.0
    arrow(ax, [(lx, loc_y0), (lx, GRES_Y), (tx0 - 2.2, GRES_Y), (tx0 - 2.2, gy), (tx0, gy)],
          paths, dashed=True)
    t = ax.text((ex0 + ex1) / 2, GRES_Y - 0.8, "location → g_res", ha="center", va="top",
                fontsize=7.2, color=INK_SECONDARY, style="italic")
    texts.append(("lbl_gres", t))

    ox0, ox1 = COLS["output"]
    cx, cy = SIGMA_XY
    ax.add_patch(Circle((cx, cy), SIGMA_R, facecolor=SURFACE, edgecolor=INK_SECONDARY,
                        linewidth=1.1, zorder=3))
    t = ax.text(cx, cy, "Σ", ha="center", va="center", fontsize=11, color=INK_PRIMARY, zorder=4)
    texts.append(("sigma", t))
    boxes["sigma"] = (cx - SIGMA_R, cy - SIGMA_R, cx + SIGMA_R, cy + SIGMA_R)
    for key in ("m", "s", "c", "gamma"):
        y0, y1 = HEAD_ROWS[key]
        yc = (y0 + y1) / 2
        dx, dy = (cx - tx1), (cy - yc)
        n = np.hypot(dx, dy)
        arrow(ax, [(tx1, yc), (cx - dx / n * SIGMA_R, cy - dy / n * SIGMA_R)], paths)

    bx0 = ox0 + 5.0
    bmid = (bx0 + ox1) / 2
    fills = {"issue": SURFACE, "sigmoid": ENCODER_FILL, "prob": OUTPUT_FILL, "target": SURFACE}
    for key, (y0, y1) in OUTPUT_ROWS.items():
        title, body = T[key]
        x0 = ox0 if key == "issue" else bx0
        draw_box(ax, key, x0, y0, ox1, y1, title, body, fills[key], boxes, texts,
                 center=(key == "sigmoid"), bold=(key != "target"),
                 title_color=INK_SECONDARY if key == "target" else INK_PRIMARY)
    arrow(ax, [(cx + SIGMA_R, cy), (bx0, cy)], paths)
    arrow(ax, [(bmid, OUTPUT_ROWS["sigmoid"][0]), (bmid, OUTPUT_ROWS["prob"][1])], paths)
    return boxes, texts, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_png", default="out/figures/fig_operational_architecture.png")
    a = ap.parse_args()

    f = load_facts()
    print_facts(f)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W_UNITS / 10, (H_UNITS - Y_MIN) / 10), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(SURFACE)
    boxes, texts, paths = draw(fig, ax, f)
    check_layout(fig, ax, texts, boxes, paths)
    save_figure(fig, a.out_png, "op_arch_fig")
    plt.close(fig)


if __name__ == "__main__":
    main()
