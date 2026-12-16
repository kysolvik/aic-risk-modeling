"""Talk figure: year-to-year change in fire-affected area, actual vs models (fwdpair_2022 fold).

Bars = % change between consecutive years of the summed expected burned pixels (pos_weight-deflated
probabilities, as cv_collect_results.year_totals) vs the union-of-4 labels over the same chips.
2024/25 are write-once test years: descriptive talk comparison only, never a selection basis.
Usage: make_swing_figure.py [--models NAME=ARCH ...] [--pairs 2023-2024 2024-2025] [--from_csv CSV]"""

import argparse
import os
import sys

from style import INK_PRIMARY, INK_SECONDARY, SURFACE, save_figure, style_axes

ACTUAL = "Actual"
COLORS = {ACTUAL: "#b9b6ae", "Our Model": "#0072b2", "MTSViT": "#d55e00"}
FALLBACK = ["#009e73", "#cc79a7"]
DEFAULT_MODELS = ["Our Model=factored_v3p_union4_monthlyattn_wide_yeargain",
                  "MTSViT=mtsvit_v3p_union4_gamma"]


def totals(models, years, fold, preds_root, pos_weight):
    """Rows (model, year, E) per model plus (Actual, year, A); A must agree across models."""
    sys.path.insert(0, "scripts/cross_validation")
    from cv_collect_results import load_year_chips, year_totals
    rows, actual = [], {}
    for name, arch in models:
        for y in years:
            _, _, s, lab = load_year_chips(os.path.join(preds_root, arch, fold, str(y)))
            t = year_totals(s, lab, pos_weight)
            del s, lab
            if y in actual and abs(actual[y] - t["A"]) > 0.5:
                raise ValueError(f"{name} {y}: label total {t['A']} != {actual[y]} (different chips?)")
            actual[y] = t["A"]
            rows.append({"model": name, "year": y, "total": t["E"]})
            print(f"[swing] {name} {y}: E {t['E']:.4g}  A {t['A']:.4g}", flush=True)
    rows += [{"model": ACTUAL, "year": y, "total": a} for y, a in actual.items()]
    return rows


def plot(df, pairs, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = [ACTUAL] + [m for m in dict.fromkeys(df.model) if m != ACTUAL]
    tot = df.pivot(index="model", columns="year", values="total")
    pct = {n: [100.0 * (tot.loc[n, b] / tot.loc[n, a] - 1.0) for a, b in pairs] for n in names}

    fig, ax = plt.subplots(figsize=(9.6, 6.2), facecolor=SURFACE)
    style_axes(ax, grid_axis="y")
    xs = np.arange(len(pairs))
    width = 0.8 / len(names)
    extra = iter(FALLBACK)
    for i, n in enumerate(names):
        col = COLORS.get(n) or next(extra)
        off = (i - (len(names) - 1) / 2) * width
        bars = ax.bar(xs + off, pct[n], width=width - 0.02, color=col, label=n, zorder=3,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, pct[n]):
            ax.annotate(f"{v:+.0f}%", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 6 if v >= 0 else -6), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=15,
                        fontweight="bold" if n == ACTUAL else "normal", color=INK_PRIMARY)
    ax.axhline(0, color=INK_SECONDARY, linewidth=1.4, zorder=4)
    lim = max(abs(v) for vals in pct.values() for v in vals) * 1.25
    ax.set_ylim(-lim, lim)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a} → {b}" for a, b in pairs], fontsize=16, color=INK_SECONDARY)
    ax.set_xlim(-0.6, len(pairs) - 0.4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"
                                                                 if v else "0%"))
    ax.tick_params(colors=INK_SECONDARY, labelsize=15, length=0)
    ax.set_ylabel("Change in Fire-Affected Area", fontsize=17, color=INK_SECONDARY)
    ax.legend(loc="upper right", frameon=False, fontsize=15, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    save_figure(fig, out_png, "swing_fig")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, metavar="NAME=ARCH")
    ap.add_argument("--pairs", nargs="+", default=["2023-2024", "2024-2025"], metavar="Y0-Y1")
    ap.add_argument("--fold", default="fwdpair_2022")
    ap.add_argument("--preds_root", default="out/cv/preds")
    ap.add_argument("--pos_weight", type=float, default=10.0)
    ap.add_argument("--from_csv", default=None, help="replot from a cached totals CSV")
    ap.add_argument("--out_png", default="out/figures/fig_swing_talk.png")
    a = ap.parse_args()
    import pandas as pd
    pairs = [tuple(int(y) for y in p.split("-")) for p in a.pairs]
    if a.from_csv:
        df = pd.read_csv(a.from_csv)
    else:
        models = [tuple(m.split("=", 1)) for m in a.models]
        years = sorted({y for p in pairs for y in p})
        df = pd.DataFrame(totals(models, years, a.fold, a.preds_root, a.pos_weight))
        df.to_csv(os.path.splitext(a.out_png)[0] + ".csv", index=False)
    plot(df, pairs, a.out_png)


if __name__ == "__main__":
    main()
