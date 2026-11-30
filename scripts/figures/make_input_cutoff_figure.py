"""Full-year vs operational input windows: the months/years of each source that feed a forecast for year Y.

Operational windows are read from aic_risk_modeling.preprocess.cutoff; full-year (paper) windows
mirror geebeam_ali_inputs.py (every source calendar Y-1). Inputs of the operational model and
its full-year counterpart are drawn; operational CHIRPS CWD is hatched as pending (assets not yet
current); Hansen loss and Hansen (GLAD) alerts are operational only. Monthly NDVI/EVI
(full-year only) is omitted; static layers are identical and not shown.
Usage: make_input_cutoff_figure.py [--out_png PATH]"""

import argparse
import calendar

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

from style import GRID, INK_PRIMARY, INK_SECONDARY, SURFACE, save_figure

from aic_risk_modeling.preprocess import cutoff

FULL, OPER = "#0072b2", "#d55e00"
X_MIN, X_MAX = -48, 12          # months relative to Jan of target year Y (Jan Y-4 .. Dec Y)
N_ANNUAL, N_INDEX_MONTHS = 10, 120
NOMINAL_Y = 2027                # cutoffs are year-invariant; any Y gives the same relative windows
BAR_H, SUB_OFF, YEAR_GAP = 0.3, 0.19, 0.3
MONTH_TICK = "#d9d8d3"          # month dividers on monthly bars
FS = 9.5
DEADLINE = (10, 15)             # operational forecast deadline (month, day) of Y-1
ALERTS_LAST_MONTH = 9           # Hansen alerts: not in cutoff.py yet, assumed Sep like the other NRT sources


def yr(k):
    return "Y" if k == 0 else f"Y−{-k}"


def monthly(last_t, n):
    return {"segs": [(last_t - n + 1, last_t + 1)], "kind": "monthly"}


def calendar_window(n=12):
    """Full-year monthly window: n months ending Dec Y-1."""
    return monthly(-1, n)


def oper_window(source, n=12):
    (y, m) = cutoff.month_window(source, NOMINAL_Y, n)[-1]
    return monthly((y - NOMINAL_Y) * 12 + m - 1, n)


def annual(first, last, last_month=12):
    """Calendar years first..last (relative to Y); the last one through `last_month`."""
    segs = [(k * 12, k * 12 + 12) for k in range(first, last)]
    segs.append((last * 12, last * 12 + last_month))
    return {"segs": segs, "kind": "annual"}


def oper_fire(source, n_years):
    return annual(-n_years, -1, cutoff.last_month(source))


def pending(w):
    return {**w, "pending": True}


def oper_annual(source, n_years=1):
    lag = cutoff.ANNUAL_LAG[source]
    return annual(-lag - n_years + 1, -lag)


def deadline_t():
    """Deadline as a month index (0 = start of Jan Y), counting the deadline day itself."""
    m, d = DEADLINE
    return m - 13 + d / calendar.monthrange(NOMINAL_Y - 1, m)[1]


def rows():
    """(group, [(label, full-year window, operational window)])."""
    return [
        ("Fire History", [
            ("MCD64A1 Burned Area", annual(-N_ANNUAL, -1), oper_fire("mcd64a1", N_ANNUAL)),
            ("VNP64A1 Burned Area", annual(-1, -1), oper_fire("vnp64a1", 1)),
            ("MODIS Active Fire", annual(-N_ANNUAL, -1), oper_fire("mod14", N_ANNUAL)),
            ("VIIRS SNPP Active Fire", annual(-1, -1), oper_fire("viirs_snpp", 1)),
        ]),
        ("Vegetation", [
            ("MODIS NDVI/EVI (Annual)", annual(-N_ANNUAL, -1), oper_fire("mod13", N_ANNUAL)),
        ]),
        ("Weather", [
            ("AgERA5", calendar_window(), oper_window("agera5")),
            ("ERA5-Land", calendar_window(), oper_window("era5_land")),
            ("CHIRPS CWD (Monthly)", calendar_window(), pending(oper_window("chirps_cwd"))),
            ("CHIRPS CWD (Annual)", annual(-N_ANNUAL, -1), pending(oper_fire("chirps_cwd", N_ANNUAL))),
        ]),
        ("Land Use and People", [
            ("MapBiomas Land Cover", annual(-N_ANNUAL, -1), oper_annual("mapbiomas_amazonia", N_ANNUAL)),
            ("Hansen Forest Loss", None, oper_annual("hansen", N_ANNUAL)),
            ("Hansen Alerts", None, annual(-1, -1, ALERTS_LAST_MONTH)),
            ("VIIRS Nightlights", annual(-1, -1), oper_annual("nightlights")),
            ("LandScan Population", annual(-1, -1), oper_annual("landscan")),
        ]),
        ("Climate Indices (120 Months)", [
            ("SOI", calendar_window(N_INDEX_MONTHS), oper_window("soi_cpc", N_INDEX_MONTHS)),
            ("ONI | Niño 3.4, Niño 4", calendar_window(N_INDEX_MONTHS), oper_window("nino4", N_INDEX_MONTHS)),
            ("MEI", calendar_window(N_INDEX_MONTHS), oper_window("mei", N_INDEX_MONTHS)),
            ("AMO", calendar_window(N_INDEX_MONTHS), oper_window("amo", N_INDEX_MONTHS)),
            ("TNA", calendar_window(N_INDEX_MONTHS), oper_window("tna", N_INDEX_MONTHS)),
        ]),
    ]


def check_windows():
    """Operational windows must end before the deadline and match the cutoff table."""
    for _, items in rows():
        for label, full, oper in items:
            assert full is None or full["segs"][-1][1] == 0, label
            assert oper["segs"][-1][1] <= deadline_t(), label
    assert oper_window("tna")["segs"][0][1] == -12 + cutoff.LAST_MONTH["tna"]
    print("[input_cutoffs] windows OK")


def draw_bar(ax, y, w, color):
    if w is None:
        ax.text(-12 + 0.4, y, "Not used", ha="left", va="center", fontsize=FS - 1.5,
                fontstyle="italic", color=INK_SECONDARY)
        return
    gap = YEAR_GAP if w["kind"] == "annual" else 0.0
    for s, e in w["segs"]:
        s, e = max(s, X_MIN), min(e, X_MAX)
        if e <= s:
            continue
        if w.get("pending"):
            ax.add_patch(Rectangle((s + gap / 2, y - BAR_H / 2), e - s - gap, BAR_H,
                                   facecolor="none", edgecolor=color, hatch="/////", lw=0.8,
                                   zorder=3))
            continue
        ax.add_patch(Rectangle((s + gap / 2, y - BAR_H / 2), e - s - gap, BAR_H,
                               facecolor=color, edgecolor="none", zorder=3))
        if w["kind"] == "monthly":
            ax.vlines(range(s + 1, e), y - BAR_H / 2, y + BAR_H / 2, colors=MONTH_TICK,
                      lw=0.6, zorder=4)


def main(out_png):
    check_windows()
    groups = rows()
    n_lines = sum(len(items) + 1 for _, items in groups)
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * n_lines + 1.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.23, right=0.98, top=1 - 0.15 / fig.get_figheight(),
                        bottom=0.55 / fig.get_figheight())
    ax.set_facecolor(SURFACE)
    label_tf = blended_transform_factory(ax.transAxes, ax.transData)
    group_tf = blended_transform_factory(fig.transFigure, ax.transData)

    y = 0.0
    for group, items in groups:
        y -= 1
        ax.text(0.015, y + 0.15, group, transform=group_tf, ha="left", va="center",
                fontsize=FS, fontweight="bold", color=INK_PRIMARY)
        for label, full, oper in items:
            y -= 1
            ax.text(-0.012, y, label, transform=label_tf, ha="right", va="center",
                    fontsize=FS, color=INK_PRIMARY)
            draw_bar(ax, y + SUB_OFF, full, FULL)
            draw_bar(ax, y - SUB_OFF, oper, OPER)
            ax.axhline(y - 0.5, color=GRID, lw=0.6, zorder=1)
    y_lo, y_hi = y - 0.5, -0.5

    ax.axvspan(0, X_MAX, color=GRID, alpha=0.45, lw=0, zorder=0)
    m, d = DEADLINE
    for t, color, text, ha in ((deadline_t(), OPER, f"Operational\nForecast Deadline\n"
                                f"{d} {calendar.month_abbr[m]} Y−1", "right"),
                               (0, FULL, "Full-Year Model\nForecast Deadline\n1 Jan Y", "left")):
        ax.axvline(t, color=color, lw=1.2, ls=(0, (4, 2)), zorder=2)
        ax.text(t + (0.5 if ha == "left" else -0.5), y_hi + 0.15, text, ha=ha, va="bottom",
                fontsize=FS - 1, color=INK_PRIMARY, linespacing=1.1)

    for k in range(X_MIN // 12, X_MAX // 12 + 1):
        ax.axvline(k * 12, color=GRID, lw=0.8, zorder=1)
    ax.set_xticks([k * 12 + 6 for k in range(X_MIN // 12, X_MAX // 12)])
    ax.set_xticklabels([yr(k) if k else "Y (Target)" for k in range(X_MIN // 12, X_MAX // 12)], fontsize=FS)
    ax.set_xticks(range(X_MIN, X_MAX + 1, 3), minor=True)
    ax.tick_params(axis="x", which="major", length=0, colors=INK_SECONDARY)
    ax.tick_params(axis="x", which="minor", length=3, color=GRID)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(y_lo, y_hi + 2.0)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Year Relative to Target Year", fontsize=FS + 1, color=INK_SECONDARY)

    ax.legend(handles=[Patch(color=FULL, label="Full-Year Model (Calendar Year Y−1)"),
                       Patch(color=OPER, label=f"Operational ({calendar.month_abbr[DEADLINE[0]]} {DEADLINE[1]} Deadline)"),
                       Patch(facecolor="none", edgecolor=OPER, hatch="/////", lw=0.8,
                             label="Operational, Pending")],
              loc="upper left", ncol=1, frameon=False, fontsize=FS, handlelength=1.2,
              borderaxespad=0.2)
    save_figure(fig, out_png, "input_cutoffs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out_png", default="out/figures/fig_input_cutoffs.png")
    main(p.parse_args().out_png)
