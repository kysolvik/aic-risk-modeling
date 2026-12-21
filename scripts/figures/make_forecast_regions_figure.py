"""Talk figure: one year's forecast over three nested regions, side by side on one colour scale, each
with its total fire-affected area: the full study region (RAISG limit), the stricter Amazon
biogeographic limit, and only the forest inside that limit.
--biome_only drops the full study region.

Forest = previous-year MapBiomas forest >= 50% (2023 after 2024), as the model inputs.
Usage: make_forecast_regions_figure.py --pred TIF --calibrator NPZ [--year 2027] [--risk_vmax 50]"""

import argparse

import numpy as np

from aic_risk_modeling.eval.calibration import load_calibrator, to_prob
from aic_risk_modeling.eval.chips import basin_mask, block_nanmean
from make_forecast_figure import (BLOCK_MAP, COUNTRY_LINE, NE_ADMIN1, area_label, bound_ticks,
                                  draw_masked, load_countries, map_km2, mask_blocks)
from make_ti_bar_figure import FOREST_DIR, forest_masks
from style import (BIOGEO_SHP, CALIBRATOR, INK_PRIMARY, INK_SECONDARY, RISK_CMAP, SHADE, SHP, SURFACE,
                   panel_box, save_figure, smooth_outline)


def plot(panels, tr, year, vmax, countries, out_png, dpi):
    """panels = [(title, probability map, outline gdf, None or (region, label, keep))]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minx, miny, maxx, maxy = panels[0][2].total_bounds    # same view in every panel
    w, h = maxx - minx, maxy - miny
    minx, maxx, miny, maxy = minx - 0.03 * w, maxx + 0.03 * w, miny - 0.10 * h, maxy + 0.03 * h
    n, panel_in, gap_in, margin_in = len(panels), 5.796, 0.216, 0.09
    fig_w = 2 * margin_in + n * panel_in + (n - 1) * gap_in
    pw, gap, left = panel_in / fig_w, gap_in / fig_w, margin_in / fig_w
    map_h = fig_w * pw * (maxy - miny) / (maxx - minx)
    top, bottom = 0.55, 1.25    # inches: titles, colorbar
    fig_h = map_h + top + bottom
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    for i, (title, prob, outline, masked) in enumerate(panels):
        ax = fig.add_axes([left + i * (pw + gap), bottom / fig_h, pw, map_h / fig_h])
        risk = mask_blocks(block_nanmean(prob, BLOCK_MAP) * 100, masked, BLOCK_MAP)
        rh, rw = risk.shape
        ax.set_facecolor("white")
        countries.plot(ax=ax, color=SHADE, edgecolor="none", zorder=1)
        countries.boundary.plot(ax=ax, color=COUNTRY_LINE, linewidth=0.6, zorder=2.5)
        im = ax.imshow(risk, origin="upper", cmap=RISK_CMAP, vmin=0, vmax=vmax,
                       interpolation="nearest", zorder=2,
                       extent=[tr.c, tr.c + rw * BLOCK_MAP * tr.a, tr.f + rh * BLOCK_MAP * tr.e, tr.f])
        if masked is not None:
            handle = draw_masked(ax, masked[0], tr, BLOCK_MAP, masked[1])
            ax.legend(handles=[handle], loc="upper right", frameon=False, fontsize=17,
                      labelcolor=INK_PRIMARY, handlelength=1.2)
        smooth_outline(outline).boundary.plot(ax=ax, color=INK_SECONDARY, linewidth=1.1, zorder=3)
        ax.set(xlim=(minx, maxx), ylim=(miny, maxy), xticks=[], yticks=[], xlabel="", ylabel="",
               aspect="equal")
        panel_box(ax)
        ax.text(0.0, 1.015, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=21,
                fontweight="bold", color=INK_PRIMARY)
        ax.text(0.02, 0.025, f"Fire affected:\n{area_label(map_km2(prob, tr))}", zorder=4,
                transform=ax.transAxes, ha="left", va="bottom", fontsize=20, color=INK_PRIMARY)
    cb_w = 6.48 / fig_w
    cax = fig.add_axes([0.5 - cb_w / 2, 0.86 / fig_h, cb_w, 0.22 / fig_h])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    bound_ticks(cb, "max")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=16, length=0, pad=5)
    cb.set_label(f"Predicted Fire Probability, {year} (%)", fontsize=18, labelpad=6)
    save_figure(fig, out_png, "forecast_regions", dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--calibrator", default=CALIBRATOR)
    ap.add_argument("--shp", default=SHP, help="full study region")
    ap.add_argument("--biogeo_shp", default=BIOGEO_SHP)
    ap.add_argument("--biome_only", action="store_true",
                    help="two panels: the biogeographic limit and its forest")
    ap.add_argument("--forest_dir", default=FOREST_DIR)
    ap.add_argument("--admin_shp", default=NE_ADMIN1)
    ap.add_argument("--risk_vmax", type=float, default=50)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out_png", default=None, help="default out/figures/fig_forecast_<year>_regions_talk.png")
    a = ap.parse_args()

    import rasterio as rio
    with rio.open(a.pred) as s:
        crs, tr, shape = s.crs, s.transform, s.shape
        q = np.clip(s.read(1).astype(np.float64), 0, 1)
    prob = to_prob(q, None, cal=load_calibrator(a.calibrator))
    full, full_gdf = basin_mask(a.shp, crs, tr, shape)
    bio, bio_gdf = basin_mask(a.biogeo_shp, crs, tr, shape)
    forest, _ = forest_masks(a.year, tr, shape, a.forest_dir)
    panels = [("Full Study Region", np.where(full, prob, np.nan), full_gdf, None),
              ("Amazon Biome", np.where(bio, prob, np.nan), bio_gdf, None),
              ("Amazon Biome, Forest Only", np.where(bio & forest, prob, np.nan), bio_gdf,
               (bio, "Non-forest", forest))]
    if a.biome_only:
        panels = panels[1:]
    for title, m, _, _ in panels:
        n = np.isfinite(m).sum()
        print(f"[forecast_regions] {title}: {n * abs(tr.a * tr.e) / 1e12:.3f}M km², fire affected "
              f"{map_km2(m, tr) / 1e3:.1f}k km² ({100 * np.nanmean(m):.2f}%)")
    print(f"[forecast_regions] biome outside the study region: {(bio & ~full).sum() / bio.sum():.2%}; "
          f"scored by the model: {(q[bio] > 0).mean():.2%}")
    plot(panels, tr, a.year, a.risk_vmax, load_countries(a.admin_shp, crs, full_gdf),
         a.out_png or f"out/figures/fig_forecast_{a.year}_regions_talk.png", a.dpi)


if __name__ == "__main__":
    main()
