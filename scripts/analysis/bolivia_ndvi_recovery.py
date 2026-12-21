"""Mean MODIS NDVI 2020-2026 inside the 2024 Bolivian megafire footprint vs nearby unburned land.

Footprint = largest 8-connected patch of the 2024 union4 burned label (463 m) in eastern Bolivia.
NDVI = MOD13A1 v6.1 mean over the 21 composites starting Jan 1 - ~Nov 17, available in every year,
SummaryQA good/marginal only (the unscreened mean, as in the model inputs, is a sensitivity check).
Unburned comparison = pixels not burned in 2024, 3-108 px (~1.4-50 km) from the footprint, inside RAISG,
reweighted to the footprint's forest-fraction distribution (10 bins). Water (2020-23 NDVI < 0.2) dropped.
Run from the repo root; first run reads Earth Engine and caches one GeoTIFF:
  python scripts/analysis/bolivia_ndvi_recovery.py [--refresh]
--burned_only: one-line figure of the footprint alone, all composites Jan-Dec (2026: to date)."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "figures"))
import style

YEARS = list(range(2020, 2027))
BASE = [2020, 2021, 2022, 2023]
SEARCH = (-64.5, -17.5, -59.5, -12.5)    # lon/lat box that contains the footprint
PAD, MIN_D, MAX_D = 120, 3, 108          # pixels
LABEL = style.LABEL_DIR + "/label_{}.tif"
FOREST = "out/forest_mapbiomas_463m/forest_2023.tif"
CACHE = "out/bolivia_ndvi/mod13a1_2020_2026.tif"
OUT = "out/bolivia_ndvi/ndvi_by_year.csv"
FIG = "out/figures/fig_bolivia_ndvi_recovery"
CACHE_FULL = "out/bolivia_ndvi/mod13a1_2020_2026_jan_dec.tif"
OUT_FULL = "out/bolivia_ndvi/ndvi_by_year_burned_jan_dec.csv"
FIG_FULL = "out/figures/fig_bolivia_ndvi_burned_only"


def footprint():
    """(window, mask) of the largest 2024 burned patch, padded by PAD pixels."""
    with rasterio.open(LABEL.format(2024)) as r:
        box = from_bounds(*transform_bounds("EPSG:4326", r.crs, *SEARCH), r.transform)
        lab, _ = ndimage.label(r.read(1) > 0, np.ones((3, 3)))    # full mosaic: patch is not clipped
        sl = box.round_offsets().round_lengths().toslices()
        size = np.bincount(lab[sl].ravel())
        size[0] = 0
        m = lab == size.argmax()
        ys, xs = np.where(m)
        r0, c0 = max(ys.min() - PAD, 0), max(xs.min() - PAD, 0)
        r1, c1 = min(ys.max() + PAD + 1, r.height), min(xs.max() + PAD + 1, r.width)
        return Window(c0, r0, c1 - c0, r1 - r0), m[r0:r1, c0:c1]


def download(win, cache=CACHE, full_year=False):
    """Per year: QA-screened mean, unscreened mean, number of good composites. int16 GeoTIFF."""
    import ee
    ee.Initialize(project="tropics-woodwell")
    with rasterio.open(LABEL.format(2024)) as r:
        t = r.window_transform(win)
        prof = dict(driver="GTiff", width=int(win.width), height=int(win.height), count=3 * len(YEARS),
                    dtype="int16", crs=r.crs, transform=t, compress="deflate", predictor=2)
    grid = {"dimensions": {"width": prof["width"], "height": prof["height"]},
            "affineTransform": {"scaleX": t.a, "shearX": 0, "translateX": t.c,
                                "shearY": 0, "scaleY": t.e, "translateY": t.f},
            "crsCode": "SR-ORG:6974"}

    def fetch(y):
        col = (ee.ImageCollection("MODIS/061/MOD13A1")
               .filterDate(f"{y}-01-01", f"{y + 1}-01-01" if full_year else f"{y}-11-20"))
        n = col.size().getInfo()
        if full_year:
            print(y, n, "composites")
            assert n == 23 or y == YEARS[-1], (y, n)
        else:
            assert n == 21, (y, n)
        good = col.map(lambda i: i.select("NDVI").updateMask(i.select("SummaryQA").lte(1)))
        img = ee.Image.cat([good.mean().round().unmask(-9999).toInt16().rename("good"),
                            col.select("NDVI").mean().round().unmask(-9999).toInt16().rename("all"),
                            good.count().unmask(0).toInt16().rename("n")])
        return ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid})

    # one request per year (the whole stack exceeds the 50 MB request limit), sent in parallel
    with ThreadPoolExecutor(len(YEARS)) as ex:
        raws = list(ex.map(fetch, YEARS))
    out = []
    for raw in raws:
        with rasterio.MemoryFile(raw) as mf, mf.open() as r:
            out.append(r.read())
    nbytes = sum(map(len, raws))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with rasterio.open(cache, "w", **prof) as w:
        w.write(np.concatenate(out))
    print(f"downloaded {nbytes / 1e6:.1f} MB -> {cache}")


def burned_only(win, burned, refresh):
    """Mean NDVI of the footprint alone, Jan-Dec."""
    if refresh or not os.path.exists(CACHE_FULL):
        download(win, CACHE_FULL, full_year=True)
    with rasterio.open(CACHE_FULL) as r:
        assert r.shape == burned.shape, "cache does not match the footprint window; use --refresh"
        good = r.read(list(range(1, 3 * len(YEARS), 3))).astype("float64")
    m = burned & (good > -3000).all(0)
    m &= good[:4].mean(0) >= 2000    # water
    df = pd.DataFrame(dict(year=YEARS, ndvi_burned=[g[m].mean() / 1e4 for g in good], n_px=m.sum()))
    df.to_csv(OUT_FULL, index=False, float_format="%.4f")
    print(df.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.axvspan(2023.5, 2024.5, color=style.SHADE, zorder=0)
    ax.text(2024, 0.98, "Fire year", transform=ax.get_xaxis_transform(), ha="center", va="top",
            color=style.INK_PRIMARY, fontsize=9)
    ax.plot(df.year, df.ndvi_burned, "o-", color="#d55e00", lw=2, ms=6)
    style.style_axes(ax, "y")
    ax.margins(y=0.15)
    ax.set_xticks(YEARS)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean NDVI")
    ax.tick_params(colors=style.INK_PRIMARY, labelsize=9)
    fig.tight_layout()
    style.save_figure(fig, FIG_FULL + ".png", "bolivia_ndvi")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="download again even if cached")
    ap.add_argument("--burned_only", action="store_true", help="simple Jan-Dec figure, footprint only")
    a = ap.parse_args()

    win, burned = footprint()
    if a.burned_only:
        return burned_only(win, burned, a.refresh)
    if a.refresh or not os.path.exists(CACHE):
        download(win)
    with rasterio.open(CACHE) as r:
        assert r.shape == burned.shape, "cache does not match the footprint window; use --refresh"
        d = r.read().astype("float32").reshape(len(YEARS), 3, *r.shape)
    with rasterio.open(LABEL.format(2024)) as r:
        tr, crs, px_km2 = r.window_transform(win), r.crs, (r.res[0] / 1000) ** 2
    lab = {}
    for y in range(2020, 2026):
        with rasterio.open(LABEL.format(y)) as r:
            lab[y] = r.read(1, window=win) > 0
    with rasterio.open(FOREST) as r:
        forest = r.read(1, window=win)
    raisg = gpd.read_file(style.SHP).to_crs(crs)
    inside = rasterize(raisg.geometry, out_shape=burned.shape, transform=tr).astype(bool)

    good = np.where(d[:, 0] > -3000, d[:, 0] / 1e4, np.nan)
    every = np.where(d[:, 1] > -3000, d[:, 1] / 1e4, np.nan)
    land = np.nanmean(good[:4], axis=0) >= 0.2
    valid = np.isfinite(good).all(0) & np.isfinite(every).all(0) & (forest <= 100) & inside & land
    dist = ndimage.distance_transform_edt(~burned)
    fire = burned & valid
    ctrl = ~lab[2024] & (dist >= MIN_D) & (dist <= MAX_D) & valid
    other = np.any([lab[y] for y in (2020, 2021, 2022, 2023, 2025)], axis=0)

    ys, xs = np.where(burned)
    lon, lat = transform(crs, "EPSG:4326", *[[v] for v in tr * (xs.mean() + .5, ys.mean() + .5)])
    print(f"footprint {burned.sum()} px = {burned.sum() * px_km2:,.0f} km2, centre {lon[0]:.2f}, {lat[0]:.2f}; "
          f"used {fire.sum()} px, unburned {ctrl.sum()} px")
    print("share of footprint also burned:",
          {y: round(float(lab[y][fire].mean()), 3) for y in lab if y != 2024}, "any:", round(float(other[fire].mean()), 3))
    print("mean good composites of 21:", {y: (round(float(d[i, 2][fire].mean()), 1), round(float(d[i, 2][ctrl].mean()), 1))
                                          for i, y in enumerate(YEARS)}, "(burned, unburned)")

    fbin = np.minimum(forest // 10, 9)
    rows = []
    for cover, cm in (("all", valid), ("forest", valid & (forest >= 50)), ("nonforest", valid & (forest < 50))):
        for subset, sm in (("all", valid), ("burned_2024_only", ~other)):
            f, c = fire & cm & sm, ctrl & cm & sm
            nf, nc = (np.bincount(fbin[m], minlength=10) for m in (f, c))
            assert (nc[nf > 0] > 0).all(), (cover, subset, nf, nc)
            w = (nf / np.maximum(nc, 1))[fbin[c]]
            for screen, arr in (("good_qa", good), ("no_qa", every)):
                b = np.array([arr[i][f].mean(dtype="float64") for i in range(len(YEARS))])
                u = np.array([np.average(arr[i][c], weights=w) for i in range(len(YEARS))])
                gap = b - u
                g0 = gap[:4].mean()
                for i, y in enumerate(YEARS):
                    rows.append(dict(cover=cover, subset=subset, screen=screen, year=y, n_burned=f.sum(),
                                     n_unburned=c.sum(), ndvi_burned=b[i], ndvi_unburned=u[i], gap=gap[i],
                                     gap_change=gap[i] - g0))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(df[df.screen == "good_qa"].round(4).to_string(index=False))
    print("no QA screen, gap_change:")
    print(df[(df.screen == "no_qa") & (df.subset == "all")].pivot(index="cover", columns="year", values="gap_change").round(4))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (cover, name) in zip(axes, (("all", "All land"), ("forest", "Forest"), ("nonforest", "Non-forest"))):
        s = df[(df.cover == cover) & (df.subset == "all") & (df.screen == "good_qa")]
        ax.axvspan(2023.5, 2024.5, color=style.SHADE, zorder=0)
        ax.plot(s.year, s.ndvi_unburned, "o--", color="#0072b2", lw=1.8, ms=5, label="Nearby unburned")
        ax.plot(s.year, s.ndvi_burned, "o-", color="#d55e00", lw=1.8, ms=5, label="Burned in 2024")
        style.style_axes(ax, "y")
        ax.set_xticks(YEARS)
        ax.set_xlabel("Year")
        ax.text(0.02, 1.03, name, transform=ax.transAxes, color=style.INK_PRIMARY, fontsize=11)
        ax.tick_params(colors=style.INK_PRIMARY, labelsize=9)
    axes[0].set_ylabel("Mean NDVI (January to November)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    style.save_figure(fig, FIG + ".png", "bolivia_ndvi")


if __name__ == "__main__":
    main()
