#!/usr/bin/env python
"""Build a per-pixel ecoregion class band for every chip from the RESOLVE 2017 ecoregions.

Classes 1..K are the ecoregions covering at least --min_area km2 of the region (--shp), largest first.
Class 0 is everything else: smaller ecoregions, ones outside the region, and pixels in no ecoregion.
Inside the region, pixels the shapefile misses (coast, rivers) take the nearest ecoregion first.
Output: <out>/bands/ecoregion-*.tfrecord.gz with md_id and im_ecoregion (int64). The band does not
change by year, so one patch_features.py run with this --corrected_dir covers every data dir.
<out>/classes.csv lists the ids; the model's num_classes is its number of rows.
Config: a group of its own with "normalize": false, "model_type": "class_embedding" and
"model_kwargs": {"num_classes": <rows>, "dim": 8}, listed in decoder_config.pixel_groups.
Usage: build_ecoregion_band.py [--min_area 5000] [--out ../data/ecoregions/chip_bands]"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import rasterio as rio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "figures")]
from make_ecoregion_error_figure import ecoregion_grid, load_ecoregions  # noqa: E402
from style import BIOGEO_SHP, ECOREGION_SHP, LABEL_DIR  # noqa: E402

from aic_risk_modeling.eval.chips import basin_mask  # noqa: E402
from aic_risk_modeling.train.region_mask import chip_offsets  # noqa: E402

BAND, SIZE = "im_ecoregion", 128


def class_table(names, area_km2, min_area):
    """Class id, name and area; class 0 collects every ecoregion under min_area."""
    d = pd.DataFrame({"ecoregion": names, "area_km2": area_km2})
    big = d[d.area_km2 >= min_area].sort_values("area_km2", ascending=False)
    small = d[(d.area_km2 > 0) & (d.area_km2 < min_area)]
    other = pd.DataFrame({"ecoregion": [f"other ({len(small)} small)"], "area_km2": [small.area_km2.sum()]})
    out = pd.concat([other, big])
    out.insert(0, "class_id", np.arange(len(out)))
    return out, big.index.to_numpy()    # row numbers of classes 1..K


def class_grid(g, inside, tr, min_area):
    """(class raster, class table) on the grid; ecoregion pixels outside the region keep their class."""
    from rasterio.features import rasterize
    z = ecoregion_grid(g, inside, tr)
    area = np.bincount(z[inside], minlength=len(g)) * abs(tr.a * tr.e) / 1e6
    table, rows = class_table(g.ECO_NAME.to_numpy(), area, min_area)
    around = rasterize(((geom, i) for i, geom in enumerate(g.geometry)), out_shape=inside.shape,
                       transform=tr, fill=-1, dtype="int16")
    z = np.where(inside, z, around)
    lookup = np.zeros(len(g) + 1, np.uint8)    # last slot: z == -1, no ecoregion
    lookup[rows] = np.arange(1, len(rows) + 1)
    return lookup[z], table


def chip_windows(classes, tr, x, y):
    """(chip, SIZE, SIZE) windows from centre coords; pixels past the grid edge are class 0."""
    row, col = chip_offsets(x, y, tr.c, tr.f, tr.a, SIZE)
    pad = np.pad(classes, SIZE)
    if min(row.min(), col.min()) < -SIZE or row.max() > classes.shape[0] or col.max() > classes.shape[1]:
        raise SystemExit("a chip lies entirely outside the grid")
    return np.stack([pad[r + SIZE:r + 2 * SIZE, c + SIZE:c + 2 * SIZE] for r, c in zip(row, col)])


def write_bands(out_dir, ids, chips, shards):
    import tensorflow as tf
    os.makedirs(out_dir, exist_ok=True)
    opts = tf.io.TFRecordOptions(compression_type="GZIP")

    def ints(v):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=v))

    for s, part in enumerate(np.array_split(np.arange(len(ids)), shards)):
        path = os.path.join(out_dir, f"ecoregion-{s:05d}-of-{shards:05d}.tfrecord.gz")
        with tf.io.TFRecordWriter(path + ".part", opts) as w:
            for k in part:
                feats = {"md_id": ints([int(ids[k])]), BAND: ints(chips[k].ravel().tolist())}
                w.write(tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString())
        os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min_area", type=float, default=5000, help="km2 inside --shp")
    ap.add_argument("--shp", default=BIOGEO_SHP, help="region the areas are measured in")
    ap.add_argument("--eco_shp", default=ECOREGION_SHP)
    ap.add_argument("--grid", default=os.path.join(LABEL_DIR, "label_2022.tif"), help="GeoTIFF on the chip grid")
    ap.add_argument("--panel", default="out/target_panel/panel.parquet", help="for md_id, md_x, md_y")
    ap.add_argument("--out", default="../data/ecoregions/chip_bands")
    ap.add_argument("--shards", type=int, default=4)
    a = ap.parse_args()

    with rio.open(a.grid) as src:
        crs, tr, shape = src.crs, src.transform, src.shape
    inside, _ = basin_mask(a.shp, crs, tr, shape)
    classes, table = class_grid(load_ecoregions(a.eco_shp, crs), inside, tr, a.min_area)
    chips = pd.read_parquet(a.panel, columns=["md_id", "md_x", "md_y"]).groupby("md_id").first()
    windows = chip_windows(classes, tr, chips.md_x.to_numpy(), chips.md_y.to_numpy())
    write_bands(os.path.join(a.out, "bands"), chips.index.to_numpy(), windows, a.shards)
    table.round(1).to_csv(os.path.join(a.out, "classes.csv"), index=False)
    share = (windows == 0).mean()
    print(f"{len(chips)} chips, num_classes {len(table)} -> {a.out}; class 0 covers {share:.1%} of all "
          f"chip pixels and {(classes[inside] == 0).mean():.2%} of the region")


if __name__ == "__main__":
    main()
