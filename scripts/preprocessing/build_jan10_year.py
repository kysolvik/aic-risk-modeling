#!/usr/bin/env python
"""Build one target year Y of the January 10 training data from the paper data, keyed by md_id.

Replaces, with what is published by about January 10 of Y:
    MapBiomas im_<class>_-10..-1 (newest Y-4), nightlights im_*_-1 (Y-2) and im_Population_Density (Y-3),
    from the operational data; im_NDVI_-1 / im_EVI_-1 with the mean of the Jan-Nov monthly bands.
Adds:
    im_ecoregion, im_nmme_*, im_lossfrac_-11..-1 (share of the pixel deforested in that year, Hansen), and
    md_soi_cpc / md_oni_v6 (120 months ending Dec Y-1; md_soi and md_oni come from files that ended).
The rest of the cutoffs are config keys: date_cutoffs, the lag1 / lag2 transforms, NDVI timesteps -12..-2.
Sources are never modified. Then pool the training stats with pool_stats_pbtxt.py.
Scratch: about 16 GB per year in --work_dir (not /tmp), removed at the end.
Usage: build_jan10_year.py --year 2013 --work_dir ~/jan10_work [--workers 8] [--dry_run]"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile

import numpy as np
import tensorflow as tf

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import patch_features as pf  # noqa: E402

LULC = ["forest", "pasture", "ag", "urban", "mining", "water"]
LULC_BANDS = [f"im_{c}_{-k}" for c in LULC for k in range(10, 0, -1)]
OPERATIONAL = LULC_BANDS + ["im_maximum_-1", "im_median_masked_-1", "im_cf_cvg_-1", "im_Population_Density"]
NMME = [f"im_nmme_{v}_anom_{k}" for v in ("rain", "temp") for k in range(1, 10)]
LOSS = [f"im_lossfrac_{-k}" for k in range(11, 0, -1)]    # 10 years whether the newest used is Y-1 or Y-2
FRACTIONS = {*LULC_BANDS, *LOSS}
INT_BANDS = {"im_ecoregion"}
DATA = "gs://aic-amazon/data"
INDICES = {"md_soi_cpc": "soi_cpc", "md_oni_v6": "oni_v6"}
N_INDEX_MONTHS = 120


# New band -> the paper band that should hold the same thing, and how closely (checked on every chip).
# "same" bands show the same calendar year from the other export: a wrong slot, class, chip or pixel
# order cannot pass. "similar" ones differ by a year or two or by sensor.
SAME = {**{f"im_{c}_{-k}": f"im_{c}_{-k - 3}" for c in LULC for k in range(1, 8)},
        **{f"im_{v}_-1": f"im_{v}_-2" for v in ("maximum", "median_masked", "cf_cvg")}}
SIMILAR = {b: b for b in ("im_NDVI_-1", "im_EVI_-1", "im_Population_Density")}
MAX_DIFFERENT, MIN_CORRELATION, MAX_FULLY_LOST = 0.01, 0.8, 0.1
TEMPERATURE = "im_Temperature_Air_2m_Mean_24h_monthly_-1"    # 0 K marks missing AgERA5 pixels


def source_columns(year):
    """{source: {output band: source bands}}; several source bands mean their average (see mean_valid)."""
    jan_nov = range(12, 1, -1)    # monthly bands: _-12 is January of Y-1, _-1 is December
    return {
        "operational": {b: [b] for b in OPERATIONAL},
        "static": {b: [f"im_lossfrac_{year + int(b.rsplit('_', 1)[1]) - 2000:02d}"] for b in LOSS},
        "paper": {f"im_{v}_-1": [f"im_{v}_monthly_{-k}" for k in jan_nov] for v in ("NDVI", "EVI")},
        "nmme": {b: [b] for b in NMME},
        "ecoregion": {"im_ecoregion": ["im_ecoregion"]},
    }


def mean_valid(stack):
    """Mean over axis 0, skipping months with no data (0 is the export's fill; NaN is possible too)."""
    ok = np.isfinite(stack) & (stack != 0)
    return np.where(ok, stack, 0).sum(0) / np.maximum(ok.sum(0), 1)


def climate_constants(year):
    from aic_risk_modeling.preprocess import download_clim_indices
    out = {}
    for name, index in INDICES.items():
        v = download_clim_indices(index, year - 10, year - 1).values[:, 0]
        if len(v) != N_INDEX_MONTHS or not np.isfinite(v).all():
            raise ValueError(f"{index}: expected {N_INDEX_MONTHS} finite months, got {len(v)}")
        out[name] = [float(x) for x in v]
    return out


def read_ids(shards):
    """Sorted md_ids of a small source."""
    ids = [int(tf.io.parse_single_example(r, {"md_id": tf.io.FixedLenFeature([1], tf.int64)})["md_id"][0])
           for s in shards for r in tf.data.TFRecordDataset([s], compression_type="GZIP")]
    if len(set(ids)) != len(ids):
        raise ValueError(f"repeated md_id in {shards[0]} ...")
    return sorted(ids)


def compare(new, old):
    """Sums that add up over chips: pixels, pixels that differ, and the moments for a correlation.
    Missing in both counts as equal, missing in one as different."""
    a, b = new.astype("f8"), old.astype("f8")
    lost_a, lost_b = ~np.isfinite(a), ~np.isfinite(b)
    a, b = np.where(lost_a | lost_b, 0, a), np.where(lost_a | lost_b, 0, b)
    differ = (np.abs(a - b) > 0.02 * np.maximum(1, np.abs(b))) | (lost_a != lost_b)
    return np.array([a.size, differ.sum(), a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()])


def fill_shard(job):
    """Write one source shard's bands into the table -> ([(md_id, md_x, md_y)], {band: compare() sums})."""
    table_path, index_path, shard, columns, against = job
    with open(index_path) as f:
        meta = json.load(f)
    table = np.memmap(table_path, dtype=np.float32, mode="r+", shape=tuple(meta["shape"]))
    column = {b: i for i, b in enumerate(meta["features"])}
    extra = {*against.values(), TEMPERATURE} if against else set()
    wanted = sorted({b for bands in columns.values() for b in bands} | extra)
    first = pf._first_example(shard).features.feature
    absent = [b for b in wanted if b not in first]
    if absent:
        raise ValueError(f"{shard} lacks {absent[:5]} ({len(absent)} bands)")
    spec = {b: tf.io.FixedLenFeature([meta["width"]], tf.int64 if pf._is_int(first[b].WhichOneof("kind"))
                                     else tf.float32) for b in wanted}
    spec["md_id"] = tf.io.FixedLenFeature([1], tf.int64)
    has_xy = "md_x" in first
    if has_xy:
        spec.update({k: tf.io.FixedLenFeature([1], tf.float32) for k in ("md_x", "md_y")})

    seen, sums, missing, loss = [], {b: np.zeros(7) for b in against}, {}, np.zeros((len(LOSS), 3))
    if against:
        sums[TEMPERATURE] = np.zeros(7)
    for rec in tf.data.TFRecordDataset([shard], compression_type="GZIP"):
        ex = {k: v.numpy() for k, v in tf.io.parse_single_example(rec, spec).items()}
        md_id = int(ex["md_id"][0])
        if str(md_id) not in meta["index"]:
            raise ValueError(f"{shard}: chip {md_id} is not in the paper data")
        row = meta["index"][str(md_id)]
        for band, sources in columns.items():
            v = ex[sources[0]] if len(sources) == 1 else mean_valid(np.stack([ex[s] for s in sources]))
            have = v[np.isfinite(v)]    # missing pixels are allowed (training fills in the mean) but reported
            missing[band] = missing.get(band, 0) + v.size - have.size
            if band in FRACTIONS and have.size and not (have.min() >= 0 and have.max() <= 1 + 1e-4):
                raise ValueError(f"{shard}: {band} of chip {md_id} spans {have.min()} to {have.max()}, not 0 to 1")
            if band in LOSS:
                loss[LOSS.index(band)] += (have > 0).sum(), (have > 0.99).sum(), have.sum()
            table[row, column[band]] = v
        for band, old in against.items():
            sums[band] += compare(table[row, column[band]], ex[old])
        if against:
            sums[TEMPERATURE][:2] += meta["width"], (ex[TEMPERATURE] == 0).sum()
        seen.append((md_id, *(float(ex[k][0]) if has_xy else None for k in ("md_x", "md_y"))))
    table.flush()
    return seen, {**sums, **{f"missing {b}": np.array([n]) for b, n in missing.items() if n},
                  **({"loss": loss} if LOSS[0] in columns else {})}


def check_agreement(sums, n_pixels):
    """Print how the new bands compare with the paper data; stop if any is not what it should be."""
    bad = []
    sums = dict(sums)
    print("deforested share of the area | share of deforested pixels that are fully lost:")
    for band, (lost, full, total) in zip(LOSS, sums.pop("loss")):
        wrong = full > MAX_FULLY_LOST * lost    # the October masking bug: 1 wherever all the loss fell in one year
        print(f"  {band:16s} {total / n_pixels:.2%} | {full / max(lost, 1):.1%}{'   <-- WRONG' if wrong else ''}")
        if wrong:
            bad.append(band)
    missing = {b: sums.pop(b)[0] / n_pixels for b in list(sums) if b.startswith("missing ")}
    print("pixels with no value:", ", ".join(f"{b[8:]} {v:.2%}" for b, v in missing.items()) or "none")
    print("against the paper data (share of pixels that differ | correlation):")
    for band, (n, differ, a, b, aa, bb, ab) in sums.items():
        if band == TEMPERATURE:
            print(f"  AgERA5 pixels with no data (0 K, copied as they are): {differ / n:.2%}")
            continue
        spread = np.sqrt(max(aa / n - (a / n) ** 2, 0) * max(bb / n - (b / n) ** 2, 0))
        r = (ab / n - a * b / n ** 2) / spread if spread > 0 else float(differ == 0)
        ok = differ / n <= MAX_DIFFERENT if band in SAME else r >= MIN_CORRELATION
        stop = not ok and band != "im_Population_Density"    # LandScan changes method between years
        old = SAME.get(band) or SIMILAR[band]
        print(f"  {band:24s} vs paper {old:24s} {differ / n:7.2%} | {r:.4f}{'' if ok else '   <-- WRONG' if stop else '   <-- low'}")
        if stop:
            bad.append(band)
    if bad:
        raise ValueError(f"{len(bad)} bands are not what they should be: {', '.join(bad[:8])}")


def check_coverage(ids, seen):
    """Every source must hold exactly the paper data's chips, at the same coordinates."""
    where = {}
    for source, rows in seen.items():
        got = sorted(r[0] for r in rows)
        if got != ids:
            raise ValueError(f"{source}: {len(got)} chips ({len(set(got) & set(ids))} matching), "
                             f"expected exactly {len(ids)}")
        for md_id, x, y in rows:
            if x is None:
                continue
            x0, y0 = where.setdefault(md_id, (x, y))
            if max(abs(x - x0), abs(y - y0)) > 10:    # metres; float32 rounds to about 1
                raise ValueError(f"{source}: chip {md_id} is at ({x}, {y}), elsewhere ({x0}, {y0})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--paper_root", default=f"{DATA}/fullgrid_v3_patched")
    ap.add_argument("--operational_root", default=f"{DATA}/fullgrid_v5/merged")
    ap.add_argument("--static_dir", default=f"{DATA}/fullgrid_v5/static")
    ap.add_argument("--nmme_root", default=f"{DATA}/retrain_bands/nmme")
    ap.add_argument("--ecoregion_dir", default=f"{DATA}/retrain_bands/ecoregion")
    ap.add_argument("--output_root", default=f"{DATA}/fullgrid_v3_jan10")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true", help="read and check everything, write no data")
    a = ap.parse_args(argv)

    name = f"allpreds_{a.year}"
    dirs = {"paper": f"{a.paper_root}/{name}", "operational": f"{a.operational_root}/{name}",
            "static": a.static_dir, "nmme": f"{a.nmme_root}/{name}", "ecoregion": a.ecoregion_dir}
    shards = {s: pf._list_shards(d) for s, d in dirs.items()}
    out_dir = f"{a.output_root}/{name}"
    if tf.io.gfile.exists(f"{out_dir}/stats.pbtxt"):
        raise SystemExit(f"{out_dir} is already finished; delete it by hand to rebuild")

    if not a.dry_run:    # a login without write access should fail now, not after the slow part
        tf.io.gfile.makedirs(a.output_root)
        probe = f"{a.output_root}/.write_test_{name}"
        with tf.io.gfile.GFile(probe, "w") as f:
            f.write("ok")
        tf.io.gfile.remove(probe)

    columns = source_columns(a.year)
    features = [b for bands in columns.values() for b in bands]
    ids = read_ids(shards["ecoregion"])
    width = len(pf._feature_values(pf._first_example(shards["ecoregion"][0]).features.feature["im_ecoregion"])[1])
    meta = {"index": {str(i): k for k, i in enumerate(ids)}, "features": features, "width": width,
            "kinds": {b: "int64_list" if b in INT_BANDS else "float_list" for b in features},
            "shape": [len(ids), len(features), width], "constants": climate_constants(a.year)}
    size = 4 * int(np.prod(meta["shape"]))
    work_dir = os.path.expanduser(a.work_dir)
    os.makedirs(work_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"{name}_", dir=work_dir)
    try:
        free = shutil.disk_usage(work).free
        print(f"{name}: {len(ids)} chips, {len(features)} bands; scratch {size / 1e9:.1f} GB, "
              f"{free / 1e9:.1f} GB free", flush=True)
        if free < 1.1 * size:
            raise SystemExit("not enough disk space in --work_dir")
        table_path, index_path = os.path.join(work, "table.f32"), os.path.join(work, "index.json")
        with open(table_path, "wb") as f:
            f.truncate(size)
        with open(index_path, "w") as f:
            json.dump(meta, f)

        # The paper data goes last: its bands are compared with what the others filled in.
        seen, sums = {s: [] for s in columns}, {}
        for group in ([s for s in columns if s != "paper"], ["paper"]):
            jobs = [(s, (table_path, index_path, shard, columns[s], {**SAME, **SIMILAR} if s == "paper" else {}))
                    for s in group for shard in shards[s]]
            if a.workers > 1:
                with mp.get_context("spawn").Pool(a.workers) as pool:
                    filled = pool.map(fill_shard, [j for _, j in jobs], chunksize=1)
            else:
                filled = [fill_shard(j) for _, j in jobs]
            for (source, _), (rows, part) in zip(jobs, filled):
                seen[source] += rows
                for band, v in part.items():
                    sums[band] = sums.get(band, 0) + v
            check_coverage(ids, {s: r for s, r in seen.items() if r or s in group})
        print(f"every source holds the same {len(ids)} chips", flush=True)
        check_agreement(sums, len(ids) * width)

        args = argparse.Namespace(data_dirs=[dirs["paper"]], output_root=a.output_root, dry_run=a.dry_run,
                                  tfrecord_pattern="*.tfrecord.gz", limit_shards=None, allow_missing=False,
                                  skip_schema=False, skip_stats=False)
        everything = [*features, *meta["constants"]]
        out_dirs, patch_jobs = pf.plan_jobs(args, everything)
        results = pf.run_jobs(patch_jobs, table_path, index_path, a.workers)
        pf.report(results, everything, [added for _, _, added in out_dirs if added])
        pf.write_sidecars(args, out_dirs, patch_jobs, results, table_path, meta)
        if not a.dry_run:
            for src, dst, _, _ in patch_jobs[:3]:
                pf.verify_shard(src, dst, everything)
            print(f"finished {out_dir}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
