#!/usr/bin/env python
"""Build monthly rain and temperature forecast bands for every chip from NMME January starts.

Six-model mean of the ensemble-mean forecasts for Jan-Sep of the target year, as anomalies from each
model's own 1991-2012 mean for that lead (before any training year). Bilinear from the 1 degree grid
to 8 x 8 blocks per chip (7.4 km), written at full chip size so the usual loader reads them:
    im_nmme_rain_anom_1..9 (mm/day), im_nmme_temp_anom_1..9 (K);  _1 = January of the target year.
Output: <out>/allpreds_<year>/nmme-*.tfrecord.gz keyed by md_id, one --corrected_dir per year for
patch_features.py. Only the needed strip of each file is downloaded (about 0.4 MB) and cached.
Usage: build_nmme_bands.py --years 2013-2026 [--fetch_only] [--ic jan2026ic]"""

import argparse
import os
import re
import struct
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

MODELS = ["CanESM5", "GEM5.2_NEMO", "CFSv2", "NASA_GEOS5v2", "NCAR_CCSM4", "NCAR_CESM1"]
VARS = {"prate": ("im_nmme_rain_anom", 86400.0), "tmp2m": ("im_nmme_temp_anom", 1.0)}
URL = "https://ftp.cpc.ncep.noaa.gov/International/nmme/netcdf/{ic}/{m}/{m}.{v}.{y}01.ENSMEAN.fcst.nc"
BASE_YEARS = range(1991, 2013)
LEADS = 9
LATS, LONS = np.arange(11, -22, -1.0), np.arange(278, 319.0) - 360    # box around every chip
ROW0, NLON = 90 - 11, 360    # the files run 90N to 90S, 0 to 359E
PX, SIZE, BLOCKS = 463.3127, 128, 8
SINU = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m"
DECIMALS = 2    # rounding keeps the replicated blocks compressible


def ranged(session, url, spec):
    """GET byte ranges; the server answers bursts with empty redirects, so wait and retry."""
    for k in range(6):
        r = session.get(url, headers={"Range": "bytes=" + spec}, timeout=60, allow_redirects=False)
        if r.status_code == 206 and r.content:
            return r
        time.sleep(4 * (k + 1))
    raise SystemExit(f"{url}: refused {k + 1} times (last status {r.status_code})")


def fcst_offset(head):
    """Byte offset of `fcst` in a netCDF-3 header, after checking its type and shape."""
    pos = 4

    def i4():
        nonlocal pos
        pos += 4
        return struct.unpack(">i", head[pos - 4:pos])[0]

    def name():
        nonlocal pos
        n = i4()
        pos += (n + 3) // 4 * 4
        return head[pos - (n + 3) // 4 * 4:][:n].decode()

    def skip_atts():
        nonlocal pos
        i4()
        for _ in range(i4()):
            name()
            kind, n = i4(), i4()
            pos += (n * {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}[kind] + 3) // 4 * 4

    i4(), i4()
    dims = [(name(), i4()) for _ in range(i4())]
    skip_atts()
    i4()
    for _ in range(i4()):
        var, shape = name(), None
        shape = [dims[i4()][1] for _ in range(i4())]
        skip_atts()
        kind, _, begin = i4(), i4(), i4()
        if var == "fcst":
            if kind != 5 or shape[1:] != [181, 360] or shape[0] < LEADS:
                raise SystemExit(f"unexpected fcst layout: type {kind}, shape {shape}")
            return begin
    raise SystemExit("no fcst variable")


def read_rows(session, url, row0, nrow, leads):
    """Forecast (lead, row, lon 0-359) for grid rows row0.. (row 0 = 90N), downloading only those rows."""
    head = ranged(session, url, "0-5999").content
    if head[:4] == b"CDF\x01":
        begin, n = fcst_offset(head), nrow * NLON * 4
        starts = [begin + (k * 181 + row0) * NLON * 4 for k in range(leads)]
        r = ranged(session, url, ",".join(f"{s}-{s + n - 1}" for s in starts))
        mark = b"--" + re.search("boundary=(.+)", r.headers["Content-Type"]).group(1).strip('"').encode()
        parts = [p[p.index(b"\r\n\r\n") + 4:][:n] for p in r.content.split(mark)[1:-1]]
        return np.stack([np.frombuffer(p, ">f4").reshape(nrow, NLON) for p in parts])
    if head[:4] == b"\x89HDF":    # a few files are netCDF-4
        import io

        import h5py
        with h5py.File(io.BytesIO(session.get(url, timeout=90).content)) as f:
            if f["lat"][0] != 90:
                raise SystemExit(f"{url}: latitudes do not start at 90N")
            return f["fcst"][:leads, row0:row0 + nrow]
    raise SystemExit(f"{url}: unknown file format {head[:4]!r}")


def fetch(job):
    """Cache one file's (lead, lat, lon) box as .npy."""
    session, ic, m, v, y, cache = job
    path = os.path.join(cache, f"{m}_{v}_{y}.npy")
    if os.path.exists(path):
        return
    url = URL.format(ic=ic, m=m, v=v, y=y)
    a = read_rows(session, url, ROW0, len(LATS), LEADS)[:, :, 278:319].astype("f4")
    lo, hi = (-1e-6, 1e-2) if v == "prate" else (230, 330)
    if a.shape != (LEADS, len(LATS), len(LONS)) or not ((a >= lo) & (a <= hi)).all():
        raise SystemExit(f"{url}: bad shape or values {a.shape} {a.min()} {a.max()}")
    np.save(path, a)


def anomalies(cache, years):
    """{var: (year, lead, lat, lon)} six-model mean anomaly in output units."""
    out = {}
    for v, (_, scale) in VARS.items():
        total = 0.0
        for m in MODELS:
            load = lambda y: np.load(os.path.join(cache, f"{m}_{v}_{y}.npy")).astype("f8")  # noqa: E731,B023
            total = total + np.stack([load(y) for y in years]) - np.mean([load(y) for y in BASE_YEARS], 0)
        out[v] = total / len(MODELS) * scale
    return out


def block_centres(x, y):
    """lon, lat (chip, row, col) of each chip's block centres; row 0 is the northern edge."""
    from pyproj import Transformer
    step = (np.arange(BLOCKS) + 0.5) * SIZE / BLOCKS - SIZE / 2
    gx = np.asarray(x, "f8")[:, None, None] + step[None, None, :] * PX
    gy = np.asarray(y, "f8")[:, None, None] - step[None, :, None] * PX
    gx, gy = np.broadcast_arrays(gx, gy)
    return Transformer.from_crs(SINU, "EPSG:4326", always_xy=True).transform(gx, gy)


def bilinear(field, lon, lat):
    """Interpolate (..., lat, lon) on LATS/LONS to points; raises outside the box."""
    r, c = LATS[0] - lat, lon - LONS[0]
    if r.min() < 0 or c.min() < 0 or r.max() > len(LATS) - 1 or c.max() > len(LONS) - 1:
        raise ValueError("chips reach outside the downloaded box")
    i, j = np.minimum(r.astype(int), len(LATS) - 2), np.minimum(c.astype(int), len(LONS) - 2)
    fr, fc = r - i, c - j
    return ((1 - fr) * ((1 - fc) * field[..., i, j] + fc * field[..., i, j + 1])
            + fr * ((1 - fc) * field[..., i + 1, j] + fc * field[..., i + 1, j + 1]))


def float_feature(values):
    """tf.train.Feature from a float array via its wire format (about 50x faster than a value list)."""
    import tensorflow as tf

    def field(tag, body):
        n, size = len(body), b""
        while n > 127:
            size, n = size + bytes([n & 127 | 128]), n >> 7
        return tag + size + bytes([n]) + body

    packed = field(b"\x0a", np.asarray(values, "<f4").tobytes())    # FloatList.value
    return tf.train.Feature.FromString(field(b"\x12", packed))        # Feature.float_list


def write_year(job):
    import tensorflow as tf
    year, ids, bands, out_dir, shards = job
    d = os.path.join(out_dir, f"allpreds_{year}")
    os.makedirs(d, exist_ok=True)
    rep, opts = SIZE // BLOCKS, tf.io.TFRecordOptions(compression_type="GZIP")
    for s, part in enumerate(np.array_split(np.arange(len(ids)), shards)):
        path = os.path.join(d, f"nmme-{s:05d}-of-{shards:05d}.tfrecord.gz")
        with tf.io.TFRecordWriter(path + ".part", opts) as w:
            for k in part:
                feats = {"md_id": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(ids[k])]))}
                for name, a in bands.items():
                    for lead in range(LEADS):
                        full = a[lead, k].repeat(rep, 0).repeat(rep, 1).ravel()
                        feats[f"{name}_{lead + 1}"] = float_feature(full)
                w.write(tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString())
        os.replace(path + ".part", path)
    return year, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", required=True, help="target years, e.g. 2013-2026")
    ap.add_argument("--ic", default="jan2026ic", help="CPC folder: the newest January start")
    ap.add_argument("--panel", default="out/target_panel/panel.parquet", help="for md_id, md_x, md_y")
    ap.add_argument("--cache", default="../data/nmme_jan/cache")
    ap.add_argument("--out", default="../data/nmme_jan/bands")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fetch_only", action="store_true")
    a = ap.parse_args()
    lo, _, hi = a.years.partition("-")
    years = list(range(int(lo), int(hi or lo) + 1))

    os.makedirs(a.cache, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    need = sorted(set(BASE_YEARS) | set(years))
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(fetch, [(session, a.ic, m, v, y, a.cache) for v in VARS for m in MODELS for y in need]))
    print(f"cache holds {len(os.listdir(a.cache))} files for {need[0]}-{need[-1]}", flush=True)
    if a.fetch_only:
        return

    chips = pd.read_parquet(a.panel, columns=["md_id", "md_x", "md_y"]).groupby("md_id").first()
    lon, lat = block_centres(chips.md_x, chips.md_y)
    fields = {VARS[v][0]: np.round(bilinear(f, lon, lat), DECIMALS).astype("f4")
              for v, f in anomalies(a.cache, years).items()}    # (year, lead, chip, row, col)
    jobs = [(y, chips.index.to_numpy(), {n: f[i] for n, f in fields.items()}, a.out, a.shards)
            for i, y in enumerate(years)]
    with ProcessPoolExecutor(a.workers) as ex:
        for year, mb in ex.map(write_year, jobs):
            print(f"{year}: {len(chips)} chips, {mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
