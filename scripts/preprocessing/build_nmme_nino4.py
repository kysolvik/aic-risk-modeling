#!/usr/bin/env python
"""Niño 4 sea surface temperature forecast for Jan-Mar from each NMME model's January start.

Ensemble mean, 5N-5S / 160E-150W, area-weighted, averaged over the first three months. This is the
input of `fit_year_offset.py --form nmme_nino4`, which removes each model's own mean.
Output CSV: model, year, sst (K). Years already in --out are kept and not downloaded again, so the
next January start is added with: build_nmme_nino4.py --years 2027 --ic jan2027ic
Usage: build_nmme_nino4.py --years 1991-2026 [--ic jan2026ic] [--out out/target_panel/nmme_jan_nino4_jfm.csv]"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from build_nmme_bands import MODELS, URL, read_rows

ROW0, NROW = 85, 11        # 5N to 5S
LON0, LON1 = 160, 210      # degrees east, both included
MONTHS = 3


def nino4(sst):
    """Area-weighted box mean over months; land and fill values are left out."""
    a = np.asarray(sst, "f8")[:, :, LON0:LON1 + 1]
    ok = (a > 250) & (a < 320)
    if ok.mean() < 0.9:
        raise ValueError(f"only {ok.mean():.0%} of the Niño 4 box has valid temperatures")
    w = np.cos(np.deg2rad(90 - np.arange(ROW0, ROW0 + NROW)))[None, :, None] * ok
    return float(((np.where(ok, a, 0) * w).sum((1, 2)) / w.sum((1, 2))).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", required=True, help="e.g. 1991-2026 or 2027")
    ap.add_argument("--ic", default="jan2026ic", help="CPC folder: the newest January start")
    ap.add_argument("--out", default="out/target_panel/nmme_jan_nino4_jfm.csv")
    a = ap.parse_args()
    lo, _, hi = a.years.partition("-")

    done = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame(columns=["model", "year", "sst"])
    have = set(zip(done.model, done.year))
    jobs = [(m, y) for m in MODELS for y in range(int(lo), int(hi or lo) + 1) if (m, y) not in have]
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    def one(job):
        m, y = job
        url = URL.format(ic=a.ic, m=m, v="tmpsfc", y=y)
        return m, y, nino4(read_rows(session, url, ROW0, NROW, MONTHS))

    with ThreadPoolExecutor(2) as ex:
        new = pd.DataFrame(list(ex.map(one, jobs)), columns=["model", "year", "sst"])
    parts = [d for d in (done, new) if len(d)]
    out = pd.concat(parts).sort_values(["model", "year"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out + ".part", index=False)
    os.replace(a.out + ".part", a.out)
    print(f"{a.out}: added {len(new)} forecasts, kept {len(done)}; "
          f"{out.model.nunique()} models, {out.year.min()}-{out.year.max()}")


if __name__ == "__main__":
    main()
