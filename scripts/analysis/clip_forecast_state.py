"""Write a calibrated forecast GeoTIFF clipped to one state ∩ basin; values are probability 0-1, NaN outside.

Usage: PYTHONPATH=scripts/figures clip_forecast_state.py --pred TIF --calibrator NPZ --out_tif TIF [--state Roraima]"""

import argparse

import numpy as np
import rasterio as rio
from rasterio.windows import Window

from aic_risk_modeling.eval.calibration import load_calibrator
from make_forecast_state_figure import ADMIN1, state_window
from style import SHP


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--calibrator", required=True)
    ap.add_argument("--out_tif", required=True)
    ap.add_argument("--state", default="Roraima", help="Natural Earth admin-1 `name`")
    a = ap.parse_args()
    with rio.open(a.pred) as s:
        rs, cs, mask, _ = state_window(ADMIN1, a.state, SHP, s.crs, s.transform, s.shape)
        win = Window(cs.start, rs.start, cs.stop - cs.start, rs.stop - rs.start)
        q = np.clip(s.read(1, window=win), 0, 1)
        profile = s.profile | dict(height=win.height, width=win.width, nodata=np.nan,
                                   transform=s.window_transform(win), dtype="float32")
    prob = np.full(q.shape, np.nan, np.float32)
    prob[mask] = np.asarray(load_calibrator(a.calibrator)(q[mask].astype(np.float32)), np.float32)
    with rio.open(a.out_tif, "w", **profile) as d:
        d.write(prob, 1)
    px = abs(profile["transform"].a * profile["transform"].e) / 1e6
    print(f"[clip] {a.state}: {mask.sum()} px, {mask.sum() * px:,.0f} km², mean {np.nanmean(prob):.4f}, "
          f"expected {np.nansum(prob, dtype=np.float64) * px:,.0f} km²; wrote {a.out_tif}")


if __name__ == "__main__":
    main()
