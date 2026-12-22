"""config["date_cutoffs"]: past-year day-of-year bands are zeroed after a calendar date, before normalization."""

import json

import numpy as np
import pytest
import tensorflow as tf

from aic_risk_modeling.predict import core
from aic_risk_modeling.train import data_loader

CUTS = {"im_BurnDate_-1": "11-30"}
DAYS = np.array([[0, 304], [334, 335], [336, 366]], np.float32)    # one 3 x 2 "chip"


def _batch(years, dtype=np.float32):
    x = np.repeat(DAYS[None], len(years), 0).astype(dtype)
    return tf.data.Dataset.from_tensor_slices({
        "im_BurnDate_-1": x, "im_BurnDate_-2": x, "im_BurnDate_0": x,
        "md_year": np.array(years, np.int64)[:, None]}).batch(len(years))


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_cutoff_knows_leap_years_and_touches_only_the_named_band(dtype):
    # Y-1 = 2018 (365 days), 2020 (leap), 2016 (leap)
    ds = data_loader.apply_date_cutoffs(_batch([2019, 2021, 2017], dtype), {"date_cutoffs": CUTS})
    got = next(iter(ds.as_numpy_iterator()))
    plain, leap = [[0, 304], [334, 0], [0, 0]], [[0, 304], [334, 335], [0, 0]]
    np.testing.assert_array_equal(got["im_BurnDate_-1"], [plain, leap, leap])
    assert got["im_BurnDate_-1"].dtype == dtype
    for other in ("im_BurnDate_-2", "im_BurnDate_0"):
        np.testing.assert_array_equal(got[other], np.repeat(DAYS[None], 3, 0))


def test_no_key_returns_the_same_dataset():
    ds = _batch([2019])
    assert data_loader.apply_date_cutoffs(ds, {}) is ds


def test_label_and_bad_dates_are_refused():
    with pytest.raises(ValueError, match="past-year"):
        data_loader.make_date_cutoff_fn({"im_BurnDate_0": "11-30"})
    with pytest.raises(ValueError):
        data_loader.make_date_cutoff_fn({"im_BurnDate_-1": "11-31"})


def test_prediction_cuts_before_normalizing(tmp_path, monkeypatch):
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"features": {"im_BurnDate_-1": {
        "mean": 100.0, "stddev": 50.0, "min": 0.0, "max": 366.0, "median": 0.0}}}))
    ds = _batch([2019]).map(lambda f: {**f, "md_x": f["md_year"], "md_y": f["md_year"]})
    monkeypatch.setattr(core.train, "build_merged_dataset", lambda *a, **k: ds)
    group = {"feature_names": ["im_BurnDate_-1"], "transforms": {}, "timesteps": [], "normalize": True,
             "stack_timesteps": False}
    out = {"feature_names": ["im_BurnDate_0"], "transforms": {}, "timesteps": [], "normalize": False,
           "stack_timesteps": False}
    cfg = {"input_features": {"im": group}, "output_features": out, "date_cutoffs": CUTS}
    x, _ = next(iter(core.build_dataset(cfg, "d", str(stats), "*", 1, None).as_numpy_iterator()))
    want = (np.array([[0, 304], [334, 0], [0, 0]]) - 100) / 50
    np.testing.assert_allclose(x["im"][0, ..., 0], want, atol=1e-5)
