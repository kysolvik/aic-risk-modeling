"""Ecoregion class band: class table, chip windows, record type, embedding and its guards."""

import os
import sys

import numpy as np
import pytest
import torch
from rasterio.transform import from_origin

from aic_risk_modeling.train import models, trainer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "preprocessing"))
b = pytest.importorskip("build_ecoregion_band")


def test_small_and_absent_ecoregions_become_class_zero():
    t, rows = b.class_table(np.array(["tiny", "mid", "absent", "large"]), np.array([10.0, 6000, 0, 9000]), 5000)
    assert t.ecoregion.tolist() == ["other (1 small)", "large", "mid"]
    assert t.class_id.tolist() == [0, 1, 2] and rows.tolist() == [3, 1]
    assert t.area_km2.iloc[0] == 10


def test_windows_are_north_up_and_centred():
    grid = np.arange(300 * 400).reshape(300, 400)
    tr = from_origin(1000.0, 5000.0, 10.0, 10.0)
    row, col = 40, 200
    x, y = 1000 + (col + 64) * 10.0, 5000 - (row + 64) * 10.0
    got = b.chip_windows(grid, tr, np.array([x, x]), np.array([y, y + 1000]))
    np.testing.assert_array_equal(got[0], grid[row:row + 128, col:col + 128])
    assert (got[1, :60] == 0).all() and got[1, 60, 0] == grid[0, col]    # 60 rows past the north edge


def test_records_hold_int64_ids(tmp_path):
    tf = pytest.importorskip("tensorflow")
    chips = np.random.default_rng(0).integers(0, 9, (3, 128, 128))
    b.write_bands(str(tmp_path), [7, 8, 9], chips, 2)
    files = sorted(str(p) for p in tmp_path.iterdir())
    recs = [tf.train.Example.FromString(r.numpy()).features.feature
            for r in tf.data.TFRecordDataset(files, compression_type="GZIP")]
    assert [r["md_id"].int64_list.value[0] for r in recs] == [7, 8, 9]
    np.testing.assert_array_equal(recs[2][b.BAND].int64_list.value, chips[2].ravel())


def _group(**kw):
    return {"g": {"feature_names": [b.BAND], "timesteps": [], "shape": [8, 8], "normalize": False,
                  "model_type": "class_embedding", "model_kwargs": {"num_classes": 5, "dim": 4}, **kw}}


def test_embedding_looks_up_ids_and_rejects_anything_else():
    m = trainer.build_all_models(_group())[0]
    ids = torch.randint(0, 5, (2, 8, 8, 1))
    out = m(ids)
    assert out.shape == (2, 8, 8, 4) and m.out_channels == 4
    torch.testing.assert_close(out[1, 3, 5], m.table.weight[ids[1, 3, 5, 0]])
    for bad in (ids - 1.0 - ids.max(), ids + 5, ids + 0.4):
        with pytest.raises(ValueError, match="class ids"):
            m(bad)


def test_normalizing_class_ids_is_refused():
    with pytest.raises(ValueError, match="must not be normalized"):
        trainer.build_all_models(_group(normalize=True))
    with pytest.raises(ValueError, match="num_classes"):
        models.get_class_embedding([8, 8, 1])
