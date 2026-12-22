"""Forecast bands: record encoding, block georeferencing and interpolation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "preprocessing"))
import build_nmme_bands as b  # noqa: E402
import build_nmme_nino4 as n4  # noqa: E402


def test_float_feature_matches_the_plain_encoding():
    tf = pytest.importorskip("tensorflow")
    for n in (1, 40, 16384):
        v = np.random.default_rng(0).normal(size=n).astype("f4")
        plain = tf.train.Feature(float_list=tf.train.FloatList(value=v.tolist()))
        assert b.float_feature(v).SerializeToString() == plain.SerializeToString()


def test_blocks_cover_the_chip_north_first_west_first():
    lon, lat = b.block_centres([0.0], [0.0])
    assert lon.shape == (1, b.BLOCKS, b.BLOCKS)
    assert (np.diff(lat[0, :, 0]) < 0).all() and (np.diff(lon[0, 0]) > 0).all()
    np.testing.assert_allclose([lon.mean(), lat.mean()], 0, atol=1e-9)
    half = b.SIZE * b.PX / 2 / 111195    # degrees at the equator
    assert lat.max() == pytest.approx(half * (1 - 1 / b.BLOCKS), rel=1e-3)


def test_bilinear_reproduces_a_plane_and_rejects_points_outside():
    field = (3 * b.LATS[:, None] - 2 * b.LONS[None, :])[None]
    lon, lat = np.array([-60.25, -44.0]), np.array([10.6, -20.9])
    np.testing.assert_allclose(b.bilinear(field, lon, lat)[0], 3 * lat - 2 * lon)
    with pytest.raises(ValueError):
        b.bilinear(field, np.array([-60.0]), np.array([-21.5]))


def test_nino4_box_is_area_weighted_and_skips_land():
    lat = 90.0 - np.arange(n4.ROW0, n4.ROW0 + n4.NROW)
    assert (lat[0], lat[-1]) == (5, -5)
    sst = np.full((3, n4.NROW, 360), 9999.0)    # everything outside the box is fill
    sst[:, :, 160:211] = 300 + lat[:, None] ** 2 / 10
    w = np.cos(np.deg2rad(lat))
    want = 300 + (w * lat ** 2 / 10).sum() / w.sum()
    assert n4.nino4(sst) == pytest.approx(want)
    sst[:, :, 170:172] = 9999.0
    assert n4.nino4(sst) == pytest.approx(want)
    with pytest.raises(ValueError):
        n4.nino4(np.full((3, n4.NROW, 360), 9999.0))
