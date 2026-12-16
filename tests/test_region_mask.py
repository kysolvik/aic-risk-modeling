"""Opt-in training region mask: chip windows, label IGNORE, masked loss and metrics."""

import numpy as np
import pytest
import tensorflow as tf
import torch

from aic_risk_modeling.train import data_loader, losses, region_mask
from aic_risk_modeling.train.metrics import SegmentationMetrics

PX, X0, Y0, SIZE = 10.0, 1000.0, 5000.0, 4


@pytest.fixture
def mask_npz(tmp_path):
    """A 12 x 12 grid whose left half (cols 0-5) is inside the region."""
    m = np.zeros((12, 12), np.uint8)
    m[:, :6] = 1
    m[0, 0] = 0  # one odd pixel, to pin orientation
    path = tmp_path / "region.npz"
    np.savez_compressed(path, mask=m, x0=X0, y0=Y0, px=PX)
    return str(path), m


def _centre(row, col):
    """Chip centre coords for a chip whose top-left pixel is (row, col)."""
    return X0 + (col + SIZE // 2) * PX, Y0 - (row + SIZE // 2) * PX


def _batched(rcs):
    xy = np.array([_centre(r, c) for r, c in rcs], np.float32)
    return tf.data.Dataset.from_tensor_slices(
        {"md_x": xy[:, :1], "md_y": xy[:, 1:]}).batch(len(rcs))


def test_chip_offsets_inverts_centre():
    x, y = _centre(3, 7)
    assert region_mask.chip_offsets(x, y, X0, Y0, PX, SIZE) == (3, 7)


def test_window_matches_grid(mask_npz):
    path, m = mask_npz
    rcs = [(0, 0), (5, 4), (8, 8)]
    fn = region_mask.make_region_mask_fn(path, SIZE)
    got = next(iter(_batched(rcs).map(fn).as_numpy_iterator()))[region_mask.MASK_KEY]
    assert got.shape == (3, SIZE, SIZE)
    for i, (r, c) in enumerate(rcs):
        assert np.array_equal(got[i], m[r:r + SIZE, c:c + SIZE])
    assert got[0, 0, 0] == 0 and got[0, 0, 1] == 1  # not flipped / transposed


def test_chip_off_grid_fails(mask_npz):
    path, _ = mask_npz
    fn = region_mask.make_region_mask_fn(path, SIZE)
    with pytest.raises(tf.errors.InvalidArgumentError):
        next(iter(_batched([(10, 10)]).map(fn).as_numpy_iterator()))


def test_drop_outside_keeps_touching_chips(mask_npz):
    path, _ = mask_npz
    fn = region_mask.make_region_mask_fn(path, SIZE)
    # (0, 8) is fully outside, (0, 4) straddles the edge, (4, 0) is inside.
    ds = region_mask.drop_outside(_batched([(0, 8), (0, 4), (4, 0)]).map(fn), batch_size=2)
    kept = np.concatenate([b["md_x"][:, 0] for b in ds.as_numpy_iterator()])
    assert sorted(kept) == sorted([_centre(0, 4)[0], _centre(4, 0)[0]])


def test_select_bands_sets_ignore():
    lab = np.array([[[1, 0], [1, 0]]], np.float32)
    mask = np.array([[[1, 1], [0, 0]]], np.uint8)
    ds = tf.data.Dataset.from_tensor_slices(
        {"im_feat": np.zeros_like(lab), "im_BurnDate": lab, "region_mask": mask}).batch(1)
    out_cfg = {"feature_names": ["im_BurnDate"], "transforms": {"im_BurnDate": "gt0_bool"},
               "timesteps": [], "stack_timesteps": False}
    in_cfg = {"g": {"feature_names": ["im_feat"], "transforms": {}, "timesteps": [],
                    "stack_timesteps": False}}
    _, y = next(iter(data_loader.select_bands_transform(
        ds, in_cfg, out_cfg, label_mask_key="region_mask").as_numpy_iterator()))
    assert y.dtype == np.float32
    assert np.array_equal(y[0], [[1, 0], [region_mask.IGNORE, region_mask.IGNORE]])
    _, y_plain = next(iter(data_loader.select_bands_transform(ds, in_cfg, out_cfg).as_numpy_iterator()))
    assert np.array_equal(y_plain[0], [[1, 0], [1, 0]])


def test_masked_loss_equals_loss_on_valid_pixels():
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(2, 8, 8, generator=g) > 0.8).float()
    p = torch.rand(2, 8, 8, generator=g)
    keep = torch.rand(2, 8, 8, generator=g) > 0.3
    y_masked = torch.where(keep, y, torch.full_like(y, region_mask.IGNORE))
    masked = losses.get_loss("weighted_binary_crossentropy", 10.0, ignore_negative=True)
    plain = losses.get_loss("weighted_binary_crossentropy", 10.0)
    assert torch.allclose(masked(y_masked, p), plain(y[keep], p[keep]))
    # With nothing ignored the masked loss is the ordinary loss.
    assert torch.allclose(masked(y, p), plain(y, p))


def test_masked_metrics_equal_metrics_on_valid_pixels():
    g = torch.Generator().manual_seed(1)
    y = (torch.rand(4, 16, 16, generator=g) > 0.8).float()
    p = torch.rand(4, 16, 16, generator=g)
    keep = torch.rand(4, 16, 16, generator=g) > 0.4
    y_masked = torch.where(keep, y, torch.full_like(y, region_mask.IGNORE))
    a = SegmentationMetrics(pos_weight=10.0, ignore_negative=True)
    a.update(y_masked, p)
    b = SegmentationMetrics(pos_weight=10.0)
    b.update(y[keep], p[keep])
    assert a.compute() == b.compute()
