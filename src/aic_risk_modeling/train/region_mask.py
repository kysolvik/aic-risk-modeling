"""Opt-in training region: labels outside a region become IGNORE and drop out of loss + metrics.

Config: top-level "region_mask": <path to .npz from scripts/analysis/build_region_mask.py>.
The npz holds one grid-aligned uint8 raster (`mask`, 1 = inside) plus its grid (`x0`, `y0`, `px`).
Each chip's window is sliced from its raw centre coords md_x/md_y with the predict georeferencing
(top-left = centre - size/2 pixels; predict/core.write_batch). Inputs are untouched: pixels
outside the region still feed the model as context. Prediction ignores this key."""

import io

import numpy as np
import tensorflow as tf

IGNORE = -1.0
MASK_KEY = "region_mask"


def load_region_mask(path):
    """{'mask': (H, W) uint8, 'x0', 'y0', 'px'} from a local or gs:// npz."""
    with tf.io.gfile.GFile(path, "rb") as f:
        npz = np.load(io.BytesIO(f.read()))
        out = {"mask": npz["mask"].astype(np.uint8)}
        for k in ("x0", "y0", "px"):
            out[k] = float(npz[k])
    if out["px"] <= 0:
        raise ValueError(f"{path}: pixel size must be positive, got {out['px']}")
    return out


def chip_offsets(x, y, x0, y0, px, size):
    """(row, col) of a chip's top-left pixel in the mask grid, from its centre coords."""
    col = np.round((np.asarray(x, np.float64) - size // 2 * px - x0) / px).astype(np.int64)
    row = np.round((y0 - (np.asarray(y, np.float64) + size // 2 * px)) / px).astype(np.int64)
    return row, col


def make_region_mask_fn(path, size):
    """tf.data map fn for BATCHED raw feature dicts: adds features[MASK_KEY], [B, size, size] uint8.

    Must run before normalization (needs raw md_x/md_y). A chip outside the grid fails loudly."""
    rm = load_region_mask(path)
    mask = tf.constant(rm["mask"])
    x0, y0, px = rm["x0"], rm["y0"], rm["px"]
    half = size // 2

    @tf.autograph.experimental.do_not_convert
    def window(xy):
        x, y = xy[0], xy[1]
        col = tf.cast(tf.round((x - half * px - x0) / px), tf.int32)
        row = tf.cast(tf.round((y0 - (y + half * px)) / px), tf.int32)
        return tf.slice(mask, tf.stack([row, col]), [size, size])

    @tf.autograph.experimental.do_not_convert
    def add_mask(features):
        x = tf.reshape(tf.cast(features["md_x"], tf.float64), [-1])
        y = tf.reshape(tf.cast(features["md_y"], tf.float64), [-1])
        features[MASK_KEY] = tf.map_fn(window, tf.stack([x, y], axis=1),
                                       fn_output_signature=tf.TensorSpec([size, size], tf.uint8))
        return features

    return add_mask


def drop_outside(dataset, batch_size):
    """Drop chips with no in-region pixel (they carry no loss), then re-batch."""
    @tf.autograph.experimental.do_not_convert
    def touches(features):
        return tf.reduce_any(features[MASK_KEY] > 0)

    return dataset.unbatch().filter(touches).batch(batch_size)


def apply_to_labels(labels, mask):
    """Binary labels -> float32 with IGNORE wherever mask == 0."""
    return tf.where(mask > 0, tf.cast(labels, tf.float32), tf.constant(IGNORE, tf.float32))
