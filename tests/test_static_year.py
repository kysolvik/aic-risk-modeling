"""build_static_year: MapBiomas year slots and Hansen cut."""

import numpy as np
import pytest
import tensorflow as tf

import build_static_year as sy
from aic_risk_modeling.preprocess import cutoff

WIDTH = 16


def _static(rng):
    s = {f'{c}_{y}': rng.random(WIDTH).astype(np.float32)
         for c in sy.LULC_FEATURES for y in range(2000, 2024)}
    lossyear = rng.integers(0, 26, WIDTH)
    s.update({f'lossfrac_{k:02d}': (lossyear == k).astype(np.float32) for k in range(1, 26)})
    for b in ['treecover2000', 'Elevation', 'Slope', 'accessibility', 'gov_type']:
        s[b] = rng.random(WIDTH).astype(np.float32)
    return s, lossyear


@pytest.mark.parametrize('target_year', [2013, 2025, 2027])
def test_year_bands(target_year):
    static, lossyear = _static(np.random.default_rng(0))
    out = sy.year_bands(static, target_year)
    assert len(out) == 6 * 10 + 7
    newest = cutoff.annual_year('mapbiomas_amazonia', target_year)
    np.testing.assert_array_equal(out['forest_-1'], static[f'forest_{newest}'])
    np.testing.assert_array_equal(out['water_-10'], static[f'water_{newest - 9}'])
    # Hansen: same as cutting lossyear at K (single 30 m pixels here)
    k = cutoff.annual_year('hansen', target_year) - 2000
    cut = np.where(lossyear > k, 0, lossyear)
    np.testing.assert_array_equal(out['loss'], (cut > 0).astype(np.float32))
    np.testing.assert_array_equal(out['lossyear'], cut.astype(np.float32))


def test_past_col6_raises():
    static, _ = _static(np.random.default_rng(0))
    with pytest.raises(ValueError, match='col6 ends'):
        sy.year_bands(static, 2028)


def test_convert_example_roundtrip():
    static, _ = _static(np.random.default_rng(1))
    feats = {'md_id': tf.train.Feature(int64_list=tf.train.Int64List(value=[7]))}
    feats.update({f'im_{k}': tf.train.Feature(float_list=tf.train.FloatList(value=v))
                  for k, v in static.items()})
    rec = tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString()
    out = tf.train.Example.FromString(sy.convert_example(rec, 2025)).features.feature
    assert out['md_id'].int64_list.value[0] == 7
    assert len(out) == 1 + 67
    np.testing.assert_array_equal(out['im_Slope'].float_list.value, static['Slope'])
