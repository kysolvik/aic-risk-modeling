"""pr_auc and roc_auc must equal sklearn's, ties included; top_area_capture on known cases."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from aic_risk_modeling.eval.metrics import pr_auc, roc_auc, top_area_capture


@pytest.mark.parametrize("kind", ["continuous", "ties", "binary", "constant"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matches_sklearn(kind, dtype):
    rng = np.random.default_rng(0)
    y = rng.random(50_000) < 0.05
    q = np.clip(0.1 * y + rng.normal(0.2, 0.1, y.size), 0, 1)
    q = {"continuous": q, "ties": np.round(q, 1), "binary": q > 0.3, "constant": q * 0}[kind].astype(dtype)
    assert pr_auc(y, q) == pytest.approx(average_precision_score(y, q), rel=1e-12)
    assert roc_auc(y, q) == pytest.approx(roc_auc_score(y, q), rel=1e-12)


def test_2d_integer_labels_and_edges():
    y, q = np.array([[0, 1], [1, 0]]), np.array([[0.1, 0.9], [0.4, 0.6]])
    assert pr_auc(y, q) == pytest.approx(average_precision_score(y.ravel(), q.ravel()))
    assert pr_auc(np.zeros(3), np.ones(3)) == 0.0
    with pytest.raises(ValueError):
        pr_auc(np.array([0, 1]), np.array([0.5, np.nan]))


def test_top_area_capture():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 1, 0, 0])
    assert top_area_capture(y, np.linspace(1, 0, 10), 0.2) == pytest.approx(2 / 3)
    assert top_area_capture(y, np.linspace(1, 0, 10), [0.2, 0.5, 0.8]) == pytest.approx([2 / 3, 2 / 3, 1])
    assert top_area_capture(y, np.ones(10), 0.2) == pytest.approx(0.2)    # no information = the area share
