"""Losses, called as loss(y_true, y_pred) with y_pred as probabilities (not logits)."""

import torch

_EPSILON = 1e-7


def _bce_elementwise(y_true, y_pred):
    y_pred = y_pred.clamp(_EPSILON, 1.0 - _EPSILON)
    return -(y_true * torch.log(y_pred) + (1.0 - y_true) * torch.log(1.0 - y_pred))


def weighted_bce(pos_weight, ignore_negative=False):
    """BCE with positives weighted by pos_weight.

    ignore_negative: labels < 0 (region_mask.IGNORE) get zero weight; the mean is over the rest."""
    def loss(y_true, y_pred):
        y_true = y_true.float()
        if ignore_negative:
            valid = (y_true >= 0).float()
            y_true = y_true.clamp(min=0.0)
        weights = y_true * pos_weight + (1.0 - y_true)
        elementwise = _bce_elementwise(y_true, y_pred) * weights
        if ignore_negative:
            return (elementwise * valid).sum() / valid.sum().clamp(min=1.0)
        return elementwise.mean()
    return loss


def deflate_probs(y_pred, pos_weight):
    """Map a weighted-BCE optimum q = wp/(wp+1-p) back to the calibrated p."""
    return y_pred / (pos_weight - (pos_weight - 1.0) * y_pred)


# Predictions from these losses must be deflated before summing.
POS_WEIGHT_LOSSES = frozenset({'weighted_binary_crossentropy'})


def get_loss(loss_name, pos_weight=9.0, ignore_negative=False):
    """Loss function by config name; only 'weighted_binary_crossentropy' is supported."""
    if loss_name != 'weighted_binary_crossentropy':
        raise ValueError(f"Could not interpret loss name: {loss_name}. "
                         "Current options: ['weighted_binary_crossentropy']")
    return weighted_bce(pos_weight, ignore_negative=ignore_negative)
