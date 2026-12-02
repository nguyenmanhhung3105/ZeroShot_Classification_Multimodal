"""Positive support-consistency weights, not automatic label correction."""

import numpy as np
from scipy.special import softmax

from .adaptation import probe_features
from .block_heads import fit_prompt_prior, fit_shared_covariance
from .head_trials import predict_affine
from .pair_structure import fit_pair_head


def oof_predictions(v, t, y, folds, image, title, c):
    y, folds = np.asarray(y), np.asarray(folds)
    if y.shape != (len(v),) or folds.shape != y.shape or len(np.unique(folds)) < 2:
        raise ValueError("Aligned explicit support folds required")
    scores = np.empty((len(v), len(np.unique(y))))
    for fold in np.unique(folds):
        held = folds == fold
        model = fit_pair_head(v[~held], t[~held], y[~held], c, image, title, method="raw")
        scores[held] = predict_affine(model, probe_features(v[held], t[held], "vtr_raw"))
    return scores


def consistency_weights(oof, y, floor, *, shuffle_seed=None):
    y, z = np.asarray(y), np.asarray(oof)
    if z.ndim != 2 or z.shape[0] != len(y) or not 0 < floor <= 1 or not np.isfinite(z).all():
        raise ValueError("Finite OOF logits and positive floor required")
    p = softmax(z, axis=1)[np.arange(len(y)), y]
    weight = floor + (1 - floor) * p
    rng = np.random.default_rng(shuffle_seed)
    for label in np.unique(y):
        keep = y == label
        weight[keep] /= weight[keep].mean()
        if shuffle_seed is not None:
            weight[keep] = rng.permutation(weight[keep])
    return weight


def fit_consistent(v, t, y, c, image, title, weights):
    model, _ = fit_prompt_prior(v, t, y, c, 30, image, title, sample_weight=weights)
    b = fit_shared_covariance(v, t, y, 0.7, "block_rms_relation_half")
    x = probe_features(v, t, "vtr_raw")
    scale = predict_affine(model, x).std(1).mean() / max(float(predict_affine(b, x).std(1).mean()), 1e-6)
    return dict(
        weight=0.9 * model["weight"] + 0.1 * scale * b["weight"],
        bias=0.9 * model["bias"] + 0.1 * scale * b["bias"],
        classes=model["classes"],
    )
