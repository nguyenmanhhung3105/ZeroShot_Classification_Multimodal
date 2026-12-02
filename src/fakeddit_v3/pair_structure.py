"""Descriptor-pair evidence and fixed-width bilinear interactions, not verified reasoning."""

import numpy as np
from scipy.special import logsumexp

from .adaptation import probe_features
from .block_heads import fit_prompt_prior, fit_shared_covariance
from .head_trials import predict_affine


def rotate(x, seed):
    """Seeded sign/permutation + normalized Walsh-Hadamard, no learned/query statistics."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 1 or x.shape[1] & (x.shape[1] - 1) or not np.isfinite(x).all():
        raise ValueError("Finite power-of-two feature width required")
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    result = x[:, rng.permutation(d)] * rng.choice([-1.0, 1.0], size=d)
    size = 1
    while size < d:
        block = result.reshape(len(x), -1, 2 * size)
        left, right = block[:, :, :size].copy(), block[:, :, size:].copy()
        block[:, :, :size], block[:, :, size:] = left + right, left - right
        size *= 2
    return result / np.sqrt(d)


def pair_features(v, t, method, seed):
    raw = probe_features(v, t, "vtr_raw")
    if method == "raw":
        return raw
    a, b = rotate(v, seed), rotate(t, seed)
    d = v.shape[1]
    product = a * b
    if method == "hybrid":
        product = (product + raw[:, 3 * d : 4 * d]) / 2
    elif method == "unimodal_square_control":
        product = (a * a + b * b) / 2
    elif method != "rotated":
        raise ValueError("Unknown pair feature map")
    raw[:, 3 * d : 4 * d] = product
    return raw


def subtype_scores(v, t, image, title, *, method, task, beta=30, image_weight=0.75):
    """Pool evidence for the same descriptor pair; no support/query-label adaptation."""
    probe_features(v, t, "vtr_raw")
    image, title = np.asarray(image, dtype=float), np.asarray(title, dtype=float)
    if (
        image.ndim != 3
        or image.shape != title.shape
        or image.shape[0] != 6
        or image.shape[2] != v.shape[1]
        or beta <= 0
        or not 0 <= image_weight <= 1
        or task not in {"2way", "6way"}
        or any(
            not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-5)
            for x in (image, title)
        )
    ):
        raise ValueError("Aligned six-class unit descriptors and task required")
    a = np.einsum("nd,cpd->ncp", v, image)
    b = np.einsum("nd,cpd->ncp", t, title)
    if method == "shuffled_subtype_control":
        b = np.roll(b, 1, axis=-1)
    elif method not in {"matched_subtype", "independent_subtypes"}:
        raise ValueError("Unknown descriptor-pair scorer")
    groups = [list(range(6))] if task == "6way" else [[0], list(range(1, 6))]
    outputs = []
    for group in groups:
        aa, bb = a[:, group], b[:, group]
        if task == "2way":
            aa, bb = aa.reshape(len(v), 1, -1), bb.reshape(len(v), 1, -1)

        def pool(x):
            return (logsumexp(beta * x, axis=-1) - np.log(x.shape[-1])) / beta

        if method == "independent_subtypes":
            value = image_weight * pool(aa) + (1 - image_weight) * pool(bb)
        else:
            value = pool(image_weight * aa + (1 - image_weight) * bb)
        outputs.append(value)
    return np.concatenate(outputs, axis=1)


def fit_pair_head(v, t, y, c, image, title, *, method, seed=433):
    x = pair_features(v, t, method, seed)
    a, _ = fit_prompt_prior(v, t, y, c, 30, image, title, features=x)
    b = fit_shared_covariance(v, t, y, 0.7, "block_rms_relation_half", features=x)
    scale = predict_affine(a, x).std(1).mean() / max(float(predict_affine(b, x).std(1).mean()), 1e-6)
    return dict(
        weight=0.9 * a["weight"] + 0.1 * scale * b["weight"],
        bias=0.9 * a["bias"] + 0.1 * scale * b["bias"],
        classes=a["classes"],
        feature_map=np.asarray(method),
        rotation_seed=np.asarray(seed),
    )


def predict_pair_head(model, v, t):
    x = pair_features(v, t, str(model["feature_map"]), int(model["rotation_seed"]))
    d = v.shape[1]
    branches = np.stack(
        [
            x[:, p] @ model["weight"][:, p].T + model["bias"] / 3
            for p in [slice(0, d), slice(d, 2 * d), slice(2 * d, None)]
        ],
        axis=1,
    )
    z = predict_affine(model, x)
    np.testing.assert_allclose(branches.sum(1), z, atol=1e-8)
    return dict(logits=z, branches=branches)


def projected_pair_scores(
    v, t, image, title, *, relation_weight=0.1, image_weight=0.75, mode="class_conditioned"
):
    """Class-conditioned residual cosine on actual paired embeddings; no learned parameters.

    Remove each class-description direction from the corresponding modality, then
    compare the remaining vectors. This is a geometric hypothesis, not verified
    entailment, and no class is assigned a fixed match/mismatch preference.
    """
    v, t, image, title = [np.asarray(a, dtype=np.float64) for a in (v, t, image, title)]
    if (
        v.ndim != 2
        or v.shape != t.shape
        or not len(v)
        or image.ndim != 2
        or image.shape != title.shape
        or image.shape[0] not in {2, 6}
        or image.shape[1] != v.shape[1]
        or any(
            not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
            for a in [v, t, image, title]
        )
        or not np.isfinite([relation_weight, image_weight]).all()
        or not 0 <= relation_weight <= 1
        or not 0 <= image_weight <= 1
        or mode not in {"class_conditioned", "shared_cosine_control", "permuted_classes_control"}
    ):
        raise ValueError("Aligned finite unit features/anchors and explicit zero-shot policy required")
    si, st = v @ image.T, t @ title.T
    vv, tt = np.sum(v * v, axis=1, keepdims=True), np.sum(t * t, axis=1, keepdims=True)
    aa, bb = np.sum(image * image, axis=1), np.sum(title * title, axis=1)
    cv, ct = si / aa, st / bb
    dot = np.sum(v * t, axis=1, keepdims=True)
    cosine = dot / np.sqrt(vv * tt)
    numerator = dot - cv * (t @ image.T) - ct * (v @ title.T) + cv * ct * np.sum(image * title, axis=1)
    norm_v = np.maximum(vv - cv * cv * aa, 0)
    norm_t = np.maximum(tt - ct * ct * bb, 0)
    denominator = np.sqrt(norm_v * norm_t)
    valid = (norm_v > 1e-10) & (norm_t > 1e-10)
    residual = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid)
    residual = np.clip(residual, -1, 1)
    relation = np.where(valid, residual - cosine, 0.0)
    if mode == "shared_cosine_control":
        relation = np.broadcast_to(cosine, relation.shape).copy()
        valid = np.ones_like(valid)
    elif mode == "permuted_classes_control":
        relation, valid = [np.roll(a, 1, axis=1) for a in [relation, valid]]
    contributions = np.stack([image_weight * si, (1 - image_weight) * st, relation_weight * relation], axis=1)
    return dict(
        scores=contributions.sum(1),
        contributions=contributions,
        relation=relation,
        valid=valid,
        original_cosine=cosine[:, 0],
    )
