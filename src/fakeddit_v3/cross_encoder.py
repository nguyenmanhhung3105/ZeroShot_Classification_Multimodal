"""Label-free image-to-image alignment and score controls for isolated cross-encoder trials."""

import numpy as np

from .encoding import unit


def fit_alignment(source_images, target_images, *, random_control=False, seed=433):
    a, b = np.asarray(source_images, dtype=float), np.asarray(target_images, dtype=float)
    if (
        a.ndim != 2
        or b.ndim != 2
        or len(a) != len(b)
        or len(a) < 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Aligned finite training-image pairs required; labels are not accepted")
    ma, mb = a.mean(0), b.mean(0)
    cross = (a - ma).T @ (b - mb)
    if random_control:
        cross = np.random.default_rng(seed).normal(size=cross.shape)
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return dict(matrix=u @ vt, source_mean=ma, target_mean=mb)


def align_images(model, images):
    x = np.asarray(images, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(model["source_mean"]) or not np.isfinite(x).all():
        raise ValueError("Source image feature dimension mismatch")
    return unit((x - model["source_mean"]) @ model["matrix"] + model["target_mean"])


def fit_score_stats(unlabeled_train_scores):
    x = np.asarray(unlabeled_train_scores, dtype=float)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] not in {2, 6} or not np.isfinite(x).all():
        raise ValueError("Finite unlabeled training scores required")
    return dict(mean=x.mean(0), scale=np.maximum(x.std(0), 1e-6))


def score_transform(scores, stats, mode):
    z = np.asarray(scores, dtype=float)
    if z.ndim != 2 or z.shape[1:] != stats["mean"].shape or not np.isfinite(z).all():
        raise ValueError("Score/statistics mismatch")
    if mode == "raw":
        return z.copy()
    if mode == "mean":
        return z - stats["mean"]
    if mode == "standardize":
        return (z - stats["mean"]) / stats["scale"]
    raise ValueError("Unknown score transformation")
