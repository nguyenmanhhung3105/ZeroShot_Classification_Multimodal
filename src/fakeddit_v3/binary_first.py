"""Support-only binary decisions and explicit hard/soft True-vs-five-Fake hierarchy."""

import numpy as np

from .adaptation import probe_features
from .block_heads import fit_prompt_prior, fit_shared_covariance, support_scaling
from .common import digest
from .head_trials import hierarchical_scores, predict_affine


def group_folds(labels, groups, seed, count=4):
    assignment = {}
    y = np.asarray(labels)
    for label in np.unique(y):
        keys = sorted(
            set(g for g, c in zip(groups, y, strict=True) if c == label),
            key=lambda g: digest(["residual-oof", seed, g]),
        )
        if len(keys) < count:
            raise ValueError("Insufficient independent support groups per class")
        for i, g in enumerate(keys):
            if g in assignment:
                raise ValueError("Conflicting labels within a support group")
            assignment[g] = i % count
    return np.array([assignment[g] for g in groups])


def fit_stage(
    v,
    t,
    labels,
    c,
    image,
    title,
    *,
    balance=False,
    covariance_shrinkage=0.7,
    covariance_weight=0.1,
    prior_strength=30,
    relation_multiplier=1.0,
    support_prior_mix=0.0,
):
    """Same90/10 prior/covariance head; optionally balance loss AND within-class covariance."""
    y = np.asarray(labels)
    if (
        not np.isfinite(
            [covariance_shrinkage, covariance_weight, prior_strength, relation_multiplier, support_prior_mix]
        ).all()
        or not 0 < covariance_shrinkage <= 1
        or not 0 <= covariance_weight <= 1
        or prior_strength < 0
        or relation_multiplier <= 0
        or not 0 <= support_prior_mix <= 1
    ):
        raise ValueError("Valid support-only regularization parameters required")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) not in {2, 5, 6} or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Contiguous two/five/six support classes required")
    uneven = balance and len(set(counts.tolist())) > 1
    weights = 1 / counts[y] if uneven else None
    first, _ = fit_prompt_prior(
        v,
        t,
        y,
        c,
        prior_strength,
        image,
        title,
        sample_weight=weights,
        relation_multiplier=relation_multiplier,
        support_prior_mix=support_prior_mix,
    )
    x = probe_features(v, t, "vtr_raw")
    if uneven:
        if counts.min() < 2:
            raise ValueError("Class-balanced covariance requires two samples per class")
        scaling = support_scaling(v, t, "block_rms_relation_half")
        a = (x - scaling["mean"]) / scaling["scale"]
        means = np.stack([a[y == k].mean(0) for k in classes])
        residual = (a - means[y]) / np.sqrt(len(classes) * (counts[y] - 1))[:, None]
        spherical = covariance_shrinkage * max(float(np.sum(residual**2) / x.shape[1]), 1e-12)
        residual_weight = 1 - covariance_shrinkage
        solve = np.linalg.solve(
            spherical * np.eye(len(y)) + residual_weight * residual @ residual.T, residual @ means.T
        )
        w = (means - residual_weight * (residual.T @ solve).T) / spherical
        bias = -0.5 * np.sum(means * w, axis=1)
        w = w / scaling["scale"]
        second = dict(weight=w, bias=bias - w @ scaling["mean"], classes=classes)
    else:
        second = fit_shared_covariance(v, t, y, covariance_shrinkage, "block_rms_relation_half")
    ratio = predict_affine(first, x).std(1).mean() / max(float(predict_affine(second, x).std(1).mean()), 1e-6)
    return dict(
        weight=(1 - covariance_weight) * first["weight"] + covariance_weight * ratio * second["weight"],
        bias=(1 - covariance_weight) * first["bias"] + covariance_weight * ratio * second["bias"],
        classes=classes,
    )


def oof_stage(v, t, y, groups, seed, c, image, title, *, balance=False):
    folds = group_folds(y, groups, seed)
    scores = np.empty((len(y), len(np.unique(y))))
    for fold in np.unique(folds):
        held = folds == fold
        model = fit_stage(v[~held], t[~held], y[~held], c, image, title, balance=balance)
        scores[held] = predict_affine(model, probe_features(v[held], t[held], "vtr_raw"))
    return scores, folds


def weighted_binary_f1(labels, predicted, weights):
    y, p, w = np.asarray(labels), np.asarray(predicted), np.asarray(weights)
    confusion = np.zeros((2, 2))
    np.add.at(confusion, (y, p), w)
    tp = np.diag(confusion)
    return float(np.mean(2 * tp / np.maximum(confusion.sum(0) + confusion.sum(1), 1e-15)))


def fit_threshold(oof_logits, labels, *, target_prior=(1 / 6, 5 / 6)):
    """Fit decision policy from support OOF only; not confidence calibration."""
    z, y, prior = (
        np.asarray(oof_logits, dtype=float),
        np.asarray(labels),
        np.asarray(target_prior, dtype=float),
    )
    if (
        z.shape != (len(y), 2)
        or y.dtype.kind not in "iu"
        or not np.isfinite(z).all()
        or set(y.tolist()) != {0, 1}
        or prior.shape != (2,)
        or (prior <= 0).any()
        or not np.isclose(prior.sum(), 1)
    ):
        raise ValueError("Binary support OOF scores and explicit positive target prior required")
    weights = prior[y] / np.bincount(y, minlength=2)[y]
    margin = z[:, 1] - z[:, 0]
    unique = np.unique(margin)
    candidates = np.unique(np.r_[0.0, unique[0] - 1, unique[-1] + 1, (unique[1:] + unique[:-1]) / 2])
    value = [
        (weighted_binary_f1(y, (margin > threshold).astype(int), weights), float(threshold))
        for threshold in candidates
    ]
    objective, threshold = max(value, key=lambda r: (r[0], -abs(r[1]), -r[1]))
    return dict(
        threshold=threshold,
        target_prior=prior.tolist(),
        support_oof_macro_f1=objective,
        source="support_group_oof_only",
        candidate_count=len(candidates),
        calibration_status="not_fitted",
    )


def decision_logits(raw_logits, threshold):
    z = np.asarray(raw_logits, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all() or not np.isfinite(threshold):
        raise ValueError("Finite binary logits/threshold required")
    return z + np.array([threshold / 2, -threshold / 2])


def two_stage(root_logits, subtype_logits, threshold=0.0):
    root = decision_logits(root_logits, threshold)
    child = np.asarray(subtype_logits, dtype=float)
    if child.shape != (len(root), 5) or not np.isfinite(child).all():
        raise ValueError("Five aligned subtype logits required")
    binary = root.argmax(1)
    hard = np.where(binary == 0, 0, child.argmax(1) + 1)
    soft = hierarchical_scores(root[:, 1] - root[:, 0], child)
    return dict(
        binary_logits=root,
        binary_pred=binary,
        subtype_logits=child,
        hard_pred=hard,
        joint_log_probabilities=soft,
        soft_pred=soft.argmax(1),
        decision_rule="hard_binary_route; soft_argmax_is_a_separate_control",
    )


def route_error_breakdown(labels, binary_pred, subtype_pred):
    y, b, c = np.asarray(labels), np.asarray(binary_pred), np.asarray(subtype_pred)
    return dict(
        fake_routed_real=int(((y > 0) & (b == 0)).sum()),
        real_routed_fake=int(((y == 0) & (b == 1)).sum()),
        subtype_wrong_after_correct_fake_route=int(((y > 0) & (b == 1) & (c != y)).sum()),
        fake_routed_real_by_class=[int(((y == k) & (b == 0)).sum()) for k in range(1, 6)],
    )


def fit_prior_offset(unlabeled_logits, target_prior=(1 / 6, 5 / 6)):
    """Match an explicit benchmark-design prior on unlabeled TRAIN scores, not query labels."""
    from scipy.special import expit

    z = np.asarray(unlabeled_logits, dtype=float)
    p = np.asarray(target_prior, dtype=float)
    if (
        z.ndim != 2
        or z.shape[1] != 2
        or not np.isfinite(z).all()
        or p.shape != (2,)
        or not np.isclose(p.sum(), 1)
        or (p <= 0).any()
    ):
        raise ValueError("Finite binary train scores and explicit positive target prior required")
    margin = z[:, 1] - z[:, 0]
    lo, hi = -100.0, 100.0
    for _ in range(100):
        middle = (lo + hi) / 2
        if expit(margin + middle).mean() < p[1]:
            lo = middle
        else:
            hi = middle
    return (lo + hi) / 2
