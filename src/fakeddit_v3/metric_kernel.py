"""Support-only shrinkage Mahalanobis angular kernels; no query-label or batch dependence."""

import numpy as np

from .adaptation import probe_features
from .block_heads import support_scaling


def fit_reference(v, t, labels, *, balance=False):
    x = probe_features(v, t, "vtr_raw")
    y = np.asarray(labels)
    classes, counts = np.unique(y, return_counts=True)
    if (
        len(classes) not in {2, 6}
        or not np.array_equal(classes, np.arange(len(classes)))
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or counts.min() < 2
    ):
        raise ValueError("Aligned labeled support with two/six classes and two examples each required")
    scaling = support_scaling(v, t, "block_rms_relation_half")
    x = (x - scaling["mean"]) / scaling["scale"]
    return dict(
        reference=x,
        labels=y.copy(),
        classes=classes,
        mean=scaling["mean"],
        scale=scaling["scale"],
        balance=np.array(balance),
    )


def metric_state(reference, shrinkage):
    if not np.isfinite(shrinkage) or not 0 < shrinkage <= 1:
        raise ValueError("Positive shrinkage up to one required")
    x = reference["reference"]
    y = reference["labels"]
    classes = reference["classes"]
    means = np.stack([x[y == c].mean(0) for c in classes])
    counts = np.bincount(y)
    residual = x - means[y]
    if bool(reference["balance"]) and len(set(counts.tolist())) > 1:
        residual /= np.sqrt(len(classes) * (counts[y] - 1))[:, None]
    else:
        residual /= np.sqrt(len(x) - len(classes))
    tau = max(float(np.sum(residual**2) / x.shape[1]), 1e-12)
    eta = 1 - shrinkage
    solve = (
        np.linalg.solve(shrinkage * tau * np.eye(len(x)) + eta * (residual @ residual.T), residual)
        if eta
        else np.zeros_like(residual)
    )
    return dict(residual=residual, solve=solve, eta=eta)


def _apply(x, state):
    return x - state["eta"] * (x @ state["residual"].T) @ state["solve"]


def angular_kernel(reference, state, query, gamma):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Positive gamma required")
    x = reference["reference"]
    q = np.asarray(query, dtype=float)
    if q.ndim != 2 or q.shape[1] != x.shape[1] or not np.isfinite(q).all():
        raise ValueError("Finite aligned query features required")
    gx = _apply(x, state)
    gq = _apply(q, state)
    xn = np.sum(x * gx, axis=1)
    qn = np.sum(q * gq, axis=1)
    if (xn <= 1e-12).any() or (qn <= 1e-12).any():
        raise ValueError("Degenerate support/query metric norm")
    similarity = (q @ gx.T) / np.sqrt(qn[:, None] * xn[None, :])
    if np.max(np.abs(similarity)) > 1 + 1e-6:
        raise FloatingPointError("Invalid metric cosine")
    return np.exp(-gamma * (1 - np.clip(similarity, -1, 1)))


def fit_margin(gram, labels, c):
    from sklearn.svm import SVC

    y = np.asarray(labels)
    count = len(np.unique(y))
    if gram.shape != (len(y), len(y)) or not np.isfinite(gram).all() or c <= 0:
        raise ValueError("Finite support Gram matrix and positive C required")
    coef = np.zeros((len(y), count))
    bias = np.zeros(count)
    for label in range(count):
        model = SVC(C=c, kernel="precomputed", class_weight="balanced", tol=1e-6).fit(gram, y == label)
        if model.fit_status_ != 0:
            raise ValueError("Metric margin fit failed")
        coef[model.support_, label] = model.dual_coef_[0]
        bias[label] = model.intercept_[0]
        np.testing.assert_allclose(
            gram @ coef[:, label] + bias[label], model.decision_function(gram), atol=1e-8
        )
    return dict(coef=coef, bias=bias)


def predict(reference, model, v, t):
    raw = probe_features(v, t, "vtr_raw")
    q = (raw - reference["mean"]) / reference["scale"]
    state = metric_state(reference, float(model["shrinkage"]))
    kernel = angular_kernel(reference, state, q, float(model["gamma"]))
    return kernel @ model["coef"] + model["bias"]
