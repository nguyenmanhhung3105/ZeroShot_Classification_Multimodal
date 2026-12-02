"""Replayable research heads on frozen paired features; no evaluation labels in predict."""

import warnings

import numpy as np


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    shifted = x - x.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


def hierarchical_scores(binary_logit, subtype_logits):
    """P(True)=1-P(Fake); P(class c)=P(Fake)P(c|Fake), c=1..5.

    Log probabilities are model scores, not calibrated confidence. Binary
    supervision is derived from six-way train labels, never mismatch labels.
    """
    b, subtype = np.asarray(binary_logit), np.asarray(subtype_logits)
    if (
        b.ndim != 1
        or subtype.shape != (len(b), 5)
        or not np.isfinite(b).all()
        or not np.isfinite(subtype).all()
    ):
        raise ValueError("Finite aligned binary and five-subtype scores required")
    return np.column_stack([-np.logaddexp(0, b), -np.logaddexp(0, -b)[:, None] + log_softmax(subtype)])


def fit_affine(x, y, c, *, binary_balance=False):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator = LogisticRegression(
            C=c, solver="lbfgs", max_iter=2000, tol=1e-6, class_weight="balanced" if binary_balance else None
        ).fit(x, y)
    if any(issubclass(r.category, ConvergenceWarning) for r in records):
        raise ValueError("Head failed to converge")
    return dict(
        weight=estimator.coef_.copy(), bias=estimator.intercept_.copy(), classes=estimator.classes_.copy()
    )


def fit_hierarchy(x, y, c, *, binary_balance=False):
    y = np.asarray(y)
    if set(y.tolist()) != set(range(6)):
        raise ValueError("All six support classes required")
    binary = fit_affine(x, (y > 0).astype(int), c, binary_balance=binary_balance)
    subtype = fit_affine(x[y > 0], y[y > 0], c)
    return {
        **{f"binary_{k}": v for k, v in binary.items()},
        **{f"subtype_{k}": v for k, v in subtype.items()},
    }


def predict_affine(model, x):
    return np.asarray(x) @ model["weight"].T + model["bias"]


def predict_hierarchy(model, x):
    if not np.array_equal(model["binary_classes"], [0, 1]) or not np.array_equal(
        model["subtype_classes"], [1, 2, 3, 4, 5]
    ):
        raise ValueError("Hierarchy class mapping mismatch")
    b = (np.asarray(x) @ model["binary_weight"].T + model["binary_bias"]).ravel()
    subtype = np.asarray(x) @ model["subtype_weight"].T + model["subtype_bias"]
    return hierarchical_scores(b, subtype)


def squared_distances(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)


def fit_rbf(x, y, gamma, ridge):
    if gamma <= 0 or ridge <= 0 or set(np.asarray(y).tolist()) != set(range(6)):
        raise ValueError("Six support classes and positive kernel hyperparameters required")
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero kernel feature")
    x = x / norms
    kernel = np.exp(-gamma * squared_distances(x, x))
    coef = np.linalg.solve(kernel + ridge * np.eye(len(x)), np.eye(6)[y] - 1 / 6)
    return dict(support_features=x, coef=coef, gamma=np.asarray(gamma), ridge=np.asarray(ridge))


def predict_rbf(model, x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Zero kernel query")
    return (
        np.exp(-float(model["gamma"]) * squared_distances(x / norm, model["support_features"]))
        @ model["coef"]
    )


def margin_kernel(a, b, kind, gamma=1.0, degree=2):
    if kind == "linear":
        return a @ b.T
    if kind == "poly":
        return (1 + gamma * (a @ b.T)) ** degree
    if kind == "rbf":
        return np.exp(-gamma * squared_distances(a, b))
    raise ValueError("Unknown margin kernel")


def class_anchors(v, t, labels):
    labels = np.asarray(labels)
    if set(labels.tolist()) != set(range(6)):
        raise ValueError("Six support classes required for anchors")
    arrays = []
    for features in [v, t]:
        means = np.array([np.asarray(features)[labels == c].mean(0) for c in range(6)])
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Zero class anchor")
        arrays.append(means / norms)
    return dict(image_anchors=arrays[0], title_anchors=arrays[1])


def anchor_features(v, t, anchors, interaction=True):
    # Class-evidence distributions, never probabilities of factual truth.
    a, b = [
        np.exp(log_softmax(10 * np.asarray(x) @ anchors[k].T))
        for x, k in [(v, "image_anchors"), (t, "title_anchors")]
    ]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    if not interaction:
        return np.concatenate([a, b], 1) / np.sqrt(2)
    relation = np.concatenate([np.abs(a - b), np.einsum("ni,nj->nij", a, b).reshape(len(a), 36)], 1)
    relation = relation / np.linalg.norm(relation, axis=1, keepdims=True)
    return np.concatenate([a, b, relation], 1) / np.sqrt(3)


def crossfit_anchor_features(v, t, labels, folds, interaction=True):
    folds = np.asarray(folds)
    if len(folds) != len(v) or len(set(folds.tolist())) < 2:
        raise ValueError("At least two explicit support folds required")
    result = np.zeros((len(v), 54 if interaction else 12))
    for fold in sorted(set(folds.tolist())):
        held = folds == fold
        anchors = class_anchors(np.asarray(v)[~held], np.asarray(t)[~held], np.asarray(labels)[~held])
        result[held] = anchor_features(np.asarray(v)[held], np.asarray(t)[held], anchors, interaction)
    return result


def fit_margin(x, y, c, kind, *, gamma=1.0, degree=2):
    """Six OvR maximum-margin heads; retain signed coefficients without pickle."""
    from sklearn.svm import SVC

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    if set(y.tolist()) != set(range(6)) or c <= 0 or gamma <= 0 or degree not in {2, 3}:
        raise ValueError("Six support classes and valid margin hyperparameters required")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero margin support")
    x = x / norms
    gram = margin_kernel(x, x, kind, gamma, degree)
    coef, bias = np.zeros((len(x), 6)), np.zeros(6)
    for label in range(6):
        estimator = SVC(C=c, kernel="precomputed", tol=1e-6).fit(gram, y == label)
        if estimator.fit_status_ != 0:
            raise ValueError("Margin solver failed")
        coef[estimator.support_, label] = estimator.dual_coef_[0]
        bias[label] = estimator.intercept_[0]
        np.testing.assert_allclose(
            gram @ coef[:, label] + bias[label], estimator.decision_function(gram), atol=1e-8
        )
    return dict(
        support_features=x,
        coef=coef,
        bias=bias,
        kind=np.asarray(kind),
        gamma=np.asarray(gamma),
        degree=np.asarray(degree),
    )


def predict_margin(model, x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Zero margin query")
    return (
        margin_kernel(
            x / norm,
            model["support_features"],
            str(model["kind"]),
            float(model["gamma"]),
            int(model["degree"]),
        )
        @ model["coef"]
        + model["bias"]
    )
