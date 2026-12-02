"""Inductive label propagation on frozen training features, inspired by ZLaP."""

import hashlib

import numpy as np
from scipy import sparse


def _vectors(value):
    x = np.asarray(value, dtype=np.float64)
    if (
        x.ndim != 2
        or not len(x)
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Finite unit feature vectors required")
    return x


def _neighbors(reference, query, k, exclude_self=False):
    scores = query @ reference.T
    if exclude_self:
        np.fill_diagonal(scores, -np.inf)
    k = min(k, len(reference) - int(exclude_self))
    if k < 1:
        raise ValueError("Insufficient graph neighbors")
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return indices, np.maximum(np.take_along_axis(scores, indices, axis=1), 0)


def _class_neighbors(scores, count, classes, k):
    values = np.asarray(scores, dtype=float)
    if values.shape != (count, classes) or not np.isfinite(values).all():
        raise ValueError("Aligned finite class affinities required; not ground-truth labels")
    indices = np.argsort(-values, axis=1, kind="stable")[:, : min(k, classes)]
    return indices, np.maximum(np.take_along_axis(values, indices, axis=1), 0)


def fit_graph(unlabeled_train, anchors, *, k=5, gamma=5.0, alpha=0.3, class_affinities=None):
    x, a = _vectors(unlabeled_train), _vectors(anchors)
    if (
        (class_affinities is None and x.shape[1] != a.shape[1])
        or len(a) not in {2, 6}
        or not 0 < alpha < 1
        or gamma <= 0
    ):
        raise ValueError("Valid2/6-class graph configuration required")
    nn, sim = _neighbors(x, x, k, exclude_self=True)
    affinities = x @ a.T if class_affinities is None else class_affinities
    ac, acs = _class_neighbors(affinities, len(x), len(a), k)
    count = len(a)
    n = len(x)
    rr = np.repeat(np.arange(n) + count, nn.shape[1])
    cr = np.repeat(np.arange(n) + count, ac.shape[1])
    graph = sparse.csr_matrix(
        (np.r_[sim.ravel(), (acs**gamma).ravel()], (np.r_[rr, cr], np.r_[(nn + count).ravel(), ac.ravel()])),
        shape=(n + count, n + count),
    )
    graph = graph + graph.T
    degree = np.asarray(graph.sum(1)).ravel()
    inv = 1 / np.sqrt(np.where(degree > 0, degree, 1))
    norm = sparse.diags(inv) @ graph @ sparse.diags(inv)
    initial = np.zeros((n + count, count))
    initial[:count] = np.eye(count)
    values = initial.copy()
    for _iteration in range(200):
        updated = initial + alpha * (norm @ values)
        difference = np.max(np.abs(updated - values))
        values = updated
        if difference < 1e-10:
            break
    else:
        raise ValueError("Graph fixed point did not converge")
    residual = np.max(np.abs(values - alpha * (norm @ values) - initial))
    return dict(
        train=x,
        anchors=a,
        values=values,
        k=np.array(k),
        gamma=np.array(gamma),
        alpha=np.array(alpha),
        iterations=np.array(_iteration + 1),
        residual=np.array(residual),
        inverse_sqrt_degree=inv,
        external_class_affinities=np.array(class_affinities is not None),
    )


def predict_graph(model, query, *, class_affinities=None):
    q = _vectors(query)
    if q.shape[1] != model["train"].shape[1]:
        raise ValueError("Query graph dimension mismatch")
    count = len(model["anchors"])
    nn, s = _neighbors(model["train"], q, int(model["k"]))
    external = bool(model.get("external_class_affinities", False))
    if external != (class_affinities is not None):
        raise ValueError("Graph class-affinity policy mismatch")
    affinities = class_affinities if external else q @ model["anchors"].T
    an, ass = _class_neighbors(affinities, len(q), count, int(model["k"]))
    indices = np.concatenate([nn + count, an], 1)
    weights = np.concatenate([s, ass ** float(model["gamma"])], 1)
    # Dual inductive query RHS, matching the reference's unnormalized query-edge rule.
    # Each query is independent; no dev/test query is inserted into the train graph.
    return np.sum(weights[:, :, None] * model["values"][indices], axis=1)


def pack_graph(model):
    """Keep shared training features in their cache rather than copying them per classifier."""
    return {
        **{k: v for k, v in model.items() if k != "train"},
        "train_feature_sha256": np.array(
            hashlib.sha256(np.asarray(model["train"], dtype=np.float64).tobytes()).hexdigest()
        ),
    }


def restore_graph(state, training_features):
    x = _vectors(training_features)
    if hashlib.sha256(x.tobytes()).hexdigest() != str(state["train_feature_sha256"]):
        raise ValueError("Shared graph feature fingerprint mismatch")
    return {**dict(state), "train": x}
