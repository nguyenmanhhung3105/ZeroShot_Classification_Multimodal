"""Prompt-only readouts and taxonomy-structured risk, without a second backbone."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .adaptation import probe_features
from .block_heads import support_scaling
from .head_trials import predict_affine


def ridge_readout(x, y, ridge):
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    classes = np.unique(y)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.array_equal(classes, np.arange(len(classes)))
        or ridge <= 0
    ):
        raise ValueError("Aligned prompt classes and positive ridge required")
    k = len(classes)
    weights = 1 / np.bincount(y, minlength=k)[y]
    weights /= weights.sum()
    mean = weights @ x
    target = np.eye(k)[y]
    target_mean = weights @ target
    a = (x - mean) * np.sqrt(weights[:, None])
    b = (target - target_mean) * np.sqrt(weights[:, None])
    coef = a.T @ np.linalg.solve(a @ a.T + ridge * np.eye(len(x)), b)
    return dict(weight=coef.T, bias=target_mean - mean @ coef, classes=classes)


def cv_readout(x, y, ridges):
    y = np.asarray(y)
    losses = []
    for ridge in ridges:
        error = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            model = ridge_readout(x[keep], y[keep], ridge)
            error.append(
                float(np.mean((predict_affine(model, x[[i]])[0] - np.eye(len(model["classes"]))[y[i]]) ** 2))
            )
        by_class = [np.mean(np.asarray(error)[y == c]) for c in np.unique(y)]
        losses.append(dict(ridge=ridge, mse=float(np.mean(by_class))))
    chosen = min(losses, key=lambda r: (r["mse"], -r["ridge"]))["ridge"]
    return ridge_readout(x, y, chosen), dict(
        chosen_ridge=chosen, leave_one_description_out=losses, uses_dataset_labels=False
    )


def mixture_logits(z):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError("Finite real + fake-expert logits required")
    return np.column_stack([z[:, 0], logsumexp(z[:, 1:], axis=1) - np.log(z.shape[1] - 1)])


def risk_objective(theta, x, y, prior, penalty, *, task, auxiliary=0, fine_labels=None):
    width, k = prior.shape
    delta = theta[: width * k].reshape(width, k)
    bias = theta[width * k :]
    z = x @ (prior + delta) + bias
    grouped = mixture_logits(z)
    logp2 = grouped - logsumexp(grouped, axis=1, keepdims=True)
    y2 = (y > 0).astype(int) if task == "6way" else y
    p2 = np.exp(logp2)
    if task == "6way":
        logp = z - logsumexp(z, axis=1, keepdims=True)
        loss = -logp[np.arange(len(y)), y].mean()
        residual = np.exp(logp)
        residual[np.arange(len(y)), y] -= 1
        residual /= len(y)
        # The auxiliary target comes from the SAME support labels. No routing.
        sample_weight = len(y) / (2 * np.bincount(y2, minlength=2)[y2])
        multiplier = auxiliary * sample_weight / len(y)
    elif task == "2way":
        loss = 0.0
        residual = np.zeros_like(z)
        multiplier = np.full(len(y), 1 / len(y))
    else:
        raise ValueError("Independent2way or6way risk required")
    loss -= float(np.sum(multiplier * logp2[np.arange(len(y)), y2]))
    e = (p2[:, 1] - y2) * multiplier
    residual[:, 0] -= e
    residual[:, 1:] += e[:, None] * np.exp(z[:, 1:] - logsumexp(z[:, 1:], axis=1, keepdims=True))
    if fine_labels is not None:
        fine_labels = np.asarray(fine_labels)
        if (
            task != "2way"
            or fine_labels.shape != y.shape
            or not np.array_equal((fine_labels > 0).astype(int), y)
        ):
            raise ValueError("Auxiliary six-way labels must align with binary support targets")
        count = np.bincount(fine_labels, minlength=k)
        if len(count) != k or np.any(count == 0):
            raise ValueError("All auxiliary classes must be present in support")
        multiplier = auxiliary / (k * count[fine_labels])
        logp = z - logsumexp(z, axis=1, keepdims=True)
        loss -= float(np.sum(multiplier * logp[np.arange(len(y)), fine_labels]))
        fine_residual = np.exp(logp)
        fine_residual[np.arange(len(y)), fine_labels] -= 1
        residual += multiplier[:, None] * fine_residual
    loss += 0.5 * penalty * np.sum(delta**2)
    grad = np.concatenate([(x.T @ residual + penalty * delta).ravel(), residual.sum(0)])
    return loss, grad


def fit_risk(v, t, y, c, image, title, *, task, strength=30, auxiliary=0, fine_labels=None):
    y = np.asarray(y)
    required = set(range(6)) if task == "6way" else {0, 1}
    if (
        task not in {"2way", "6way"}
        or set(y.tolist()) != required
        or image.shape != (6, v.shape[1])
        or title.shape != image.shape
    ):
        raise ValueError("Explicit task/support labels and six semantic anchors required")
    scale = support_scaling(v, t, "block_rms_relation_half")
    raw = probe_features(v, t, "vtr_raw")
    x = (raw - scale["mean"]) / scale["scale"]
    raw_prior = np.concatenate([0.75 * image, 0.25 * title, np.zeros((6, 2 * v.shape[1] + 1))], 1)
    raw_prior -= raw_prior.mean(0, keepdims=True)
    prior = strength * (raw_prior * scale["scale"]).T
    start = np.zeros((x.shape[1] + 1) * 6)

    def objective(theta):
        return risk_objective(
            theta, x, y, prior, 1 / (c * len(y)), task=task, auxiliary=auxiliary, fine_labels=fine_labels
        )

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7, maxcor=20),
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Structured-risk solver failed: " + str(result.message))
    delta = result.x[: x.shape[1] * 6].reshape(x.shape[1], 6)
    bias = result.x[x.shape[1] * 6 :]
    weight = (prior + delta).T / scale["scale"]
    return dict(weight=weight, bias=bias - weight @ scale["mean"], classes=np.arange(6)), dict(
        iterations=int(result.nit), support_objective=float(result.fun), task=task
    )


def branch_shapley(model, v, t):
    """Exact three-branch contribution to a FIXED binary margin; baseline bias separate."""
    from itertools import combinations
    from math import factorial

    x = probe_features(v, t, "vtr_raw")
    d = v.shape[1]
    parts = [x[:, p] @ model["weight"][:, p].T for p in [slice(0, d), slice(d, 2 * d), slice(2 * d, None)]]
    full = mixture_logits(predict_affine(model, x))
    target = full.argmax(1)

    def score(subset):
        z = np.tile(model["bias"], (len(v), 1))
        for k in subset:
            z += parts[k]
        u = mixture_logits(z)
        return u[np.arange(len(v)), target] - u[np.arange(len(v)), 1 - target]

    values = np.zeros((len(v), 3))
    for k in range(3):
        other = [j for j in range(3) if j != k]
        for size in range(3):
            for subset in combinations(other, size):
                factor = factorial(size) * factorial(2 - size) / factorial(3)
                values[:, k] += factor * (score([*subset, k]) - score(subset))
    baseline = score([])
    margin = score([0, 1, 2])
    np.testing.assert_allclose(values.sum(1) + baseline, margin, atol=1e-8)
    return dict(
        target=target,
        contributions=values,
        baseline_margin=baseline,
        margin=margin,
        evidence_status="not_computed",
        note="Internal branch-score attribution; not input deletion or semantic proof",
    )
