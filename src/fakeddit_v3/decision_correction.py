"""Cross-fitted score correction, foldable into an existing affine few-shot head."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp


def fit_correction(logits, labels, kind, penalty=0.1):
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    if (
        z.ndim != 2
        or z.shape[1] not in {2, 6}
        or y.shape != (len(z),)
        or not len(z)
        or not np.isfinite(z).all()
        or y.dtype.kind not in "iu"
        or set(y.tolist()) != set(range(z.shape[1]))
        or kind not in {"identity", "temperature", "bias", "diagonal", "full"}
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Finite OOF two/six-class scores and aligned support labels required")
    count = z.shape[1]
    center = z - z.mean(1, keepdims=True)
    if kind == "identity":
        return dict(weight=np.eye(count), bias=np.zeros(count), classes=np.arange(count))
    if kind == "temperature":

        def objective(value):
            a = center / np.exp(value)
            return float(np.mean(logsumexp(a, axis=1) - a[np.arange(len(y)), y]))

        result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
        if not result.success:
            raise ValueError("OOF temperature control failed")
        return dict(weight=np.eye(count) / np.exp(result.x), bias=np.zeros(count), classes=np.arange(count))
    scale = max(float(np.sqrt(np.mean(center**2))), 1e-6)
    x = center / scale
    width = 0 if kind == "bias" else count if kind == "diagonal" else count * count

    def unpack(theta):
        delta = (
            np.zeros((count, count))
            if kind == "bias"
            else np.diag(theta[:width])
            if kind == "diagonal"
            else theta[:width].reshape(count, count)
        )
        return scale * np.eye(count) + delta, theta[width:]

    def objective(theta):
        weight, bias = unpack(theta)
        score = x @ weight + bias
        logp = score - logsumexp(score, axis=1, keepdims=True)
        loss = -logp[np.arange(len(y)), y].mean() + 0.5 * penalty * np.sum(theta**2)
        residual = np.exp(logp)
        residual[np.arange(len(y)), y] -= 1
        gw = x.T @ residual / len(y)
        grad = (
            np.r_[
                [] if kind == "bias" else np.diag(gw) if kind == "diagonal" else gw.ravel(), residual.mean(0)
            ]
            + penalty * theta
        )
        return loss, grad

    result = minimize(
        objective,
        np.zeros(width + count),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1000, ftol=1e-12, gtol=1e-8),
    )
    if not result.success:
        raise ValueError("OOF decision correction failed: " + result.message)
    w, b = unpack(result.x)
    return dict(weight=w.T / scale, bias=b, classes=np.arange(count))


def predict_correction(model, logits):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or z.shape[1] != len(model["classes"]) or not np.isfinite(z).all():
        raise ValueError("Aligned finite logits required")
    return (z - z.mean(1, keepdims=True)) @ model["weight"].T + model["bias"]


def fold_correction(base, correction):
    count = len(base["classes"])
    if not np.array_equal(base["classes"], correction["classes"]):
        raise ValueError("Class order must remain identical")
    transform = correction["weight"] @ (np.eye(count) - np.ones((count, count)) / count)
    return dict(
        weight=transform @ base["weight"],
        bias=transform @ base["bias"] + correction["bias"],
        classes=base["classes"],
    )


def fit_kernel_correction(logits, labels, c, gamma):
    """Small support-OOF OvR RBF mapper, keeping score magnitudes; no pickle."""
    from sklearn.svm import SVC

    from .head_trials import squared_distances

    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    if (
        z.ndim != 2
        or z.shape[1] not in {2, 6}
        or y.shape != (len(z),)
        or not np.isfinite(z).all()
        or set(y.tolist()) != set(range(z.shape[1]))
        or not np.isfinite([c, gamma]).all()
        or c <= 0
        or gamma <= 0
    ):
        raise ValueError("Aligned OOF scores/labels and positive kernel parameters required")
    centered = z - z.mean(1, keepdims=True)
    mean = centered.mean(0)
    scale = np.maximum(centered.std(0), 1e-6)
    x = (centered - mean) / scale
    gram = np.exp(-gamma * squared_distances(x, x))
    coef = np.zeros((len(x), z.shape[1]))
    bias = np.zeros(z.shape[1])
    for label in range(z.shape[1]):
        estimator = SVC(C=c, kernel="precomputed", class_weight="balanced", tol=1e-6).fit(gram, y == label)
        if estimator.fit_status_ != 0:
            raise ValueError("OOF kernel correction failed")
        coef[estimator.support_, label] = estimator.dual_coef_[0]
        bias[label] = estimator.intercept_[0]
        np.testing.assert_allclose(
            gram @ coef[:, label] + bias[label], estimator.decision_function(gram), atol=1e-8
        )
    return dict(
        reference=x,
        mean=mean,
        scale=scale,
        coef=coef,
        bias=bias,
        gamma=np.array(gamma),
        classes=np.arange(z.shape[1]),
    )


def predict_kernel_correction(model, logits):
    from .head_trials import squared_distances

    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or z.shape[1] != len(model["classes"]) or not np.isfinite(z).all():
        raise ValueError("Aligned finite logits required")
    x = (z - z.mean(1, keepdims=True) - model["mean"]) / model["scale"]
    return (
        np.exp(-float(model["gamma"]) * squared_distances(x, model["reference"])) @ model["coef"]
        + model["bias"]
    )
