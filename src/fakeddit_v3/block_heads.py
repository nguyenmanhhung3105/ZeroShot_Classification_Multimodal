"""Support-only block regularization, folded back into the existing linear VTR head."""

import numpy as np

from .adaptation import probe_features
from .head_trials import fit_affine, predict_affine


def feature_slices(dim):
    if type(dim) is not int or dim < 1:
        raise ValueError("Positive embedding dimension required")
    return [slice(i * dim, (i + 1) * dim) for i in range(4)] + [slice(4 * dim, 4 * dim + 1)]


def _raw_features(v, t, features=None):
    raw = probe_features(v, t, "vtr_raw")
    if features is None:
        return raw
    value = np.asarray(features, dtype=float)
    dim = v.shape[1]
    if (
        value.shape != raw.shape
        or not np.isfinite(value).all()
        or not np.array_equal(value[:, : 3 * dim], raw[:, : 3 * dim])
        or not np.array_equal(value[:, -1], raw[:, -1])
    ):
        raise ValueError("Only a finite aligned replacement product block is allowed")
    return value


def support_scaling(v, t, method, *, features=None):
    """Fit without labels; query/evaluation samples never enter scaling estimates."""
    x = _raw_features(v, t, features)
    mean = x.mean(0)
    std = x.std(0)
    scale = np.ones(x.shape[1])
    for part in feature_slices(v.shape[1]):
        values = std[part]
        if method == "coordinate_std":
            scale[part] = np.maximum(values, max(float(np.median(values)) * 0.1, 1e-6))
        elif method in {"block_rms", "block_rms_relation_half"}:
            # Centered RMS norm of each whole block, not standard deviation
            # of a single coordinate. The cosine scalar remains its own block.
            scale[part] = max(float(np.sqrt(np.sum(values**2))), 1e-6)
        else:
            raise ValueError("Unknown support scaling method")
    if method == "block_rms_relation_half":
        scale[2 * v.shape[1] :] *= 2
    return dict(mean=mean, scale=scale)


def fit_block_head(v, t, labels, c, method):
    scaling = support_scaling(v, t, method)
    x = probe_features(v, t, "vtr_raw")
    model = fit_affine((x - scaling["mean"]) / scaling["scale"], labels, c)
    weight = model["weight"] / scaling["scale"]
    folded = dict(weight=weight, bias=model["bias"] - weight @ scaling["mean"], classes=model["classes"])
    np.testing.assert_allclose(
        predict_affine(folded, x), predict_affine(model, (x - scaling["mean"]) / scaling["scale"]), atol=1e-8
    )
    return folded, scaling


def branch_contributions(model, v, t):
    x = probe_features(v, t, "vtr_raw")
    dim = v.shape[1]
    parts = [slice(0, dim), slice(dim, 2 * dim), slice(2 * dim, None)]
    # Equal allocation of a shared intercept is a convention, not unique causal attribution.
    contributions = np.stack([x[:, p] @ model["weight"][:, p].T + model["bias"] / 3 for p in parts], 1)
    np.testing.assert_allclose(contributions.sum(1), predict_affine(model, x), atol=1e-8)
    return contributions


def export_fixed_head(model, dim):
    """Export to the existing loader, preserving exactly the three-branch formula."""
    import torch

    from .models import HeadModel

    if np.asarray(model["weight"]).shape != (6, 4 * dim + 1) or not np.array_equal(
        model["classes"], np.arange(6)
    ):
        raise ValueError("Six-class VTR coefficients required")
    with torch.random.fork_rng(), torch.no_grad():
        target = HeadModel(dim, "fixed")
        for head, part in [
            (target.image, slice(0, dim)),
            (target.title, slice(dim, 2 * dim)),
            (target.rel, slice(2 * dim, None)),
        ]:
            head.weight.copy_(torch.as_tensor(3 * model["weight"][:, part], dtype=torch.float32))
            head.bias.copy_(torch.as_tensor(model["bias"], dtype=torch.float32))
    return target.eval()


def prior_objective(theta, x, y, prior, penalty, sample_weight=None):
    """Convex multinomial CE with an L2 penalty on deviation from a prompt prior."""
    from scipy.special import logsumexp

    width = x.shape[1]
    classes = prior.shape[1]
    delta = theta[: width * classes].reshape(width, classes)
    bias = theta[width * classes :]
    z = x @ (prior + delta) + bias
    logp = z - logsumexp(z, axis=1, keepdims=True)
    if sample_weight is None:
        weight = None
        loss = -logp[np.arange(len(y)), y].mean() + 0.5 * penalty * np.sum(delta**2)
    else:
        weight = np.asarray(sample_weight, dtype=float)
        if weight.shape != (len(y),) or not np.isfinite(weight).all() or np.any(weight <= 0):
            raise ValueError("Positive finite support weights required; no sample removal")
        weight = weight / weight.sum()
        loss = -np.sum(weight * logp[np.arange(len(y)), y]) + 0.5 * penalty * np.sum(delta**2)
    residual = np.exp(logp)
    residual[np.arange(len(y)), y] -= 1
    if weight is None:
        grad = np.concatenate([(x.T @ residual / len(y) + penalty * delta).ravel(), residual.mean(0)])
    else:
        residual *= weight[:, None]
        grad = np.concatenate([(x.T @ residual + penalty * delta).ravel(), residual.sum(0)])
    return loss, grad


def fit_shared_covariance(v, t, labels, shrinkage, method, *, features=None):
    """Class means + shrunk within-class covariance, using a support-sized solve."""
    y = np.asarray(labels)
    classes = np.unique(y)
    count = len(classes)
    if (
        count not in {2, 5, 6}
        or not np.array_equal(classes, np.arange(count))
        or not 0 < shrinkage <= 1
        or len(y) <= count
    ):
        raise ValueError("Two/five/six contiguous support classes and positive covariance shrinkage required")
    raw = _raw_features(v, t, features)
    if method == "raw":
        mean, scale = raw.mean(0), np.ones(raw.shape[1])
    else:
        scaling = support_scaling(v, t, method, features=raw)
        mean, scale = scaling["mean"], scaling["scale"]
    x = (raw - mean) / scale
    means = np.array([x[y == c].mean(0) for c in classes])
    residual = (x - means[y]) / np.sqrt(len(y) - count)
    tau = max(float(np.sum(residual**2) / x.shape[1]), 1e-12)
    spherical = shrinkage * tau
    if shrinkage == 1:
        w = means / spherical
    else:
        gram = spherical * np.eye(len(y)) + (1 - shrinkage) * (residual @ residual.T)
        solution = np.linalg.solve(gram, residual @ means.T)
        w = (means - (1 - shrinkage) * (residual.T @ solution).T) / spherical
    bias = -0.5 * np.sum(means * w, axis=1)
    weight = w / scale
    return dict(weight=weight, bias=bias - weight @ mean, classes=classes)


def fit_prompt_prior(
    v,
    t,
    labels,
    c,
    prior_strength,
    image_anchors,
    title_anchors,
    *,
    image_weight=0.75,
    features=None,
    sample_weight=None,
    relation_multiplier=1.0,
    support_prior_mix=0.0,
):
    """Prompt text informs a weight prior; classifier fitting still uses support only."""
    from scipy.optimize import minimize

    y = np.asarray(labels)
    classes = np.unique(y)
    count = len(classes)
    if (
        prior_strength < 0
        or not np.isfinite(relation_multiplier)
        or relation_multiplier <= 0
        or not np.isfinite(support_prior_mix)
        or not 0 <= support_prior_mix <= 1
        or not 0 <= image_weight <= 1
        or c <= 0
        or count not in {2, 5, 6}
        or not np.array_equal(classes, np.arange(count))
        or np.asarray(image_anchors).shape != (count, v.shape[1])
        or np.asarray(title_anchors).shape != (count, v.shape[1])
    ):
        raise ValueError("Valid two/five/six-class anchors and nonnegative prior strength required")
    raw = _raw_features(v, t, features)
    scaling = support_scaling(v, t, "block_rms_relation_half", features=raw)
    scaling["scale"][2 * v.shape[1] :] /= relation_multiplier
    x = (raw - scaling["mean"]) / scaling["scale"]
    raw_prior = np.concatenate(
        [
            image_weight * np.asarray(image_anchors),
            (1 - image_weight) * np.asarray(title_anchors),
            np.zeros((count, 2 * v.shape[1] + 1)),
        ],
        1,
    )
    raw_prior -= raw_prior.mean(0, keepdims=True)
    prior = prior_strength * (raw_prior * scaling["scale"]).T
    if support_prior_mix:
        means = np.stack([x[y == label].mean(0) for label in classes])
        empirical = (means - means.mean(0, keepdims=True)).T
        norm = float(np.linalg.norm(empirical))
        if norm <= 1e-12:
            raise ValueError("Support means cannot define a nonzero prior")
        empirical *= np.linalg.norm(prior) / norm
        prior = (1 - support_prior_mix) * prior + support_prior_mix * empirical
    start = np.zeros((x.shape[1] + 1) * count)
    result = minimize(
        prior_objective,
        start,
        args=(x, y, prior, 1 / (c * len(y)), sample_weight),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7, maxcor=20),
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Prompt-prior solver failed: " + str(result.message))
    delta = result.x[: x.shape[1] * count].reshape(x.shape[1], count)
    bias = result.x[x.shape[1] * count :]
    weight = (prior + delta).T / scaling["scale"]
    return dict(weight=weight, bias=bias - weight @ scaling["mean"], classes=classes), dict(
        iterations=int(result.nit), support_objective=float(result.fun), prior_strength=prior_strength
    )


def fit_semantic_covariance(v, t, labels, c, image_anchors, title_anchors):
    """Existing90/10 prompt-prior/covariance rule shared by two/six-way research callers."""
    x = probe_features(v, t, "vtr_raw")
    a, _ = fit_prompt_prior(v, t, labels, c, 30, image_anchors, title_anchors)
    b = fit_shared_covariance(v, t, labels, 0.7, "block_rms_relation_half")
    scale = predict_affine(a, x).std(1).mean() / max(predict_affine(b, x).std(1).mean(), 1e-6)
    return dict(
        weight=0.9 * a["weight"] + 0.1 * scale * b["weight"],
        bias=0.9 * a["bias"] + 0.1 * scale * b["bias"],
        classes=a["classes"],
    )
