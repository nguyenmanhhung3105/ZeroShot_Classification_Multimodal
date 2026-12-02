"""Prompt-prior augmentation and batch StatA transfers, with explicit learning regimes."""

import numpy as np
import torch
from scipy.special import logsumexp

from .encoding import unit


def prompt_means(vectors, lookup, trial):
    """Translate the archived binary class order explicitly, retaining raw means as controls."""
    task = trial["task"]
    if task not in {"2way", "6way"} or trial["labels"] != [str(i) for i in range(6 if task == "6way" else 2)]:
        raise ValueError("Archived prompt class order changed")
    rows = list(trial["prompts"].values())
    if len(rows) != len(trial["labels"]) or any(not texts for texts in rows):
        raise ValueError("Nonempty descriptor lists required for every class")
    mean = np.stack([vectors[[lookup[t] for t in texts]].mean(0) for texts in rows])
    return mean if task == "6way" else mean[[1, 0]]


def blend_anchors(base, extra, weight):
    a, b = np.asarray(base), np.asarray(extra)
    if a.shape != b.shape or a.ndim != 2 or not 0 <= weight <= 1:
        raise ValueError("Aligned prototypes and a convex weight required")
    return unit((1 - weight) * unit(a) + weight * unit(b))


def paired_space(v, t, image_anchors, title_anchors, image_weight=0.75):
    if not 0 <= image_weight <= 1 or np.shape(v) != np.shape(t):
        raise ValueError("Aligned image/title embeddings required")
    x = np.concatenate([np.sqrt(image_weight) * v, np.sqrt(1 - image_weight) * t], 1)
    a = np.concatenate([np.sqrt(image_weight) * image_anchors, np.sqrt(1 - image_weight) * title_anchors], 1)
    for z in [x, a]:
        if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5):
            raise ValueError("Paired features/prototypes must have unit norm")
    return x, a


def _checked_prior(values, count, classes):
    prior = np.asarray(values, dtype=np.float32)
    if (
        prior.shape != (count, classes)
        or not np.isfinite(prior).all()
        or (prior < 0).any()
        or not np.allclose(prior.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Aligned normalized label-free class prior required")
    return prior


def stata(features, prototypes, *, max_iter=10, neighbors=3, class_prior=None, likelihood_temperature=50.0):
    """Exact legacy defaults; custom priors/unary strength are explicit project extensions."""
    x = torch.as_tensor(np.asarray(features), dtype=torch.float32, device="cpu")
    t = torch.as_tensor(np.asarray(prototypes), dtype=torch.float32, device="cpu")
    if (
        x.ndim != 2
        or t.ndim != 2
        or x.shape[1] != t.shape[1]
        or len(t) not in {2, 6}
        or x.shape[1] < 2
        or not torch.isfinite(x).all()
        or not torch.isfinite(t).all()
        or not torch.allclose(x.norm(dim=1), torch.ones(len(x)), atol=1e-5)
        or not torch.allclose(t.norm(dim=1), torch.ones(len(t)), atol=1e-5)
    ):
        raise ValueError("Finite unit two/six-way features/prototypes required")
    if type(neighbors) is not int or neighbors < 1 or len(x) <= neighbors:
        raise ValueError("StatA batch must have more samples than neighbors")
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("Nonnegative integer iteration count required")
    if not np.isfinite(likelihood_temperature) or likelihood_temperature <= 0:
        raise ValueError("Positive finite likelihood temperature required")
    with torch.no_grad():
        prior = (
            (100 * x @ t.T).softmax(1)
            if class_prior is None
            else torch.as_tensor(_checked_prior(class_prior, len(x), len(t))).clone()
        )
        z, mu = prior.clone(), t.clone()
        initial = (z[:, :, None] * (x[:, None, :] - t[None, :, :]).square()).sum((0, 1)) / len(x)
        covariance = initial[None].repeat(len(t), 1).clamp_min(1e-12)
        initial = initial.clamp_min(1e-12)
        affinity = x @ x.T
        search = affinity.clone()
        search.fill_diagonal_(-float("inf"))
        indices = search.topk(neighbors, dim=1).indices
        weights = torch.zeros_like(affinity)
        weights.scatter_(1, indices, affinity.gather(1, indices))
        for iteration in range(max_iter + 1):
            likelihood = -0.5 * ((x[:, None, :] - mu[None, :, :]).square() / covariance[None]).sum(-1)
            for _ in range(5):
                logits = likelihood + likelihood_temperature / (neighbors * 2) * (weights.T @ z + weights @ z)
                logits -= 0.5 * covariance.log().sum(-1)[None]
                logits -= logits.max(1, keepdim=True).values
                unnormalized = prior * (logits / likelihood_temperature).exp()
                z = unnormalized / unnormalized.sum(1, keepdim=True).clamp_min(1e-30)
            if iteration == max_iter:
                break
            counts = torch.bincount(z.argmax(1), minlength=len(t))
            beta = counts / (1 + counts + 1e-12)
            mass = z.sum(0).clamp_min(1e-12)
            empirical = z.T @ x / mass[:, None]
            empirical /= empirical.norm(dim=1, keepdim=True).clamp_min(1e-12)
            mu = beta[:, None] * empirical + (1 - beta)[:, None] * t
            mu /= mu.norm(dim=1, keepdim=True).clamp_min(1e-12)
            covariance = (z[:, :, None] * (x[:, None, :] - mu[None]).square()).sum(0) / mass[:, None]
            covariance = beta[:, None] * covariance + (1 - beta)[:, None] * (
                initial[None] + (t - mu).square()
            )
            covariance = covariance.clamp_min(1e-12)
        if not torch.isfinite(z).all() or not torch.allclose(z.sum(1), torch.ones(len(x)), atol=1e-5):
            raise FloatingPointError("Invalid StatA assignments")
    return prior.numpy(), z.numpy()


def batch_stata(
    features,
    anchors,
    seed,
    *,
    batch_size=75,
    max_iter=10,
    neighbors=3,
    class_prior=None,
    likelihood_temperature=50.0,
):
    """No labels. Grouping is independent of all predictions and restored to original ID order."""
    if type(batch_size) is not int or batch_size <= neighbors or not len(features):
        raise ValueError("Nonempty input and sufficient adaptation batch size required")
    if type(neighbors) is not int or neighbors < 1 or type(max_iter) is not int or max_iter < 0:
        raise ValueError("Valid neighbor and iteration counts required for every batch")
    if not np.isfinite(likelihood_temperature) or likelihood_temperature <= 0:
        raise ValueError("Positive finite likelihood temperature required")
    supplied = None if class_prior is None else _checked_prior(class_prior, len(features), len(anchors))
    order = np.random.default_rng(seed).permutation(len(features))
    prior = np.empty((len(features), len(anchors)), dtype=np.float32)
    posterior = np.empty_like(prior)
    groups = np.full(len(features), -1, dtype=np.int64)
    fallback = []
    for group, start in enumerate(range(0, len(order), batch_size)):
        rows = order[start : start + batch_size]
        groups[rows] = group
        if len(rows) <= neighbors:
            logits = 100 * np.asarray(features[rows], dtype=float) @ np.asarray(anchors, dtype=float).T
            p = (
                np.exp(logits - logsumexp(logits, axis=1, keepdims=True)).astype(np.float32)
                if supplied is None
                else supplied[rows]
            )
            prior[rows] = posterior[rows] = p
            fallback.extend(rows.tolist())
        else:
            prior[rows], posterior[rows] = stata(
                features[rows],
                anchors,
                max_iter=max_iter,
                neighbors=neighbors,
                class_prior=None if supplied is None else supplied[rows],
                likelihood_temperature=likelihood_temperature,
            )
    return dict(prior=prior, posterior=posterior, groups=groups, fallback_rows=fallback)


def adaptation_delta(prior, posterior):
    p, q = [np.asarray(z, dtype=float) for z in [prior, posterior]]
    if p.shape != q.shape or p.ndim != 2 or len(p) < 1:
        raise ValueError("Aligned probability matrices required")
    for a in [p, q]:
        if not np.isfinite(a).all() or np.any(a < 0) or not np.allclose(a.sum(1), 1, atol=1e-5):
            raise ValueError("Normalized finite probabilities required")
    return np.log(np.maximum(q, 1e-30)) - np.log(np.maximum(p, 1e-30))


def apply_stata_delta(base_logits, prior, posterior, weight=0.25):
    """Transfer only StatA's change; weight0 gives the exact base logits, without double-counting prior."""
    base = np.asarray(base_logits, dtype=float)
    delta = adaptation_delta(prior, posterior)
    if base.shape != delta.shape or not np.isfinite(base).all() or not 0 <= weight <= 1:
        raise ValueError("Aligned logits and bounded correction weight required")
    return base + weight * delta


def scale_safe_stata(base_logits, prior, posterior, relative_weight=0.25):
    """Bound centered correction norm without labels; a bound<1 cannot flip a binary argmax."""
    base = np.asarray(base_logits, dtype=float)
    delta = adaptation_delta(prior, posterior)
    if base.shape != delta.shape or not np.isfinite(base).all() or not 0 <= relative_weight <= 1:
        raise ValueError("Aligned finite logits and bounded relative weight required")
    centered = base - base.mean(1, keepdims=True)
    delta = delta - delta.mean(1, keepdims=True)
    source = np.linalg.norm(delta, axis=1)
    target = np.linalg.norm(centered, axis=1)
    ratio = np.minimum(1, target / np.maximum(source, 1e-12))
    adjustment = relative_weight * ratio[:, None] * delta
    return dict(logits=base + adjustment, adjustment=adjustment, ratio=ratio)


def factorial_summary(records):
    """Separate marginal seed variation; factorial cells are not independent replicates."""
    keys = sorted({(r["task"], r["phase"], r["method"], r["family"], r["modality"]) for r in records})
    summary = []
    for task, phase, method, family, modality in keys:
        rows = [
            r
            for r in records
            if (r["task"], r["phase"], r["method"], r["family"], r["modality"])
            == (task, phase, method, family, modality)
        ]
        out = dict(task=task, phase=phase, method=method, family=family, modality=modality, cells=len(rows))
        for metric in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]:
            out[metric + "_mean"] = np.mean([r["metrics"][metric] for r in rows], axis=0).tolist()
        for factor in ["seed", "prompt_seed", "grouping_seed"]:
            levels = sorted({r[factor] for r in rows if r[factor] is not None})
            marginals = {
                str(level): float(np.mean([r["metrics"]["macro_f1"] for r in rows if r[factor] == level]))
                for level in levels
            }
            out[factor + "_marginal_macro_f1"] = marginals
            out[factor + "_std"] = (
                float(np.std(list(marginals.values()), ddof=1)) if len(levels) > 1 else None
            )
        summary.append(out)
    return summary
