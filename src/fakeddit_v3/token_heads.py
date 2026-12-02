"""Linear heads on frozen global/local feature blocks; no evaluation-label fitting."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .adaptation import probe_features
from .block_heads import prior_objective
from .encoding import unit
from .head_trials import predict_affine


def local_summary(image_tokens, text_tokens, text_mask):
    image = np.asarray(image_tokens, dtype=float)
    text = np.asarray(text_tokens, dtype=float)
    mask = np.asarray(text_mask, dtype=bool)
    if (
        image.ndim != 3
        or image.shape != text.shape
        or image.shape[:2] != mask.shape
        or not mask.any(1).all()
        or not np.isfinite(image).all()
        or not np.isfinite(text).all()
    ):
        raise ValueError("Finite aligned local token blocks and nonempty title masks required")
    image = image / np.maximum(np.linalg.norm(image, axis=-1, keepdims=True), 1e-12)
    text = text / np.maximum(np.linalg.norm(text, axis=-1, keepdims=True), 1e-12)
    image_mean = unit(image.mean(1))
    text_mean = unit((text * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True))
    affinity = np.einsum("nkd,npd->nkp", image, text) * mask[:, None, :]
    self_image = np.einsum("nkd,npd->nkp", image, image)
    self_text = np.einsum("nkd,npd->nkp", text, text) * mask[:, :, None] * mask[:, None, :]
    control = 0.5 * (self_image + self_text)
    return dict(
        image_mean=image_mean,
        text_mean=text_mean,
        affinity=affinity.reshape(len(image), -1),
        unimodal_control=control.reshape(len(image), -1),
    )


def token_design(v, t, summary, method):
    raw = probe_features(v, t, "vtr_raw")
    if method == "global":
        return raw
    extra = [summary["image_mean"], summary["text_mean"]]
    if method == "local_pair":
        extra.append(summary["affinity"])
    elif method == "unimodal_control":
        extra.append(summary["unimodal_control"])
    elif method != "local_means":
        raise ValueError("Unknown fixed token feature map")
    return np.concatenate([raw, *extra], 1)


def fit_token_head(x, y, dim, c, image_anchors, title_anchors):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    if (
        len(classes) not in {2, 6}
        or not np.array_equal(classes, np.arange(len(classes)))
        or x.shape[0] != len(y)
        or x.shape[1] < 4 * dim + 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Aligned two/six-way support feature blocks required")
    width = x.shape[1]
    count = len(classes)
    mean = x.mean(0)
    scale = np.ones(width)
    parts = [slice(i * dim, (i + 1) * dim) for i in range(4)] + [slice(4 * dim, 4 * dim + 1)]
    offset = 4 * dim + 1
    if width > offset:
        parts.extend([slice(offset, offset + dim), slice(offset + dim, offset + 2 * dim)])
    if width > offset + 2 * dim:
        parts.append(slice(offset + 2 * dim, width))
    for part in parts:
        scale[part] = max(float(np.sqrt(x[:, part].var(0).sum())), 1e-6)
    scale[2 * dim : 4 * dim + 1] *= 2
    if width > offset + 2 * dim:
        scale[offset + 2 * dim :] *= 2
    a = (x - mean) / scale
    raw_prior = np.zeros((count, width))
    raw_prior[:, :dim] = 0.75 * image_anchors
    raw_prior[:, dim : 2 * dim] = 0.25 * title_anchors
    raw_prior -= raw_prior.mean(0, keepdims=True)
    prior = 30 * (raw_prior * scale).T
    result = minimize(
        prior_objective,
        np.zeros((width + 1) * count),
        args=(a, y, prior, 1 / (c * len(y))),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7, maxcor=20),
    )
    if not result.success:
        raise ValueError("Token head solver did not converge: " + str(result.message))
    w = (prior + result.x[: width * count].reshape(width, count)).T / scale
    first = dict(weight=w, bias=result.x[width * count :] - w @ mean, classes=classes)
    means = np.stack([a[y == label].mean(0) for label in classes])
    residual = (a - means[y]) / np.sqrt(len(y) - count)
    spherical = 0.7 * max(float(np.sum(residual**2) / width), 1e-12)
    solution = np.linalg.solve(spherical * np.eye(len(y)) + 0.3 * (residual @ residual.T), residual @ means.T)
    cw = (means - 0.3 * (residual.T @ solution).T) / spherical
    cb = -0.5 * np.sum(means * cw, 1)
    cw = cw / scale
    second = dict(weight=cw, bias=cb - cw @ mean, classes=classes)
    ratio = predict_affine(first, x).std(1).mean() / max(float(predict_affine(second, x).std(1).mean()), 1e-6)
    return dict(
        weight=0.9 * first["weight"] + 0.1 * ratio * second["weight"],
        bias=0.9 * first["bias"] + 0.1 * ratio * second["bias"],
        classes=classes,
    )


def token_contributions(model, x, dim):
    out = np.zeros((len(x), 3, len(model["classes"])))
    parts = [[slice(0, dim)], [slice(dim, 2 * dim)], [slice(2 * dim, 4 * dim + 1)]]
    offset = 4 * dim + 1
    if x.shape[1] > offset:
        parts[0].append(slice(offset, offset + dim))
        parts[1].append(slice(offset + dim, offset + 2 * dim))
    if x.shape[1] > offset + 2 * dim:
        parts[2].append(slice(offset + 2 * dim, None))
    for branch, slices in enumerate(parts):
        out[:, branch] = model["bias"] / 3
        for part in slices:
            out[:, branch] += x[:, part] @ model["weight"][:, part].T
    np.testing.assert_allclose(out.sum(1), predict_affine(model, x), atol=1e-8)
    return out


def local_zero_scores(
    v,
    t,
    image_tokens,
    text_tokens,
    mask,
    image_anchors,
    title_anchors,
    *,
    method,
    local_image_anchors=None,
    local_title_anchors=None,
):
    summary = local_summary(image_tokens, text_tokens, mask)
    i = np.asarray(image_tokens, dtype=float)
    i = i / np.maximum(np.linalg.norm(i, axis=-1, keepdims=True), 1e-12)
    w = np.asarray(text_tokens, dtype=float)
    w = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12)
    image_anchors = np.asarray(image_anchors, dtype=float)
    title_anchors = np.asarray(title_anchors, dtype=float)
    image = np.asarray(v, dtype=float) @ image_anchors.T
    title = np.asarray(t, dtype=float) @ title_anchors.T
    if method == "patch_mean":
        image = summary["image_mean"] @ image_anchors.T
    elif method == "word_mean":
        title = summary["text_mean"] @ title_anchors.T
    elif method == "both_mean":
        image = summary["image_mean"] @ image_anchors.T
        title = summary["text_mean"] @ title_anchors.T
    elif method == "matched_mean":
        image = summary["image_mean"] @ np.asarray(local_image_anchors, dtype=float).T
        title = summary["text_mean"] @ np.asarray(local_title_anchors, dtype=float).T
    elif method == "patch_max":
        image = np.einsum("nid,cd->nic", i, image_anchors).max(1)
    elif method in {"joint_local", "scrambled_correspondence_control"}:
        affinity = np.einsum("nid,njd->nij", i, w)
        if method == "scrambled_correspondence_control":
            for row in range(len(affinity)):
                valid = np.flatnonzero(mask[row])
                matrix = affinity[row].copy()
                affinity[row][:, valid] = np.roll(matrix, 1, axis=0)[:, valid[::-1]]
        image_cue = np.einsum("nid,cd->nic", i, image_anchors)
        word_cue = np.einsum("njd,cd->njc", w, title_anchors)
        cue = 0.75 * image_cue[:, :, None, :] + 0.25 * word_cue[:, None, :, :]
        cue = np.where(mask[:, None, :, None], cue, -np.inf)
        joint = (
            logsumexp(10 * (cue + affinity[:, :, :, None]), axis=(1, 2)) - logsumexp(10 * cue, axis=(1, 2))
        ) / 10
        joint -= joint.mean(1, keepdims=True)
        return 0.75 * (0.75 * image + 0.25 * title) + 0.25 * joint
    elif method != "native":
        raise ValueError("Unknown local zero-shot scorer")
    return 0.75 * image + 0.25 * title
