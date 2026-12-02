"""Independent two-way task on paired features, distinct from six-way label collapse."""

import numpy as np

from .adaptation import probe_features
from .block_heads import (
    branch_contributions,
    fit_block_head,
    fit_semantic_covariance,
)
from .common import digest
from .evaluation import binary_metrics_from_six
from .head_trials import fit_affine, predict_affine

LABELS = ["Real", "Fake"]
METHODS = ["image", "title", "vt_raw", "vtr_raw", "vtr_block", "semantic_covariance"]


def binary_labels(six):
    y = np.asarray(six)
    if y.ndim != 1 or y.dtype.kind not in "iu" or not np.isin(y, range(6)).all():
        raise ValueError("Six-way source labels required")
    # Internal encoding, not the numeric encoding of the source TSV's 2_way_label.
    return (y > 0).astype(int)


def binary_metrics(truth, predicted):
    y, pred = np.asarray(truth), np.asarray(predicted)
    if not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError("Two-way labels must be Real=0 / Fake=1")
    result = binary_metrics_from_six(y, pred)
    result["mapping"] = "internal 0=Real,1=Fake; source six-way True vs other five"
    result["task"] = "2way"
    return result


def group_anchors(six):
    x = np.asarray(six, dtype=float)
    if x.ndim != 2 or len(x) != 6 or not np.isfinite(x).all():
        raise ValueError("Six prompt anchors required")
    anchors = np.stack([x[0], x[1:].mean(0)])
    norm = np.linalg.norm(anchors, axis=1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Zero grouped prompt prototype")
    return anchors / norm


def select_binary_support(rows, quota, seed):
    if type(quota) is not int or quota < 1 or any(r["split"] != "train" for r in rows):
        raise ValueError("Binary support requires positive quota and official train")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate support ID")
    binary_labels([r["label"] for r in rows])
    # Cover fake subclasses approximately equally, remainder rotates by locked seed.
    order = sorted(range(1, 6), key=lambda c: digest(["binary-support-v1", seed, c]))
    quotas = {0: quota, **{c: quota // 5 + int(i < quota % 5) for i, c in enumerate(order)}}
    chosen, used = [], set()
    for label in range(6):
        selected = []
        for row in sorted(
            (r for r in rows if r["label"] == label),
            key=lambda r: digest(["binary-support-v1", seed, label, r["group_id"], r["id"]]),
        ):
            if len(selected) == quotas[label]:
                break
            if row["group_id"] not in used:
                used.add(row["group_id"])
                selected.append(row["id"])
        if len(selected) != quotas[label]:
            raise ValueError(f"Insufficient binary support source class {label}")
        chosen.extend(selected)
    return chosen


def features(v, t, method):
    raw = probe_features(v, t, "vtr_raw")  # Also validate finite unit embeddings.
    dim = v.shape[1]
    if method == "image":
        return raw[:, :dim]
    if method == "title":
        return raw[:, dim : 2 * dim]
    if method == "vt_raw":
        return raw[:, : 2 * dim]
    if method in {"vtr_raw", "vtr_block", "semantic_covariance"}:
        return raw
    raise ValueError("Unknown binary method")


def fit_binary(v, t, labels, method, c, image_anchors=None, title_anchors=None):
    y = np.asarray(labels)
    if set(y.tolist()) != {0, 1} or y.shape != (len(v),):
        raise ValueError("Aligned two-way support labels required")
    x = features(v, t, method)
    if method == "semantic_covariance":
        model = fit_semantic_covariance(v, t, y, c, image_anchors, title_anchors)
    elif method == "vtr_block":
        model, _ = fit_block_head(v, t, y, c, "block_rms_relation_half")
    else:
        model = fit_affine(x, y, c)
    if model["weight"].shape[0] == 1:
        # A binary log-odds d becomes two centered logits [-d/2,+d/2].
        model = dict(
            weight=np.concatenate([-model["weight"] / 2, model["weight"] / 2]),
            bias=np.concatenate([-model["bias"] / 2, model["bias"] / 2]),
            classes=model["classes"],
        )
    return {**model, "representation": np.asarray(method)}


def predict_binary(model, v, t):
    if not np.array_equal(model["classes"], [0, 1]):
        raise ValueError("Binary classifier mapping mismatch")
    method = str(model["representation"])
    z = predict_affine(model, features(v, t, method))
    branches = (
        branch_contributions(model, v, t)
        if method in {"vtr_raw", "vtr_block", "semantic_covariance"}
        else None
    )
    return dict(task="2way", logits=z, branches=branches, labels=LABELS)
