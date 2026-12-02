"""Support-labelled kernel memory. This is few-shot, never zero-shot."""

import numpy as np


def _features(v, t):
    v, t = np.asarray(v, dtype=np.float32), np.asarray(t, dtype=np.float32)
    if v.ndim != 2 or v.shape != t.shape or not len(v):
        raise ValueError("Aligned nonempty image/title features required")
    if any(
        not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5) for x in [v, t]
    ):
        raise ValueError("Unit finite features required")
    return v, t


class SupportMemory:
    def __init__(self, v, t, labels, ids):
        self.v, self.t = [x.copy() for x in _features(v, t)]
        y = np.asarray(labels)
        if (
            y.shape != (len(self.v),)
            or y.dtype.kind not in "iu"
            or set(y.tolist()) != set(range(6))
            or len(ids) != len(y)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Six-class support labels and unique aligned IDs required")
        self.labels, self.ids = y.copy(), list(ids)

    def scores(self, v, t, *, beta=5, modality="vt", query_ids=None):
        v, t = _features(v, t)
        if (
            v.shape[1] != self.v.shape[1]
            or not np.isfinite(beta)
            or beta <= 0
            or modality not in {"image", "vt"}
        ):
            raise ValueError("Invalid memory scoring settings")
        if query_ids is not None and (len(query_ids) != len(v) or set(query_ids) & set(self.ids)):
            raise ValueError("Support/query overlap or ID mismatch")
        similarity = v @ self.v.T
        if modality == "vt":
            similarity = (similarity + t @ self.t.T) / 2
        affinity = np.exp(-beta * (1 - np.clip(similarity, -1, 1)))
        means = np.stack([affinity[:, self.labels == c].mean(1) for c in range(6)], axis=1)
        posterior = means / means.sum(1, keepdims=True)
        return np.log(np.maximum(posterior, 1e-12))

    def predict(self, v, t, *, base_logits=None, weight=1, **kwargs):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Nonnegative residual weight required")
        scores = self.scores(v, t, **kwargs)
        if base_logits is None:
            return scores
        base = np.asarray(base_logits)
        if base.shape != scores.shape or not np.isfinite(base).all():
            raise ValueError("Base/memory logits mismatch")
        return base.copy() if weight == 0 else base + weight * scores
