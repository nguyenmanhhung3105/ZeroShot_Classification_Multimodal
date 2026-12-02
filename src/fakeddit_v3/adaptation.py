"""Support-fitted feature scaling controls; original unit embeddings stay unchanged."""

import numpy as np
import torch
from torch import nn

METHODS = (
    "raw_vtr_mlp",
    "center_vtr_linear",
    "standard_vt_linear",
    "standard_vtr_linear",
    "standard_vtr_mlp",
    "standard_fixed",
)


def probe_features(v, t, kind):
    """Explicit paired feature scales for six-way L-BFGS controls."""
    v, t = np.asarray(v, dtype=np.float64), np.asarray(t, dtype=np.float64)
    if (
        v.ndim != 2
        or v.shape != t.shape
        or not len(v)
        or any(
            not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
            for x in [v, t]
        )
    ):
        raise ValueError("Aligned unit embeddings required")
    if kind == "vt_unit":
        return np.concatenate([v, t], 1) / np.sqrt(2)
    if kind not in {"vtr_raw", "vtr_unit"}:
        raise ValueError("Unknown feature scale control")
    x = np.concatenate([v, t, np.abs(v - t), v * t, (v * t).sum(1, keepdims=True)], 1)
    return x if kind == "vtr_raw" else x / np.linalg.norm(x, axis=1, keepdims=True)


def blocks(v, t):
    return [v, t, (v - t).abs(), v * t, (v * t).sum(-1, keepdim=True)]


class AdaptedHead(nn.Module):
    def __init__(self, dim, method):
        super().__init__()
        if method not in METHODS or dim < 1:
            raise ValueError("Unknown scaling control")
        self.dim, self.method = dim, method
        width = 2 * dim if method == "standard_vt_linear" else 4 * dim + 1
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.drop = nn.Dropout(0.1)
        if method == "standard_fixed":
            self.image, self.title, self.rel = nn.Linear(dim, 6), nn.Linear(dim, 6), nn.Linear(2 * dim + 1, 6)
        elif method.endswith("_mlp"):
            self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 6))
        else:
            self.head = nn.Linear(width, 6)

    def raw(self, v, t):
        if v.ndim != 2 or v.shape != t.shape or v.shape[1] != self.dim:
            raise ValueError("Feature shape mismatch")
        parts = blocks(v, t)
        return parts[:2] if self.method == "standard_vt_linear" else parts

    def fit_scaling(self, v, t):
        """Only call with the selected support. No running statistics in forward."""
        parts = self.raw(v, t)
        if self.method.startswith("raw_"):
            return
        with torch.no_grad():
            self.mean.copy_(torch.cat([x.mean(0) for x in parts]))
            if self.method.startswith("standard_"):
                scales = []
                for x in parts:
                    std = x.std(0, unbiased=False)
                    floor = max(float(std.median()) * 0.1, 1e-6)
                    scales.append(std.clamp_min(floor))
                self.scale.copy_(torch.cat(scales))

    def forward(self, v, t):
        # Cosine is computed on original unit embeddings, before any standardization.
        x = (torch.cat(self.raw(v, t), -1) - self.mean) / self.scale
        if self.method == "standard_fixed":
            branches = torch.stack(
                [
                    self.image(self.drop(x[:, : self.dim])),
                    self.title(self.drop(x[:, self.dim : 2 * self.dim])),
                    self.rel(self.drop(x[:, 2 * self.dim :])),
                ],
                1,
            )
            alpha = torch.full((len(v), 3), 1 / 3, device=v.device)
            return dict(logits=branches.mean(1), branches=branches, alpha=alpha)
        return dict(logits=self.head(self.drop(x)), branches=None, alpha=None)

    def predict(self, v, t):
        self.eval()
        with torch.inference_mode():
            out = self(torch.as_tensor(v, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32))
        return {k: x.numpy() if x is not None else None for k, x in out.items()}


def fit(v, t, labels, method, seed, *, lr, weight_decay, epochs=200, batch_size=64):
    a, b = torch.as_tensor(v, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32)
    original_labels = torch.as_tensor(labels)
    if original_labels.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
        raise ValueError("Integer support labels required")
    y = original_labels.long()
    if (
        a.ndim != 2
        or a.shape != b.shape
        or y.shape != (len(a),)
        or not len(a)
        or not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
        or not torch.isin(y, torch.arange(6)).all()
    ):
        raise ValueError("Invalid support arrays")
    if (
        epochs < 1
        or batch_size < 1
        or lr <= 0
        or weight_decay < 0
        or any(not torch.allclose(x.norm(dim=1), torch.ones(len(x)), atol=1e-5) for x in [a, b])
    ):
        raise ValueError("Unit support features and positive training budget required")
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = AdaptedHead(a.shape[1], method)
        model.fit_scaling(a, b)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            for ix in torch.randperm(len(y)).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(a[ix], b[ix])["logits"], y[ix])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
        return model.eval()


def fold_linear(model):
    """Absorb support affine scaling into linear weights for inference only."""
    from .models import HeadModel

    if model.training or (not model.method.endswith("_linear") and model.method != "standard_fixed"):
        raise ValueError("An evaluated linear head is required for folding")
    method = (
        "fixed"
        if model.method == "standard_fixed"
        else "concat_vt"
        if model.method == "standard_vt_linear"
        else "concat_vtr"
    )
    with torch.random.fork_rng(), torch.no_grad():
        folded = HeadModel(model.dim, method)
        if method == "fixed":
            pairs = [
                (model.image, folded.image, slice(0, model.dim)),
                (model.title, folded.title, slice(model.dim, 2 * model.dim)),
                (model.rel, folded.rel, slice(2 * model.dim, None)),
            ]
        else:
            pairs = [(model.head, folded.head, slice(None))]
        for source, target, part in pairs:
            weight = source.weight / model.scale[part]
            target.weight.copy_(weight)
            target.bias.copy_(source.bias - weight @ model.mean[part])
    return folded.eval()


def to_fixed_branches(model):
    """Export a folded linear VTR classifier as exactly equivalent three-branch fusion."""
    from .models import HeadModel

    folded = fold_linear(model)
    if folded.method == "fixed":
        return folded
    if folded.method != "concat_vtr":
        raise ValueError("Image, title and relation coefficients required")
    with torch.random.fork_rng(), torch.no_grad():
        target = HeadModel(model.dim, "fixed")
        for head, part in [
            (target.image, slice(0, model.dim)),
            (target.title, slice(model.dim, 2 * model.dim)),
            (target.rel, slice(2 * model.dim, None)),
        ]:
            head.weight.copy_(3 * folded.head.weight[:, part])
            # Equal allocation of the shared intercept is a declared convention.
            head.bias.copy_(folded.head.bias)
    return target.eval()
