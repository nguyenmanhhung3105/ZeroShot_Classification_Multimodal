"""Small support-trained feature adapters; inspired by MemeCLIP, not a reproduction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _inputs(v, t):
    a, b = np.asarray(v), np.asarray(t)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not len(a)
        or not a.shape[1]
        or any(
            not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
            for x in [a, b]
        )
    ):
        raise ValueError("Finite aligned unit image/title vectors required")
    return torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)


class AdapterClassifier(nn.Module):
    MODES = {"additive_cosine", "product_linear", "product_cosine", "frozen_adapter_product_cosine"}

    def __init__(self, dim, classes, rank, mode, scale):
        super().__init__()
        if (
            mode not in self.MODES
            or classes not in {2, 6}
            or not 0 < rank <= dim
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Explicit valid adapter architecture required")
        self.dim, self.classes, self.rank, self.mode, self.scale = dim, classes, rank, mode, scale
        self.image_adapter = nn.Sequential(
            nn.Linear(dim, rank, bias=False), nn.ReLU(), nn.Dropout(0.1), nn.Linear(rank, dim, bias=False)
        )
        self.title_adapter = nn.Sequential(
            nn.Linear(dim, rank, bias=False), nn.ReLU(), nn.Dropout(0.1), nn.Linear(rank, dim, bias=False)
        )
        for module in [self.image_adapter, self.title_adapter]:
            nn.init.zeros_(module[-1].weight)
            if mode == "frozen_adapter_product_cosine":
                module.requires_grad_(False)
        self.weight = nn.Parameter(F.normalize(torch.randn(3, classes, dim), dim=-1))

    def adapt(self, x, module):
        return F.normalize(x + 0.2 * module(x), dim=-1)

    def forward(self, v, t):
        a, b = self.adapt(v, self.image_adapter), self.adapt(t, self.title_adapter)
        weight = self.weight if self.mode == "product_linear" else F.normalize(self.weight, dim=-1)
        image, title = a @ weight[0].T, b @ weight[1].T
        if self.mode == "additive_cosine":
            # All weights active, same capacity; strictly additive across inputs.
            relation = 0.5 * (a @ weight[2].T + b @ weight[2].T)
        else:
            relation = F.normalize(a * b, dim=-1) @ weight[2].T
        contributions = self.scale * torch.stack([image, title, relation], dim=1) / 3
        return contributions.sum(1), contributions

    def predict(self, v, t):
        a, b = _inputs(v, t)
        if a.shape[1] != self.dim or self.training:
            raise ValueError("Eval mode and matching dimension required")
        with torch.inference_mode():
            logits, contributions = self(a, b)
        return dict(logits=logits.numpy(), contributions=contributions.numpy())


def fit_adapter(
    v, t, labels, image_anchors, title_anchors, seed, *, mode, rank, epochs, lr, weight_decay, scale
):
    """Only support features/labels; no evaluation data or labels accepted here."""
    a, b = _inputs(v, t)
    y = np.asarray(labels)
    ai, at = _inputs(image_anchors, title_anchors)
    classes = len(ai)
    if (
        y.shape != (len(a),)
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(classes))
        or ai.shape[1] != a.shape[1]
        or not isinstance(epochs, int)
        or epochs < 1
        or not np.isfinite([lr, weight_decay]).all()
        or lr <= 0
        or weight_decay < 0
    ):
        raise ValueError("Valid support labels, anchors and finite training budget required")
    spec = dict(dim=a.shape[1], classes=classes, rank=rank, mode=mode, scale=scale)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = AdapterClassifier(**spec)
        with torch.no_grad():
            model.weight[0].copy_(ai)
            model.weight[1].copy_(at)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
        )
        target = torch.tensor(y, dtype=torch.long)
        model.train()
        losses = []
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(a, b)
            loss = F.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite support objective")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return model.eval(), dict(
        spec=spec,
        seed=seed,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        loss=losses,
        relation_initialization="seeded random in product space; not a text prototype",
        fusion=[1 / 3, 1 / 3, 1 / 3],
        gate_trained=False,
    )


def restore_adapter(spec, state):
    with torch.random.fork_rng():
        model = AdapterClassifier(**spec)
        model.load_state_dict(
            {k: torch.from_numpy(np.asarray(v).copy()) for k, v in state.items()}, strict=True
        )
    return model.eval()
