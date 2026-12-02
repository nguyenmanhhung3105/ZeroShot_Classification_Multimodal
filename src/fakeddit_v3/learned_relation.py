"""Small support-only bilinear residuals; no backbone updates or evaluation labels."""

import numpy as np
import torch
from torch import nn

from .adaptation import probe_features
from .block_heads import branch_contributions
from .head_trials import predict_affine


class RelationResidual(nn.Module):
    def __init__(self, dim, classes, rank, kind):
        super().__init__()
        if dim < 1 or classes not in {2, 6} or rank < 1 or kind not in {"bilinear", "additive_square"}:
            raise ValueError("Explicit small two/six-way residual required")
        self.dim, self.classes, self.rank, self.kind = dim, classes, rank, kind
        self.left = nn.Linear(dim, rank, bias=False)
        self.right = nn.Linear(dim, rank, bias=False)
        self.output = nn.Linear(rank, classes)
        nn.init.normal_(self.left.weight, std=1.0)
        nn.init.normal_(self.right.weight, std=1.0)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.drop = nn.Dropout(0.1)
        self.register_buffer("image_mean", torch.zeros(dim))
        self.register_buffer("title_mean", torch.zeros(dim))
        self.register_buffer("image_scale", torch.ones(()))
        self.register_buffer("title_scale", torch.ones(()))

    def fit_scaling(self, v, t):
        with torch.no_grad():
            self.image_mean.copy_(v.mean(0))
            self.title_mean.copy_(t.mean(0))
            self.image_scale.copy_(v.std(0, unbiased=False).square().sum().sqrt().clamp_min(1e-6))
            self.title_scale.copy_(t.std(0, unbiased=False).square().sum().sqrt().clamp_min(1e-6))

    def forward(self, v, t):
        if v.shape != t.shape or v.ndim != 2 or v.shape[1] != self.dim:
            raise ValueError("Paired feature shape mismatch")
        a = self.drop(self.left((v - self.image_mean) / self.image_scale))
        b = self.drop(self.right((t - self.title_mean) / self.title_scale))
        phi = a * b if self.kind == "bilinear" else 0.5 * (a.square() + b.square())
        return self.output(phi / np.sqrt(self.rank))

    def predict(self, v, t):
        probe_features(v, t, "vtr_raw")
        self.eval()
        with torch.inference_mode():
            result = self(
                torch.tensor(np.asarray(v), dtype=torch.float32),
                torch.tensor(np.asarray(t), dtype=torch.float32),
            ).numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite relation residual")
        return result


def fit_residual(
    v,
    t,
    labels,
    teacher_logits,
    seed,
    *,
    kind,
    regularization,
    rank=8,
    epochs=120,
    lr=0.01,
    relation_permutation=None,
):
    probe_features(v, t, "vtr_raw")
    y = np.asarray(labels)
    teacher = np.asarray(teacher_logits)
    classes = len(np.unique(y))
    if (
        classes not in {2, 6}
        or not np.array_equal(np.unique(y), np.arange(classes))
        or y.shape != (len(v),)
        or teacher.shape != (len(v), classes)
        or not np.isfinite(teacher).all()
        or regularization <= 0
    ):
        raise ValueError("Aligned support labels/teacher scores required")
    if relation_permutation is None:
        relation_permutation = np.arange(len(v))
    if not np.array_equal(np.sort(relation_permutation), np.arange(len(v))):
        raise ValueError("Explicit support-only permutation required")
    a, b = torch.tensor(v, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.long)
    base = torch.tensor(teacher, dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = RelationResidual(v.shape[1], classes, rank, kind)
        model.fit_scaling(a, b)
        initial_left = model.left.weight.detach().clone()
        initial_right = model.right.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            delta = model(a, b[relation_permutation])
            parameter_penalty = model.output.weight.square().sum() + model.output.bias.square().sum()
            parameter_penalty += (
                (model.left.weight - initial_left).square().sum()
                + (model.right.weight - initial_right).square().sum()
            ) / model.dim
            loss = (
                nn.functional.cross_entropy(base + delta, target) + 0.5 * regularization * parameter_penalty
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite support residual loss")
            loss.backward()
            optimizer.step()
        return model.eval()


def predict_combined(base, residual, v, t):
    z = predict_affine(base, probe_features(v, t, "vtr_raw"))
    delta = residual.predict(v, t)
    contributions = branch_contributions(base, v, t)
    contributions[:, 2] += delta
    np.testing.assert_allclose(contributions.sum(1), z + delta, atol=1e-8)
    return dict(logits=z + delta, contributions=contributions, relation_residual=delta)


def residual_state(model):
    return {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}


def restore_residual(spec, state):
    with torch.random.fork_rng():
        model = RelationResidual(spec["dim"], spec["classes"], spec["rank"], spec["kind"])
        model.load_state_dict(
            {key: torch.from_numpy(np.asarray(value).copy()) for key, value in state.items()}, strict=True
        )
    return model.eval()
