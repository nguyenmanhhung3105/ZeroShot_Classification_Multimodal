"""Source-pair auxiliary training; source identity is not semantic consistency or truth."""

import numpy as np
import torch
from scipy.special import logsumexp
from torch import nn

from .adaptation import probe_features
from .learned_relation import RelationResidual
from .relations import derangement


class PairAuxiliary(RelationResidual):
    def __init__(self, dim, classes, rank):
        super().__init__(dim, classes, rank, "bilinear")
        self.pair_output = nn.Linear(rank, 1)
        nn.init.zeros_(self.pair_output.weight)
        nn.init.zeros_(self.pair_output.bias)

    def latent(self, v, t):
        a = self.drop(self.left((v - self.image_mean) / self.image_scale))
        b = self.drop(self.right((t - self.title_mean) / self.title_scale))
        return a * b / np.sqrt(self.rank)

    def forward(self, v, t):
        return self.output(self.latent(v, t))


def fit_auxiliary(
    v,
    t,
    labels,
    teacher,
    groups,
    seed,
    *,
    mode,
    regularization,
    rank=8,
    epochs=120,
    lr=0.01,
    auxiliary_weight=0.25,
):
    probe_features(v, t, "vtr_raw")
    y, teacher = np.asarray(labels), np.asarray(teacher)
    classes = len(np.unique(y))
    if (
        classes not in {2, 6}
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(classes))
        or teacher.shape != (len(v), classes)
        or not np.isfinite(teacher).all()
        or len(groups) != len(v)
        or mode not in {"none", "source_pair", "random_target_control"}
        or regularization <= 0
        or auxiliary_weight < 0
        or epochs < 1
    ):
        raise ValueError("Finite support-only labels, teacher and explicit auxiliary mode required")
    swaps = [derangement(groups, seed + i) for i in range(4)]
    rng = np.random.default_rng(seed)
    binary = np.r_[np.ones(len(v)), np.zeros(len(v))].astype(np.float32)
    if mode == "random_target_control":
        binary = binary[rng.permutation(len(binary))]
    a, b = [torch.tensor(x, dtype=torch.float32) for x in [v, t]]
    target = torch.tensor(y, dtype=torch.long)
    pair_target = torch.tensor(binary)
    base = torch.tensor(teacher, dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = PairAuxiliary(v.shape[1], classes, rank)
        model.fit_scaling(a, b)
        initial = [model.left.weight.detach().clone(), model.right.weight.detach().clone()]
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            latent = model.latent(a, b)
            classification = nn.functional.cross_entropy(base + model.output(latent), target)
            negative = model.latent(a, b[swaps[epoch % len(swaps)]])
            pair_logits = model.pair_output(torch.cat([latent, negative])).ravel()
            auxiliary = nn.functional.binary_cross_entropy_with_logits(pair_logits, pair_target)
            penalty = sum(
                p.square().sum() for head in [model.output, model.pair_output] for p in head.parameters()
            )
            penalty += (
                (model.left.weight - initial[0]).square().sum()
                + (model.right.weight - initial[1]).square().sum()
            ) / model.dim
            loss = classification + (0 if mode == "none" else auxiliary_weight) * auxiliary
            loss += 0.5 * regularization * penalty
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite auxiliary objective")
            loss.backward()
            optimizer.step()
            losses.append([float(classification.detach()), float(auxiliary.detach())])
    return model.eval(), dict(
        mode=mode,
        permutations=[x.tolist() for x in swaps],
        pair_targets=binary.tolist(),
        final_losses=losses[-1],
        pair_target_meaning="original source pairing, NOT semantic match or Real/Fake",
    )


def restore_auxiliary(spec, state):
    with torch.random.fork_rng():
        model = PairAuxiliary(spec["dim"], spec["classes"], spec["rank"])
        model.load_state_dict(
            {k: torch.from_numpy(np.asarray(v).copy()) for k, v in state.items()}, strict=True
        )
    return model.eval()


def descriptor_interaction(v, t, image, title, *, task, shuffled=False, beta=30):
    """Joint versus independent descriptor pooling; no mismatch-to-Fake assumption."""
    probe_features(v, t, "vtr_raw")
    image, title = np.asarray(image), np.asarray(title)
    if (
        task not in {"2way", "6way"}
        or beta <= 0
        or image.ndim != 3
        or image.shape != title.shape
        or image.shape[0] != 6
        or image.shape[2] != v.shape[1]
        or any(
            not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-5)
            for x in [image, title]
        )
    ):
        raise ValueError("Aligned finite unit six-class descriptors required")
    si = np.einsum("nd,cpd->ncp", v, image)
    st = np.einsum("nd,cpd->ncp", t, title)
    if shuffled:
        st = np.roll(st, 1, axis=-1)
    if task == "2way":
        # Normalize the number of descriptors in each group; no 5x Fake mass bonus.
        pairs = [
            (si[:, :1].reshape(len(v), -1), st[:, :1].reshape(len(v), -1)),
            (si[:, 1:].reshape(len(v), -1), st[:, 1:].reshape(len(v), -1)),
        ]
    else:
        pairs = [(si[:, c], st[:, c]) for c in range(6)]
    values = []
    for a, b in pairs:

        def pool(x):
            return (logsumexp(beta * x, axis=-1) - np.log(x.shape[-1])) / beta

        values.append(pool(0.75 * a + 0.25 * b) - 0.75 * pool(a) - 0.25 * pool(b))
    delta = np.stack(values, axis=1)
    return delta - delta.mean(1, keepdims=True)
