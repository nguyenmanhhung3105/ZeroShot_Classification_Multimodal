"""Small six-class heads over frozen shared features. No evaluation labels in predict."""

import math

import numpy as np
import torch
from torch import nn

from .common import exclusive_output, read_json, safe_path, seal_files, verify_files, write_json

METHODS = ("image", "title", "concat_vt", "concat_vtr", "fixed", "gated", "fixed_capacity")
EXPERIMENTAL_METHODS = ("gated_uniform", "fixed_aux", "gated_regularized")


def relation(v, t):
    return torch.cat(((v - t).abs(), v * t, (v * t).sum(-1, keepdim=True)), dim=-1)


class HeadModel(nn.Module):
    def __init__(self, dim, method, dropout=0.1):
        super().__init__()
        if method not in METHODS + EXPERIMENTAL_METHODS or dim < 1:
            raise ValueError("Invalid head configuration")
        self.dim = dim
        self.method = method
        self.dropout = dropout
        rdim = 2 * dim + 1
        self.drop = nn.Dropout(dropout)
        if method in METHODS[:4]:
            self.head = nn.Linear(
                {"image": dim, "title": dim, "concat_vt": 2 * dim, "concat_vtr": 4 * dim + 1}[method], 6
            )
        else:
            self.image = nn.Linear(dim, 6)
            self.title = nn.Linear(dim, 6)
            if method == "fixed_capacity":
                gate_params = (rdim + 1) * 32 + 33 * 3
                width = math.ceil((6 * (rdim + 1) + gate_params - 6) / (rdim + 7))
                self.rel = nn.Sequential(
                    nn.Linear(rdim, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 6)
                )
            else:
                self.rel = nn.Linear(rdim, 6)
            if method in {"gated", "gated_uniform", "gated_regularized"}:
                self.gate = nn.Sequential(
                    nn.Linear(rdim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 3)
                )
                if method != "gated":
                    nn.init.zeros_(self.gate[-1].weight)
                    nn.init.zeros_(self.gate[-1].bias)

    def forward(self, v, t):
        if v.ndim != 2 or v.shape != t.shape or v.shape[1] != self.dim:
            raise ValueError("Feature shape mismatch")
        r = relation(v, t)
        if self.method in METHODS[:4]:
            x = {
                "image": v,
                "title": t,
                "concat_vt": torch.cat((v, t), -1),
                "concat_vtr": torch.cat((v, t, r), -1),
            }[self.method]
            return dict(logits=self.head(self.drop(x)), alpha=None, branches=None)
        branches = torch.stack(
            (self.image(self.drop(v)), self.title(self.drop(t)), self.rel(self.drop(r))), dim=1
        )
        alpha = (
            self.gate(r).softmax(-1)
            if hasattr(self, "gate")
            else torch.full((len(v), 3), 1 / 3, device=v.device)
        )
        return dict(logits=(alpha[:, :, None] * branches).sum(1), alpha=alpha, branches=branches)

    def predict(self, v, t):
        self.eval()
        with torch.inference_mode():
            out = self(
                torch.as_tensor(np.asarray(v), dtype=torch.float32),
                torch.as_tensor(np.asarray(t), dtype=torch.float32),
            )
        return {k: x.cpu().numpy() if x is not None else None for k, x in out.items()}


def fit_head(v, t, labels, method, seed, *, epochs=200, lr=0.001, weight_decay=0.001, batch_size=64):
    v = np.asarray(v, dtype=np.float32)
    t = np.asarray(t, dtype=np.float32)
    labels = np.asarray(labels)
    if v.ndim != 2 or v.shape != t.shape or len(labels) != len(v) or not len(v):
        raise ValueError("Invalid support arrays")
    if not np.isfinite(v).all() or not np.isfinite(t).all() or not np.isin(labels, np.arange(6)).all():
        raise ValueError("Invalid support values")
    if labels.dtype.kind not in "iu" or epochs < 1 or batch_size < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid training config")
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = HeadModel(v.shape[1], method)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        a = torch.from_numpy(v)
        b = torch.from_numpy(t)
        y = torch.from_numpy(labels.astype(np.int64))
        for _ in range(epochs):
            for indices in torch.randperm(len(y)).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                out = model(a[indices], b[indices])
                loss = nn.functional.cross_entropy(out["logits"], y[indices])
                if method in {"fixed_aux", "gated_regularized"}:
                    # Support labels only. Each branch receives a direct training signal.
                    auxiliary = nn.functional.cross_entropy(
                        out["branches"].reshape(-1, 6), y[indices].repeat_interleave(3)
                    )
                    loss = loss + 0.3 * auxiliary
                if method == "gated_regularized":
                    alpha = out["alpha"]
                    loss = loss + 0.1 * (alpha * (alpha.clamp_min(1e-12).log() + math.log(3))).sum(-1).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite support loss")
                loss.backward()
                optimizer.step()
        model.eval()
    return model


def save_head(model, folder, metadata=None):
    with exclusive_output(folder) as stage:
        np.savez_compressed(
            stage / "weights.npz", **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        )
        write_json(
            stage / "model.json",
            dict(dim=model.dim, method=model.method, dropout=model.dropout, metadata=metadata or {}),
        )
        seal_files(stage)


def load_head(folder):
    folder = safe_path(folder)
    verify_files(folder)
    spec = read_json(folder / "model.json")
    model = HeadModel(spec["dim"], spec["method"], spec["dropout"])
    with np.load(folder / "weights.npz", allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k].copy()) for k in weights.files}, strict=True)
    return model.eval()
