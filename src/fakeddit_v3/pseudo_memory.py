"""Label-free reference selection and density scoring for frozen paired features."""

import numpy as np
from scipy.special import logsumexp


def select_diverse(features, teacher, *, count=50, pool=500, penalty=0.2):
    """Select high-margin references while penalizing redundancy, without task labels."""
    x, z = np.asarray(features, dtype=float), np.asarray(teacher, dtype=float)
    if (
        x.ndim != 2
        or z.ndim != 2
        or len(x) != len(z)
        or z.shape[1] not in (2, 6)
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        or type(count) is not int
        or type(pool) is not int
        or not 0 < count <= pool <= len(x)
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("Aligned unit features, teacher scores and valid selection budget required")
    indices = []
    for c in range(z.shape[1]):
        other = z.copy()
        other[:, c] = -np.inf
        margin = z[:, c] - other.max(1)
        candidates = np.argsort(-margin, kind="stable")[:pool]
        confidence = (margin[candidates] - margin[candidates].min()) / max(
            float(np.ptp(margin[candidates])), 1e-12
        )
        similarity = x[candidates] @ x[candidates].T
        selected = []
        redundancy = np.zeros(pool)
        for _ in range(count):
            objective = confidence - penalty * redundancy
            objective[selected] = -np.inf
            chosen = int(objective.argmax())
            selected.append(chosen)
            redundancy = np.maximum(redundancy, similarity[:, chosen])
        indices.append(candidates[selected])
    return np.array(indices)


def memory_density(query, reference, assignments, *, beta=30):
    """Weighted kernel log density, normalized per class; no query-batch fitting."""
    q, x, p = [np.asarray(a, dtype=float) for a in [query, reference, assignments]]
    if (
        q.ndim != 2
        or x.ndim != 2
        or q.shape[1] != x.shape[1]
        or p.ndim != 2
        or p.shape[0] != len(x)
        or p.shape[1] not in (2, 6)
        or not all(np.isfinite(a).all() for a in [q, x, p])
        or (p < 0).any()
        or (p.sum(0) <= 0).any()
        or not np.isfinite(beta)
        or beta <= 0
    ):
        raise ValueError("Finite aligned features and positive class assignment mass required")
    logweight = np.full_like(p, -np.inf)
    np.log(p, out=logweight, where=p > 0)
    # Bound temporary allocations for full reference pools.
    output = []
    norm = np.log(p.sum(0))
    for start in range(0, len(q), 64):
        similarity = beta * (q[start : start + 64] @ x.T)
        output.append(
            np.stack(
                [logsumexp(similarity + logweight[:, c], axis=1) - norm[c] for c in range(p.shape[1])], axis=1
            )
            / beta
        )
    return np.concatenate(output, axis=0)
