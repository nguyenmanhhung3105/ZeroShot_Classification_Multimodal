"""Measured ambiguity and support-only pair specialists; no evaluation labels in inference."""

import itertools

import numpy as np

from .adaptation import probe_features
from .block_heads import fit_block_head
from .head_trials import log_softmax, predict_affine

PAIRS = list(itertools.combinations(range(6), 2))


def ambiguity_report(logits, labels):
    z, y = np.asarray(logits, dtype=float), np.asarray(labels)
    if z.ndim != 2 or z.shape != (len(y), 6) or not np.isfinite(z).all() or not np.isin(y, range(6)).all():
        raise ValueError("Aligned finite six-class scores and labels required")
    order = np.argsort(-z, axis=1, kind="stable")
    correct = order[:, 0] == y
    margin = z[np.arange(len(z)), order[:, 0]] - z[np.arange(len(z)), order[:, 1]]
    p = np.exp(log_softmax(z))
    entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(1)
    # Equal-sized rank bins are descriptive, never a gate fitted on dev labels.
    bins = []
    ranked = np.argsort(margin, kind="stable")
    for k, ix in enumerate(np.array_split(ranked, 4)):
        bins.append(
            dict(
                quartile=k + 1,
                count=len(ix),
                error_rate=float((~correct[ix]).mean()),
                margin_min=float(margin[ix].min()),
                margin_max=float(margin[ix].max()),
            )
        )
    return dict(
        count=len(z),
        errors=int((~correct).sum()),
        gold_rank_counts=np.bincount(np.argmax(order == y[:, None], axis=1) + 1, minlength=7)[1:].tolist(),
        wrong_with_gold_below_top2=int(np.sum((~correct) & (order[:, 1] != y))),
        top2_accuracy=float(np.mean(np.any(order[:, :2] == y[:, None], axis=1))),
        wrong_with_gold_in_top2=int(np.sum((~correct) & (order[:, 1] == y))),
        correct_mean_margin=float(margin[correct].mean()) if correct.any() else None,
        wrong_mean_margin=float(margin[~correct].mean()) if (~correct).any() else None,
        correct_mean_entropy=float(entropy[correct].mean()) if correct.any() else None,
        wrong_mean_entropy=float(entropy[~correct].mean()) if (~correct).any() else None,
        margin_bins=bins,
        interpretation="Association, not proof that indecision causes errors",
    )


def pair_model(v, t, y, c=100):
    weights, bias = [], []
    y = np.asarray(y)
    for a, b in PAIRS:
        ix = np.isin(y, [a, b])
        model, _ = fit_block_head(v[ix], t[ix], y[ix], c, "block_rms_relation_half")
        if not np.array_equal(model["classes"], [a, b]):
            raise ValueError("Specialist class mapping mismatch")
        weights.append(model["weight"][0])
        bias.append(model["bias"][0])
    return dict(pair_weight=np.asarray(weights), pair_bias=np.asarray(bias))


def pair_logits(model, v, t):
    return probe_features(v, t, "vtr_raw") @ model["pair_weight"].T + model["pair_bias"]


def pair_class_scores(pair_scores, kind):
    out = np.zeros((len(pair_scores), 6))
    if kind == "wins":
        values = np.tanh(pair_scores / 2) / 2
    elif kind == "logodds":
        values = pair_scores
    else:
        raise ValueError("Unknown pair aggregation")
    for k, (a, b) in enumerate(PAIRS):
        out[:, a] -= values[:, k] / 5
        out[:, b] += values[:, k] / 5
    return out


def fit_specialists(v, t, y, folds, base_c=100):
    """OOF scores calibrate binary specialists and gate scales using support only."""
    n = len(v)
    folds = np.asarray(folds)
    y = np.asarray(y)
    if n != len(t) or y.shape != (n,) or folds.shape != (n,) or len(set(folds.tolist())) < 2:
        raise ValueError("Aligned support and explicit folds required")
    oof_base = np.zeros((n, 6))
    oof_pair = np.zeros((n, 15))
    for fold in sorted(set(folds.tolist())):
        held = folds == fold
        base, _ = fit_block_head(v[~held], t[~held], y[~held], base_c, "block_rms_relation_half")
        model = pair_model(v[~held], t[~held], y[~held], base_c)
        oof_base[held] = predict_affine(base, probe_features(v[held], t[held], "vtr_raw"))
        oof_pair[held] = pair_logits(model, v[held], t[held])
    temperature = []
    for k, (a, b) in enumerate(PAIRS):
        keep = np.isin(y, [a, b])
        target = (y[keep] == b).astype(float)
        candidates = [0.5, 1.0, 2.0, 4.0]
        losses = [
            np.mean(np.logaddexp(0, oof_pair[keep, k] / q) - target * oof_pair[keep, k] / q)
            for q in candidates
        ]
        temperature.append(candidates[int(np.argmin(losses))])
    model = pair_model(v, t, y, base_c)
    model["temperature"] = np.asarray(temperature)
    ranked = np.sort(oof_base, axis=1)
    model["median_oof_margin"] = np.asarray(np.median(ranked[:, -1] - ranked[:, -2]))
    std = max(float(oof_base.std(1).mean()), 1e-6)
    for kind in ["wins", "logodds"]:
        agg = pair_class_scores(oof_pair / model["temperature"], kind)
        model[f"scale_{kind}"] = np.asarray(std / max(float(agg.std(1).mean()), 1e-6))
    return model, dict(base=oof_base, pair=oof_pair, folds=folds)


def refine_scores(base, specialist_scores, model, *, mode, weight, gate="all"):
    if not 0 <= weight <= 1 or gate not in {"all", "median"}:
        raise ValueError("Invalid refinement settings")
    z = np.asarray(base, dtype=float)
    s = np.asarray(specialist_scores, dtype=float) / model["temperature"]
    if z.shape != (len(z), 6) or s.shape != (len(z), 15):
        raise ValueError("Aligned six-class and fifteen pair scores required")
    if mode in {"wins", "logodds"}:
        return (1 - weight) * z + weight * float(model[f"scale_{mode}"]) * pair_class_scores(s, mode)
    if mode != "top2":
        raise ValueError("Unknown refinement mode")
    result = z.copy()
    order = np.argsort(-z, axis=1, kind="stable")
    lookup = {p: k for k, p in enumerate(PAIRS)}
    for i, (first, second) in enumerate(order[:, :2]):
        if gate == "median" and z[i, first] - z[i, second] > float(model["median_oof_margin"]):
            continue
        a, b = sorted([int(first), int(second)])
        new_difference = (1 - weight) * (z[i, b] - z[i, a]) + weight * s[i, lookup[(a, b)]]
        middle = (z[i, a] + z[i, b]) / 2
        result[i, a] = middle - new_difference / 2
        result[i, b] = middle + new_difference / 2
    return result
