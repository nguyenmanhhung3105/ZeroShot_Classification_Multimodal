"""Pinned six-way reference-adapted zero-shot scorer for intervention studies."""

from pathlib import Path

import numpy as np

from .common import file_hash, read_json
from .workflow import feature_block
from .zero_adapt import predict_refined_memory


class RefinedZeroHead:
    def __init__(self, state, reference, assignments, *, reference_weights=None, refined_weight=0.25):
        self.state = state
        self.reference = reference
        self.assignments = assignments
        self.reference_weights = reference_weights
        self.refined_weight = refined_weight

    def predict(self, v, t):
        result = predict_refined_memory(
            v,
            t,
            self.state,
            self.reference,
            self.assignments,
            reference_weights=self.reference_weights,
            refined_weight=self.refined_weight,
        )
        scores = result["scores"]
        # Equivalent decision logits. No assertion of calibrated confidence.
        logits = np.log(np.maximum(scores, np.finfo(float).tiny))
        return dict(
            logits=logits,
            scores=scores,
            score_units="log_uncalibrated_decision_score",
            estimator_contributions=np.stack(
                [
                    (1 - self.refined_weight) * result["original_scores"],
                    self.refined_weight * result["refined_scores"],
                ],
                axis=1,
            ),
        )


def load_refined_head(config_path, dataset):
    """Reject changed state/cache/teacher and restore reference order before scoring."""
    config = read_json(config_path)
    if (
        config.get("version") not in {"zero_candidate_v2", "zero_candidate_v3"}
        or config.get("test_opened") is not False
    ):
        raise ValueError("Pinned test-closed v2/v3 candidate required")
    spec = config["six_way"]
    fixed = dict(
        image_weight=0.75,
        title_weight=0.25,
        memory_weight=0.25,
        proxy_temperature=0.04,
        top_k_per_class=50,
        memory_beta=30,
        memory_cosine_blend=0.5,
        memory_score_scale=100,
        refinement_temperature=0.01,
        refinement_steps=3,
        refinement_damping=0.5,
        refinement_density_weight=0.75,
        refined_score_scale=100,
    )
    if any(spec.get(key) != value for key, value in fixed.items()):
        raise ValueError("Unsupported reference recipe; configuration would not match predictor")
    for pathkey, hashkey in [("state", "state_sha256"), ("refinement_state", "refinement_state_sha256")]:
        if file_hash(spec[pathkey]) != spec[hashkey]:
            raise ValueError("Candidate state checksum mismatch")
    reference = feature_block(dataset, Path(spec["reference_cache"]), "train")
    reference.pop("labels")
    if reference["fingerprint"] != spec["reference_fingerprint"]:
        raise ValueError("Reference fingerprint mismatch")
    with np.load(spec["state"]) as state:
        old = dict(state)
    with np.load(spec["refinement_state"]) as state:
        ix = state["reference_indices"]
        assignments = state["assignments"]
        if not np.array_equal(state["teacher_anchors"], old["teacher_anchors"]):
            raise ValueError("Teacher mismatch")
    if (
        ix.ndim != 1
        or ix.dtype.kind not in "iu"
        or len(np.unique(ix)) != len(ix)
        or (ix < 0).any()
        or (ix >= len(reference["ids"])).any()
    ):
        raise ValueError("Invalid reference order")
    x = np.concatenate([np.sqrt(0.75) * reference["v"], np.sqrt(0.25) * reference["t"]], axis=1).astype(float)
    weights = None
    if config["version"] == "zero_candidate_v3":
        if file_hash(spec["hub_state"]) != spec["hub_state_sha256"] or spec.get("hub_power") != 0.5:
            raise ValueError("Hub correction contract mismatch")
        with np.load(spec["hub_state"]) as hub:
            values = hub["hub_log_mass"]
        if values.shape != (len(reference["ids"]),) or not np.isfinite(values).all():
            raise ValueError("Invalid hub state")
        weights = np.exp(-0.5 * (values[ix] - values[ix].mean()))
    expected = 0.5 if config["version"] == "zero_candidate_v3" else 0.25
    if spec.get("final_refined_weight") != expected:
        raise ValueError("Fixed mixture contract mismatch")
    return RefinedZeroHead(old, x[ix], assignments, reference_weights=weights, refined_weight=expected)


class RepairedMemoryHead:
    """Six-way v4 with refined-margin memory; labels never enter inference."""

    def __init__(self, state):
        self.state = state

    def predict(self, v, t):
        from .zero_adapt import predict_proxy_memory

        result = predict_proxy_memory(v, t, self.state, memory_weight=0.5, memory_count=200)
        score = result["scores"]
        return dict(
            logits=np.log(np.maximum(score, np.finfo(float).tiny)),
            scores=score,
            estimator_contributions=np.stack(
                [0.5 * result["proxy_scores"], 0.5 * result["memory_scores"]], axis=1
            ),
            score_units="log_uncalibrated_decision_score",
        )


def load_repaired_head(config_path):
    config = read_json(config_path)
    if config.get("version") != "zero_candidate_v4" or config.get("test_opened") is not False:
        raise ValueError("Pinned test-closed v4 candidate required")
    spec = config["six_way"]
    fixed = dict(
        image_weight=0.75,
        title_weight=0.25,
        memory_count=200,
        memory_weight=0.5,
        memory_beta=30,
        memory_cosine_blend=0.5,
        memory_score_scale=100,
        proxy_temperature=0.04,
    )
    if any(spec.get(k) != v for k, v in fixed.items()):
        raise ValueError("Unsupported repaired memory recipe")
    if file_hash(spec["state"]) != spec["state_sha256"]:
        raise ValueError("Repaired memory checksum mismatch")
    with np.load(spec["state"]) as state:
        values = dict(state)
    return RepairedMemoryHead(values)
