"""Explicit batch-context zero-shot inference. No evaluation labels enter prediction."""

from pathlib import Path

import numpy as np
from scipy.special import softmax

from .adaptation import probe_features
from .binary import group_anchors
from .common import file_hash, read_json
from .legacy_fusion import batch_stata
from .refined_head import load_refined_head, load_repaired_head
from .zero_demo import FrozenPromptHead
from .zeroshot import load_prototypes


class ContextualZeroHead:
    def __init__(
        self,
        prior,
        anchors,
        task,
        *,
        batch_size=75,
        likelihood_temperature=50,
        fusion_head=None,
        context_weight=1.0,
    ):
        if task not in {"2way", "6way"}:
            raise ValueError("Independent binary or six-way task required")
        self.prior = prior
        self.anchors = np.asarray(anchors)
        if (
            self.anchors.ndim != 2
            or len(self.anchors) != (2 if task == "2way" else 6)
            or not np.isfinite(self.anchors).all()
            or not np.allclose(np.linalg.norm(self.anchors, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Unit prototypes must match task")
        self.task = task
        self.batch_size = batch_size
        self.likelihood_temperature = likelihood_temperature
        if not np.isfinite(context_weight) or not 0 <= context_weight <= 1:
            raise ValueError("Convex context weight required")
        self.fusion_head = fusion_head
        self.context_weight = context_weight

    def predict_batch(self, v, t, *, grouping_seed=11):
        probe_features(v, t, "vtr_raw")
        q = np.concatenate([np.sqrt(0.75) * v, np.sqrt(0.25) * t], axis=1).astype(float)
        if self.task == "2way":
            prior = softmax(100 * (q @ self.anchors.T), axis=1)
        else:
            prior = self.prior.predict(v, t)["scores"]
        state = batch_stata(
            q,
            self.anchors,
            grouping_seed,
            batch_size=self.batch_size,
            class_prior=prior,
            likelihood_temperature=self.likelihood_temperature,
        )
        p = state["posterior"]
        posterior = p
        if self.fusion_head is not None:
            decision_base = self.fusion_head.predict(v, t)["scores"]
            p = (1 - self.context_weight) * decision_base + self.context_weight * p
        return dict(
            logits=np.log(np.maximum(np.asarray(p, dtype=float), np.finfo(float).tiny)),
            scores=p,
            prior_scores=state["prior"],
            posterior_scores=posterior,
            reference_scores=decision_base if self.fusion_head is not None else None,
            groups=state["groups"],
            fallback_rows=state["fallback_rows"],
            context_samples=len(v),
            task=self.task,
            regime="transductive_zero_shot",
            score_units="log_uncalibrated_decision_score",
        )

    def predict_pair(self, v, t, context_v, context_t, *, grouping_seed=11):
        if len(v) != 1 or len(t) != 1:
            raise ValueError("One target pair and explicit fixed context required")
        result = self.predict_batch(
            np.concatenate([v, context_v]), np.concatenate([t, context_t]), grouping_seed=grouping_seed
        )
        return dict(
            logits=result["logits"][0],
            scores=result["scores"][0],
            prior_scores=result["prior_scores"][0],
            posterior_scores=result["posterior_scores"][0],
            reference_scores=None if result["reference_scores"] is None else result["reference_scores"][0],
            context_samples=result["context_samples"],
            context_group=int(result["groups"][0]),
            adaptation_status="fallback_no_context" if 0 in result["fallback_rows"] else "adapted",
            score_units=result["score_units"],
            task=self.task,
        )


def load_context_head(config_path, task):
    config = read_json(config_path)
    if (
        config.get("version") not in {"zero_context_candidate_v1", "zero_context_candidate_v2"}
        or config.get("test_opened") is not False
    ):
        raise ValueError("Pinned test-closed contextual zero configuration required")
    if task not in {"2way", "6way"}:
        raise ValueError("Unsupported task")
    spec = config["tasks"][task]
    if (
        spec.get("geometry", "paired") != "paired"
        or spec.get("neighbors", 3) != 3
        or spec.get("max_iter", 10) != 10
        or spec["batch_size"] != (150 if task == "2way" else 75)
        or spec["likelihood_temperature"] != (50 if task == "2way" else 25)
    ):
        raise ValueError("Unsupported fixed context recipe")
    expected_weight = 0.1 if config["version"] == "zero_context_candidate_v2" and task == "6way" else 1.0
    if spec.get("context_weight", 1.0) != expected_weight:
        raise ValueError("Unsupported context fusion weight")
    if file_hash(spec["prototype_state"]) != spec["prototype_state_sha256"]:
        raise ValueError("Context prototypes changed")
    with np.load(spec["prototype_state"]) as state:
        anchors = state["anchors"]
    if task == "2way":
        root = Path(spec["prompt_prototypes"])
        if file_hash(root / "prototypes.npz") != spec["prompt_prototypes_sha256"]:
            raise ValueError("Style prompt bank changed")
        metadata = read_json(root / "metadata.json")
        prior = FrozenPromptHead(load_prototypes(root, metadata["bank"]))
        expected = np.concatenate(
            [
                np.sqrt(0.75) * group_anchors(prior.anchors["image"]),
                np.sqrt(0.25) * group_anchors(prior.anchors["title"]),
            ],
            axis=1,
        )
        if not np.array_equal(expected, anchors):
            raise ValueError("Binary prototypes do not match pinned style prompts")
    elif task == "6way":
        if file_hash(spec["prior_config"]) != spec["prior_config_sha256"]:
            raise ValueError("Memory prior recipe changed")
        prior = load_repaired_head(spec["prior_config"])
    else:
        raise ValueError("Unsupported task")
    fusion = None
    if spec.get("fusion_prior_config"):
        if file_hash(spec["fusion_prior_config"]) != spec["fusion_prior_config_sha256"]:
            raise ValueError("Fusion prior recipe changed")
        fusion = load_refined_head(spec["fusion_prior_config"], spec["reference_dataset"])
    return ContextualZeroHead(
        prior,
        anchors,
        task,
        batch_size=spec["batch_size"],
        likelihood_temperature=spec["likelihood_temperature"],
        fusion_head=fusion,
        context_weight=spec.get("context_weight", 1.0),
    )
