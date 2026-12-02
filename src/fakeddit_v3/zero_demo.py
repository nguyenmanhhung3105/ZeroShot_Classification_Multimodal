"""Fixed prompt-only image/title classifier. No optimizer, support labels or adaptive gate."""

import numpy as np

from .binary import group_anchors
from .encoding import unit


class FrozenPromptHead:
    def __init__(self, prototypes):
        self.anchors = {}
        for name in ["image", "title"]:
            p = np.asarray(prototypes[name])
            if (
                p.ndim != 3
                or p.shape[0] != 6
                or not np.isfinite(p).all()
                or not np.allclose(np.linalg.norm(p, axis=-1), 1, atol=1e-5)
            ):
                raise ValueError("Six-class unit prompt embeddings required")
            self.anchors[name] = unit(p.mean(1))
        if self.anchors["image"].shape != self.anchors["title"].shape:
            raise ValueError("Image/title prompt dimension mismatch")

    def predict(self, v, t, task="6way"):
        if task not in ["2way", "6way"]:
            raise ValueError("Only independent2way/6way supported")
        from .adaptation import probe_features

        probe_features(v, t, "vtr_raw")
        anchors = {k: group_anchors(a) if task == "2way" else a for k, a in self.anchors.items()}
        si, st = v @ anchors["image"].T, t @ anchors["title"].T
        branches = np.stack([si, st, np.zeros_like(si)], axis=1)
        alpha = np.tile([0.75, 0.25, 0.0], (len(v), 1))
        return dict(logits=(alpha[:, :, None] * branches).sum(1), alpha=alpha, branches=branches)


def load_zero(config_path):
    """Load a native prompt baseline with sealed text-parity evidence, never a fitted head."""
    from pathlib import Path

    from .common import file_hash, read_json, verify_files
    from .encoding import MetaCLIPEncoder
    from .zeroshot import load_prototypes

    config = read_json(config_path)
    if (
        config.get("version") != "zero-demo-fixed-v1"
        or config.get("image_weight") != 0.75
        or config.get("tasks") != ["2way", "6way"]
        or config.get("labels_used_for_fit") is not False
    ):
        raise ValueError("Fixed prompt-only two-task configuration required")
    root = Path(config["prototypes"])
    verify_files(root)
    if file_hash(root / "prototypes.npz") != config["prototypes_sha256"]:
        raise ValueError("Prompt artifact changed")
    meta = read_json(root / "metadata.json")
    p = load_prototypes(root, meta["bank"])
    proof = Path(config["text_parity_artifact"])
    verify_files(proof)
    if file_hash(proof / "text_parity.json") != config["text_parity_sha256"]:
        raise ValueError("Text parity proof changed")
    parity = read_json(proof / "text_parity.json")
    lock = read_json(config["runtime_lock"])
    if (
        parity["canaries"] != 12
        or parity["max_abs_error"] > 1e-5
        or parity["current_encoder"]["dependencies"] != lock["dependencies"]
    ):
        raise ValueError("Text parity/runtime mismatch")
    for k in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
        if (
            lock[k] != meta["identity"]["encoder"][k]
            or lock[k] != parity["current_encoder"][k]
            or lock[k] != parity["reference_encoder"][k]
        ):
            raise ValueError("Prompt/encoder contract mismatch")
    encoder = MetaCLIPEncoder(lock, device="cpu")
    return (
        encoder,
        FrozenPromptHead(p),
        dict(
            regime="zero_shot",
            method_version="zero-vt-fixed-v1",
            label_budget=0,
        historical_dev_exposure=True,
            parameter_fitting=False,
            tasks=["2way", "6way"],
            decision="Fixed0.75image+0.25title unit-mean prompt scores; independent grouped binary anchors.",
            text_canary_error=parity["max_abs_error"],
            prototypes_sha256=config["prototypes_sha256"],
            current_image_runtime=lock["dependencies"],
            reference_cache_image_runtime=meta["identity"]["encoder"]["dependencies"],
            limitation="Current native live inputs use the local runtime; historical cache image-runtime parity is not established. Raw scores are uncalibrated.",
        ),
    )
