"""Serve the frozen final classifiers on fresh pairs, with explicit fixed train context."""

import numpy as np
from scipy.special import softmax

from .adaptation import probe_features
from .common import digest, file_hash, read_json, safe_path
from .demo import InferenceService
from .encoding import validate_training_runtime
from .refined_head import RefinedZeroHead, RepairedMemoryHead
from .zero_context import ContextualZeroHead
from .zero_demo import FrozenPromptHead

CLASSES = {
    cls.__module__ + "." + cls.__name__: cls
    for cls in (RefinedZeroHead, RepairedMemoryHead, ContextualZeroHead, FrozenPromptHead)
}
TASKS = ("2way", "6way")


def restore(spec, arrays):
    if isinstance(spec, list):
        return [restore(item, arrays) for item in spec]
    if not isinstance(spec, dict):
        return spec
    if "__array__" in spec:
        return arrays[spec["__array__"]].copy()
    if "__class__" in spec:
        if spec["__class__"] not in CLASSES:
            raise ValueError("Unsupported frozen scorer class")
        cls = CLASSES[spec["__class__"]]
        value = cls.__new__(cls)
        value.__dict__.update({key: restore(item, arrays) for key, item in spec["attributes"].items()})
        return value
    return {key: restore(item, arrays) for key, item in spec.items()}


class ServingHead:
    def __init__(self, method, models, contexts, context_v, context_t):
        if method not in {"fewshot_flat", "contextual_zero"}:
            raise ValueError("Unknown serving method")
        self.method, self.models, self.contexts = method, models, contexts
        self.context_v, self.context_t = context_v, context_t

    def predict(self, v, t, task):
        if task not in TASKS:
            raise ValueError("Independent 2way/6way task required")
        if len(v) != 1 or len(t) != 1:
            raise ValueError("One uploaded pair per request")
        breakdown = {}
        count = 0
        if self.method == "fewshot_flat":
            model = self.models[task]
            features = probe_features(v, t, "vtr_raw")
            logits = features @ model["weight"].T + model["bias"]
            # Keep the native head terms available even when token offsets or IG fail.
            from .attribution import feature_scores

            parts = feature_scores(model, v, t)
            if np.allclose(np.sum(list(parts.values()),axis=0),logits[0],atol=2e-4,rtol=2e-4):
                breakdown["feature_scores"] = parts
        else:
            count = 149 if task == "2way" else 74
            result = self.contexts[task].predict_pair(
                v, t, self.context_v[:count], self.context_t[:count], grouping_seed=11
            )
            logits = np.asarray(result["logits"])[None, :]
            if "posterior_scores" in result:
                context = self.contexts[task]
                q = np.concatenate([np.sqrt(.75)*v, np.sqrt(.25)*t], axis=1)
                ref = result["reference_scores"]
                breakdown["context_stages"] = dict(
                    prior=result["prior_scores"].tolist(),
                    posterior=result["posterior_scores"].tolist(),
                    reference=None if ref is None else ref.tolist(),
                    weight=1.0 if ref is None else float(context.context_weight),
                    count=count,
                    status=result["adaptation_status"],
                    anchor_scores=(q @ context.anchors.T)[0].tolist(),
                )
        logits = np.asarray(logits, dtype=float)
        if logits.shape != (1, 2 if task == "2way" else 6) or not np.isfinite(logits).all():
            raise ValueError("Classifier returned invalid task logits")
        return dict(
            logits=logits, scores=softmax(logits, axis=1), alpha=None, branches=None, context_samples=count, **breakdown
        )


class ServingService(InferenceService):
    def __init__(self, encoder, head, *, metadata):
        super().__init__()
        self.encoder, self.head = encoder, head
        self.mode = "live_inference"
        self.metadata = dict(metadata, tasks=list(TASKS))
        # Online fixed-context predictions are not calibrated batch benchmark scores.
        self.calibration = {"evidence_rules": {"audit_passed": False}}
        if head.method == "contextual_zero":
            self.calibration["evidence_rules"].update(
                score_space="decision_score", score_kind="fixed_rival_margin"
            )

    def pair(self, image, text, task="6way"):
        from .dataset import normalize_title

        result = self.head.predict(
            self.encoder.encode_images([image]), self.encoder.encode_texts([normalize_title(text)]), task
        )
        return dict(logits=result["logits"][0], scores=result["scores"][0], alpha=None, branches=None,
                    context_stages=result.get("context_stages"),feature_scores=result.get("feature_scores"))


def load_services(bundle, encoder):
    folder = safe_path(bundle)
    manifest = read_json(folder / "serving-manifest.json")
    body = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if manifest.get("version") != "final_serving_v1" or digest(body) != manifest.get("fingerprint"):
        raise ValueError("Invalid final serving manifest")
    required = {"runtime-lock.json", "frozen_zero.json", "frozen_zero.npz", "train_context.npz"}
    required.update(f"head_{task}_11.npz" for task in TASKS)
    if not required <= manifest["artifacts"].keys():
        raise ValueError("Incomplete final serving bundle")
    for name, expected in manifest["artifacts"].items():
        path = safe_path(folder / name)
        if not path.is_relative_to(folder) or file_hash(path) != expected:
            raise ValueError("Final serving artifact mismatch")
    source = read_json(folder / "runtime-lock.json")
    for key in (
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "preprocessing",
        "context_length",
        "dtype",
        "revision",
    ):
        if not source.get(key) or source[key] != encoder.metadata.get(key):
            raise ValueError("Final serving encoder mismatch")
    validate_training_runtime(source["dependencies"], encoder.metadata["dependencies"])
    with np.load(folder / "frozen_zero.npz", allow_pickle=False) as arrays:
        contexts = restore(read_json(folder / "frozen_zero.json"), arrays)
    models = {}
    for task in TASKS:
        with np.load(folder / f"head_{task}_11.npz", allow_pickle=False) as arrays:
            models[task] = {key: arrays[key].copy() for key in ("weight", "bias", "classes")}
        if not np.array_equal(models[task]["classes"], np.arange(2 if task == "2way" else 6)):
            raise ValueError("Final serving class order mismatch")
    with np.load(folder / "train_context.npz", allow_pickle=False) as arrays:
        # Features only. No train labels, dev/test features or query history enter context.
        v, t = arrays["v"][:149].copy(), arrays["t"][:149].copy()
    if v.shape != t.shape or v.ndim != 2 or len(v) != 149:
        raise ValueError("Fixed train context incomplete")
    if any(
        not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4) for x in (v, t)
    ):
        raise ValueError("Invalid fixed train context features")
    services = {}
    for method in ("fewshot_flat", "contextual_zero"):
        head = ServingHead(method, models, contexts, v, t)
        services[method] = ServingService(
            encoder,
            head,
            metadata={
                "method_version": f"final9000-{method}-seed11-online-v1",
                "serving_bundle": manifest["fingerprint"],
                "seed": 11,
                "regime": "few_shot" if method == "fewshot_flat" else "fixed_train_context_zero_shot",
                "context_policy": "first 149/74 sealed train feature rows; query first; grouping seed 11"
                if method == "contextual_zero"
                else None,
                "notice": "Fresh online inference. Fixed train context differs from benchmark query batches; no benchmark confidence claim.",
            },
        )
    return services
