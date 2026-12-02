"""Fixed description scoring and experimental relation transfer; no fitted parameters."""

import csv
import time
from pathlib import Path

import numpy as np

from .common import LABELS, SEEDS, digest, exclusive_output, read_json, seal_files, verify_files, write_json
from .encoding import unit
from .evaluation import metrics

METHODS = (
    "class_name",
    "image",
    "title",
    "fixed_vt",
    "fixed_vtr",
    "adaptive_vtr",
    "relation_abs",
    "relation_product",
    "relation_cosine",
    "shuffled_relation",
    "random_prompt",
    "relation_only",
    "relation_abs_only",
    "relation_product_only",
    "relation_cosine_distance",
    "fixed_vt_prob",
    "fixed_vtr_prob",
    "prototype_image",
    "prototype_title",
    "prototype_vt",
    "weighted_vt_prob",
    "weighted_vt",
)
WORDS = "scene object person event location report photograph activity background setting detail view".split()


def probability_fusion(image, title, *, image_scale=100.0, title_scale=25.0, image_weight=0.75):
    """Legacy-inspired modality-specific score scales; outputs are uncalibrated."""
    image, title = np.asarray(image, dtype=float), np.asarray(title, dtype=float)
    if (
        image.ndim != 2
        or image.shape != title.shape
        or image.shape[1] != 6
        or not len(image)
        or not np.isfinite(image).all()
        or not np.isfinite(title).all()
        or not np.isfinite([image_scale, title_scale, image_weight]).all()
        or image_scale <= 0
        or title_scale <= 0
        or isinstance(image_weight, bool)
        or not 0 <= image_weight <= 1
    ):
        raise ValueError("Invalid six-class modality fusion")

    def softmax(z):
        values = np.exp(z - z.max(1, keepdims=True))
        return values / values.sum(1, keepdims=True)

    pi, pt = softmax(image_scale * image), softmax(title_scale * title)
    return dict(
        scores=image_weight * pi + (1 - image_weight) * pt, image_probabilities=pi, title_probabilities=pt
    )


REPRESENTATION_METHODS = (
    "centered_image",
    "centered_title",
    "centered_vt",
    "max_image",
    "max_title",
    "max_vt",
    "centered_max_image",
    "centered_max_vt",
)


def predict_representation(v, t, prototypes, method):
    """Prompt-only centering and subtype controls; no support/query labels or fitting."""
    if method not in REPRESENTATION_METHODS:
        raise ValueError("Unknown representation control")
    v, t = np.asarray(v, dtype=np.float32), np.asarray(t, dtype=np.float32)
    if v.ndim != 2 or v.shape != t.shape or not len(v):
        raise ValueError("Aligned query features required")
    if any(
        not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5) for x in [v, t]
    ):
        raise ValueError("Unit query features required")
    results = []
    for query, name in [(v, "image"), (t, "title")]:
        anchors = np.asarray(prototypes[name], dtype=np.float32)
        if anchors.ndim != 3 or anchors.shape[0] != 6 or anchors.shape[2] != query.shape[1]:
            raise ValueError("Invalid six-class descriptor anchors")
        if "max" in method:
            if method.startswith("centered_"):
                centered = anchors - anchors.mean((0, 1), keepdims=True)
                anchors = unit(centered.reshape(-1, anchors.shape[-1])).reshape(anchors.shape)
            score = np.einsum("nd,cpd->ncp", query, anchors).max(-1)
        else:
            means = anchors.mean(1)
            anchors = unit(means - means.mean(0, keepdims=True))
            score = query @ anchors.T
        results.append(score)
    si, st = results
    weights = (
        [1, 0, 0] if method.endswith("_image") else [0, 1, 0] if method.endswith("_title") else [0.5, 0.5, 0]
    )
    branches = np.stack([si, st, np.zeros_like(si)], axis=1)
    alpha = np.tile(np.asarray(weights, dtype=np.float32), (len(v), 1))
    return dict(scores=(alpha[:, :, None] * branches).sum(1), branches=branches, alpha=alpha)


def predict_neutral(v, t, prototypes, *, aggregation="prototype", standardize=False, mask=True):
    """Missing image provenance evidence is zero contrast, not a title-score offset."""
    if aggregation not in {"prototype", "max"}:
        raise ValueError("Unknown descriptor aggregation")
    function = predict if aggregation == "prototype" else predict_representation
    method = "prototype_vt" if aggregation == "prototype" else "max_vt"
    out = function(v, t, prototypes, method)
    si, st = out["branches"][:, 0].copy(), out["branches"][:, 1].copy()
    observable = [0, 1, 2, 4, 5] if mask else list(range(6))
    si -= si[:, observable].mean(1, keepdims=True)
    st -= st.mean(1, keepdims=True)
    if standardize:
        si /= np.maximum(si[:, observable].std(1, keepdims=True), 1e-6)
        st /= np.maximum(st.std(1, keepdims=True), 1e-6)
    if mask:
        si[:, 3] = 0
    branches = np.stack([si, st, np.zeros_like(si)], 1)
    return dict(scores=(si + st) / 2, branches=branches, alpha=out["alpha"])


def validate_bank(bank):
    classes = bank.get("classes", [])
    if (
        bank.get("version")
        not in {"fakeddit-zs-descriptors-v1", "fakeddit-zs-descriptors-v2", "fakeddit-zs-descriptors-v3"}
        or len(classes) != 6
    ):
        raise ValueError("Invalid descriptor bank")
    budgets = []
    for i, row in enumerate(classes):
        if row.get("label") != i or row.get("name") != LABELS[i]:
            raise ValueError("Descriptor label mapping mismatch")
        pairs = row.get("pairs", [])
        if not pairs or any(set(p) != {"image", "title"} for p in pairs):
            raise ValueError("Paired descriptions required")
        if any(not isinstance(p[k], str) or not p[k].strip() for p in pairs for k in p):
            raise ValueError("Empty descriptor")
        budgets.append(len(pairs))
    if len(set(budgets)) != 1:
        raise ValueError("Equal descriptor budget required")
    if budgets[0] < 2:
        raise ValueError("At least two pairs required for shuffled control")
    return budgets[0]


def build_prototypes(encoder, bank, output, *, control_seeds=(), text_batch_size=8):
    budget = validate_bank(bank)
    if text_batch_size < 1 or len(set(control_seeds)) != len(control_seeds):
        raise ValueError("Invalid prototype encoding budget")

    def encode(texts):
        return np.concatenate(
            [
                unit(encoder.encode_texts(texts[i : i + text_batch_size]))
                for i in range(0, len(texts), text_batch_size)
            ]
        )

    texts = [p[k] for c in bank["classes"] for p in c["pairs"] for k in ["image", "title"]]
    names = [
        f"{prefix} {c['name']}."
        for c in bank["classes"]
        for prefix in ["A news image about", "A photograph illustrating", "News content classified as"]
    ]
    identity = dict(bank=digest(bank), encoder=encoder.metadata, control_seeds=list(control_seeds))
    arrays = {}
    started = time.perf_counter()
    with exclusive_output(output) as stage:
        encoded = encode(texts).reshape(6, budget, 2, -1)
        arrays.update(
            image=encoded[:, :, 0],
            title=encoded[:, :, 1],
            names=encode(names).reshape(6, 3, -1),
        )
        for seed in control_seeds:
            rng = np.random.default_rng(seed)
            prompts = [
                c["name"] + ": " + " ".join(rng.choice(WORDS, 8))
                for c in bank["classes"]
                for _ in range(budget)
            ]
            arrays[f"random_{seed}"] = encode(prompts).reshape(6, budget, -1)
            write_json(stage / f"random_prompts_{seed}.json", prompts)
        np.savez_compressed(stage / "prototypes.npz", **arrays)
        metadata = dict(
            identity=identity,
            fingerprint=digest(identity),
            bank=bank,
            encoding_seconds=time.perf_counter() - started,
        )
        write_json(stage / "metadata.json", metadata)
        seal_files(stage)
    return {**arrays, "metadata": metadata}


def load_prototypes(folder, bank):
    validate_bank(bank)
    verify_files(folder)
    meta = read_json(Path(folder) / "metadata.json")
    if meta["identity"]["bank"] != digest(bank) or meta["fingerprint"] != digest(meta["identity"]):
        raise ValueError("Prototype bank fingerprint mismatch")
    with np.load(Path(folder) / "prototypes.npz", allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    budget = validate_bank(bank)
    dim = arrays["image"].shape[-1]
    for name, value in arrays.items():
        expected = (6, 3 if name == "names" else budget, dim)
        if (
            value.shape != expected
            or not np.isfinite(value).all()
            or not np.allclose(np.linalg.norm(value, axis=-1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid prototype vectors")
    return {**arrays, "metadata": meta}


def _rho(a, b, block=None):
    parts = {"abs": np.abs(a - b), "product": a * b, "cosine": (a * b).sum(-1, keepdims=True)}
    return parts[block] if block else np.concatenate(list(parts.values()), axis=-1)


def _normalize_relation(x):
    # A zero ablation vector has zero similarity, rather than an invented direction.
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def predict(
    v,
    t,
    prototypes,
    method,
    *,
    seed=11,
    scale=10.0,
    floor=0.1,
    image_scale=10.0,
    title_scale=10.0,
    image_weight=0.75,
):
    """No sample labels, support, optimizer or mutable adaptation state accepted."""
    v, t = np.asarray(v, dtype=np.float32), np.asarray(t, dtype=np.float32)
    if (
        method not in METHODS
        or v.ndim != 2
        or v.shape != t.shape
        or not len(v)
        or not np.isfinite(scale)
        or scale <= 0
        or not np.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError("Invalid zero-shot scoring configuration")
    if any(
        not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5) for x in [v, t]
    ):
        raise ValueError("Unit query features required")
    a, b = prototypes["image"], prototypes["title"]
    if method == "weighted_vt_prob":
        si, st = v @ unit(a.mean(1)).T, t @ unit(b.mean(1)).T
        mixed = probability_fusion(
            si, st, image_scale=image_scale, title_scale=title_scale, image_weight=image_weight
        )
        branches = np.stack(
            [mixed["image_probabilities"], mixed["title_probabilities"], np.zeros_like(si)], 1
        )
        alpha = np.tile(np.array([image_weight, 1 - image_weight, 0]), (len(v), 1))
        contributions = alpha[:, :, None] * branches
        return dict(
            scores=contributions.sum(1),
            branches=branches,
            alpha=alpha,
            contributions=contributions,
            raw_branches=np.stack([si, st, np.zeros_like(si)], 1),
        )
    if method.startswith("prototype_") or method == "weighted_vt":
        # CLIP-style ensemble: normalize the mean descriptor embedding per class.
        # Legacy descriptor-score averages remain unchanged for replay/DCLIP-style controls.
        ai, at = unit(a.mean(1)), unit(b.mean(1))
        si, st = v @ ai.T, t @ at.T
        branches = np.stack([si, st, np.zeros_like(si)], axis=1)
        if method == "weighted_vt" and (
            isinstance(image_weight, bool) or not np.isfinite(image_weight) or not 0 <= image_weight <= 1
        ):
            raise ValueError("Invalid modality weight")
        weights = {
            "prototype_image": [1, 0, 0],
            "prototype_title": [0, 1, 0],
            "prototype_vt": [0.5, 0.5, 0],
            "weighted_vt": [image_weight, 1 - image_weight, 0],
        }
        alpha = np.tile(np.asarray(weights[method], dtype=np.float32), (len(v), 1))
        contributions = alpha[:, :, None] * branches
        return dict(scores=contributions.sum(1), branches=branches, alpha=alpha, contributions=contributions)
    si = np.einsum("nd,cpd->ncp", v, a).mean(-1)
    st = np.einsum("nd,cpd->ncp", t, b).mean(-1)
    if method == "shuffled_relation":
        b = b.copy()
        rng = np.random.default_rng(seed)
        for c in range(6):
            # Non-identity permutation, matched prompt budget; titles remain in their class.
            b[c] = np.roll(b[c], int(rng.integers(1, b.shape[1])), axis=0)
    # Keep v1 fusion ablations replayable. New *_only controls isolate R explicitly.
    block = {
        "relation_abs": "abs",
        "relation_product": "product",
        "relation_cosine": "cosine",
        "relation_abs_only": "abs",
        "relation_product_only": "product",
    }.get(method)
    query = _normalize_relation(_rho(v, t, block))
    anchors = _normalize_relation(_rho(a, b, block))
    sr = np.einsum("nd,cpd->ncp", query, anchors).mean(-1)
    if method == "relation_cosine_distance":
        # Normalizing a positive scalar maps every value to +1 and loses magnitude.
        sr = -np.abs(_rho(v, t, "cosine")[:, None, :] - _rho(a, b, "cosine")[None, :, :, 0]).mean(-1)
    branches = np.stack([si, st, sr], axis=1)
    raw_branches = branches.copy()
    alpha = np.full((len(v), 3), 1 / 3, dtype=np.float32)
    if method in {"relation_only", "relation_abs_only", "relation_product_only", "relation_cosine_distance"}:
        alpha[:] = [0, 0, 1]
    elif method in {"fixed_vt_prob", "fixed_vtr_prob"}:
        z = scale * branches
        z -= z.max(-1, keepdims=True)
        branches = np.exp(z)
        branches /= branches.sum(-1, keepdims=True)
        alpha[:] = [0.5, 0.5, 0] if method == "fixed_vt_prob" else [1 / 3] * 3
    elif method == "adaptive_vtr":
        z = scale * branches
        z -= z.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        q = 1 + (p * np.log(np.maximum(p, 1e-30))).sum(-1) / np.log(6)
        alpha = floor + np.clip(q, 0, 1)
        alpha /= alpha.sum(-1, keepdims=True)
    elif method in ["image", "title", "fixed_vt", "class_name", "random_prompt"]:
        alpha[:] = {
            "image": [1, 0, 0],
            "title": [0, 1, 0],
            "fixed_vt": [0.5, 0.5, 0],
            "class_name": [1, 0, 0],
            "random_prompt": [1, 0, 0],
        }[method]
        if method in ["class_name", "random_prompt"]:
            anchor = prototypes["names" if method == "class_name" else f"random_{seed}"]
            branches[:, 0] = np.einsum("nd,cpd->ncp", v, anchor).mean(-1)
    contributions = alpha[:, :, None] * branches
    scores = contributions.sum(1)
    result = dict(scores=scores, branches=branches, alpha=alpha, contributions=contributions)
    if method in {"fixed_vt_prob", "fixed_vtr_prob"}:
        result["raw_branches"] = raw_branches
    return result


def run_comparison(block, prototypes, config, output):
    if block.get("split") != "dev" or block.get("role") != "dev_model":
        raise ValueError("Zero-shot evaluation accepts dev_model only; test is locked")
    if config.get("cohort_fingerprint") and config["cohort_fingerprint"] != block["cohort"]:
        raise ValueError("Configured comparison cohort mismatch")
    if "expected_query_count" in config and config["expected_query_count"] != len(block["ids"]):
        raise ValueError("Configured comparison query count mismatch")
    if (
        config.get("version") not in {"fakeddit-zs-v1", "fakeddit-zs-v2", "fakeddit-zs-v3", "fakeddit-zs-v4"}
        or config.get("test_enabled") is not False
    ):
        raise ValueError("Unknown/unlocked zero-shot protocol")
    methods = config["methods"]
    if len(set(methods)) != len(methods) or not methods or set(methods) - set(METHODS):
        raise ValueError("Invalid comparison methods")
    fusion = config.get("fusion", {})
    if "weighted_vt_prob" in methods and set(fusion) != {"image_scale", "title_scale", "image_weight"}:
        raise ValueError("Explicit modality-specific fusion configuration required")
    if "weighted_vt" in methods and (
        "image_weight" not in fusion or set(fusion) - {"image_scale", "title_scale", "image_weight"}
    ):
        raise ValueError("Explicit fixed modality weight required")
    if block["backbone"] != digest(prototypes["metadata"]["identity"]["encoder"]):
        raise ValueError("Query/prototype encoder fingerprint mismatch")
    if config["control_seeds"] != SEEDS:
        raise ValueError("Five locked control seeds required")
    summary = {}
    with exclusive_output(output) as stage:
        write_json(stage / "config.json", config)
        write_json(stage / "ids.json", block["ids"])
        # Ground truth sidecar is never an input of predict().
        write_json(stage / "labels.json", np.asarray(block["labels"]).tolist())
        write_json(
            stage / "identity.json",
            dict(
                cohort=block["cohort"],
                cache=block["fingerprint"],
                prototypes=prototypes["metadata"]["fingerprint"],
                source=digest(Path(__file__).read_text()),
                regime="zero_shot_fixed_prompts",
                labels_used_for_fitting=False,
                prompt_review=prototypes["metadata"]["bank"]["review_status"],
            ),
        )
        for method in methods:
            seeds = SEEDS if method in ["random_prompt", "shuffled_relation"] else [11]
            runs = []
            for seed in seeds:
                tick = time.perf_counter()
                pred = predict(
                    block["v"],
                    block["t"],
                    prototypes,
                    method,
                    seed=seed,
                    scale=config["routing_scale"],
                    floor=config["routing_floor"],
                    **(fusion if method in {"weighted_vt_prob", "weighted_vt"} else {}),
                )
                elapsed = time.perf_counter() - tick
                folder = stage / method / (f"seed_{seed}" if len(seeds) > 1 else "fixed")
                folder.mkdir(parents=True)
                np.savez_compressed(folder / "scores.npz", **pred)
                result = metrics(block["labels"], pred["scores"].argmax(1))
                write_json(folder / "metrics.json", result)
                with (folder / "predictions.tsv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream, delimiter="\t")
                    writer.writerow(["id", "label", "prediction", "derived_group"])
                    for i, y, p in zip(block["ids"], block["labels"], pred["scores"].argmax(1), strict=True):
                        writer.writerow([i, int(y), int(p), "Real" if p == 0 else "Fake"])
                seal_files(folder)
                runs.append(
                    dict(
                        seed=seed if len(seeds) > 1 else None,
                        metrics=result,
                        scoring_seconds=elapsed,
                        prediction_counts=np.bincount(pred["scores"].argmax(1), minlength=6).tolist(),
                        branch_prediction_counts={
                            name: np.bincount(pred["branches"][:, j].argmax(1), minlength=6).tolist()
                            for j, name in enumerate(["image", "title", "relation"])
                        },
                    )
                )
            f1 = [r["metrics"]["macro_f1"] for r in runs]
            summary[method] = dict(
                runs=runs,
                macro_f1_mean=float(np.mean(f1)),
                macro_f1_std=float(np.std(f1, ddof=1)) if len(runs) > 1 else None,
                modality="image_only"
                if method in ["image", "class_name", "random_prompt", "prototype_image"]
                else "title_only"
                if method in ["title", "prototype_title"]
                else "image_title",
                trainable_parameters=0,
                score_semantics="uncalibrated_probability_mixture"
                if method.endswith("_prob")
                else "similarity",
                aggregates={
                    key: dict(
                        mean=np.asarray([r["metrics"][key] for r in runs]).mean(0).tolist(),
                        std=np.asarray([r["metrics"][key] for r in runs]).std(0, ddof=1).tolist()
                        if len(runs) > 1
                        else None,
                    )
                    for key in ["accuracy", "balanced_accuracy", "recall"]
                },
            )
        write_json(
            stage / "comparison.json",
            dict(
                methods=summary,
                test_opened=False,
                synthetic=block["synthetic"],
                selected_method=None,
                note="Experimental description/relation transfer; no automatic superiority claim.",
            ),
        )
        with (stage / "summary.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["method", "modality", "n", "macro_f1_mean", "macro_f1_std"])
            for method, r in summary.items():
                writer.writerow(
                    [method, r["modality"], len(block["ids"]), r["macro_f1_mean"], r["macro_f1_std"]]
                )
        seal_files(stage)
    return summary
