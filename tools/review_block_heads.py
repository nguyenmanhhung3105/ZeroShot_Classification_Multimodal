"""Freeze a dev-screened block head, replay serving exports and assess fixed validation roles."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import export_fixed_head
from fakeddit_v3.calibration import (
    confidence_metrics,
    fit_temperature,
    probabilities,
    reliability_svg,
    select_threshold,
)
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    safe_path,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import ARCH, TOKENIZER, validate_training_runtime
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.models import load_head, save_head
from fakeddit_v3.workflow import feature_block


def read_weights(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def prepare_bundle(classifiers, runtime, output):
    """Prepare a sealed local demo bundle with stable paths; never opens a test set."""
    from fakeddit_v3.protocol import seal, verify_lock

    classifiers = safe_path(classifiers)
    verify_files(classifiers)
    frozen = read_json(classifiers / "frozen_candidate.json")
    seed = frozen["default_seed"]
    source = classifiers / f"seed_{seed}"
    model = load_head(source / "head")
    metadata = read_json(source / "head/model.json")["metadata"]
    lock = read_json(runtime)
    asset_fields = [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "preprocessing",
        "context_length",
    ]
    encoder_assets = frozen.get("encoder_assets")
    training_dependencies = frozen.get("encoder_dependencies")
    if encoder_assets is None:
        diagnostic = safe_path(frozen["source"])
        verify_files(diagnostic)
        cfg = read_json(diagnostic / "plan.json")["config"]
        reference = read_json(cfg.get("reference_config") or cfg["source_config"])
        cache = Path(reference["study"]) / "dev_cache"
        verify_files(cache)
        cached = read_json(cache / "metadata.json")["identity"]["encoder"]
        if digest(cached) != frozen["backbone"]:
            raise ValueError("Training encoder identity mismatch")
        encoder_assets = {k: cached[k] for k in asset_fields}
        training_dependencies = cached["dependencies"]
    if set(encoder_assets) != set(asset_fields) or any(
        lock.get(k) != encoder_assets[k] for k in asset_fields
    ):
        raise ValueError("Bundle runtime differs from the training checkpoint/tokenizer/preprocessing")
    if lock.get("dependencies"):
        validate_training_runtime(training_dependencies or {}, lock["dependencies"])
    encoder_identity = {
        **lock,
        "architecture": ARCH,
        "tokenizer": TOKENIZER,
        "execution_mode": "live_inference",
        "device": "cpu",
    }
    target = safe_path(output)
    target.mkdir(parents=True, exist_ok=False)
    try:
        metadata = {
            **metadata,
            "identity": dict(cohort=frozen["cohort"], backbone=digest(encoder_identity)),
            "feature_cache_backbone": frozen["backbone"],
            "training_dependencies": training_dependencies,
        }
        save_head(model, target / "head", metadata)
        write_json(target / "runtime-lock.json", lock)
        calibration = read_json(source / "calibration.json")
        calibration["classifier_identity"] = dict(
            weights_sha256=file_hash(target / "head/weights.npz"),
            model_sha256=file_hash(target / "head/model.json"),
            cohort=frozen["cohort"],
        )
        write_json(target / "calibration.json", calibration)
        required = [
            target / "runtime-lock.json",
            target / "calibration.json",
            target / "head/model.json",
            target / "head/weights.npz",
            target / "head/checksums.json",
        ]
        fields = dict(
            cohort=frozen["cohort"],
            support={str(seed): frozen["support"][str(seed)]},
            seeds=[seed],
            preprocessing=lock["preprocessing"],
            classifier=metadata["method_version"],
            calibration=calibration["classifier_identity"],
            threshold=calibration["review"],
        )
        protocol = seal(fields, required, target / "protocol.json")
        verify_lock(protocol)
        write_json(
            target / "bundle.json",
            dict(
                status="ready_for_local_inference",
                classifiers=str(classifiers),
                seed=seed,
                method_version=metadata["method_version"],
                test_opened=False,
                weights_downloaded=False,
                explanation_audit_passed=False,
                encoder_weights_copied=False,
            ),
        )
        seal_files(target)
    except BaseException as error:
        write_json(
            target / "failure.json", dict(status="failed", error=type(error).__name__, message=str(error))
        )
        raise
    print("Sealed local demo bundle:", str(target), flush=True)


def execute(source, output):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    chosen = read_json(source / "comparison.json")["admissible"]
    if chosen is None:
        raise ValueError("No candidate passed the declared dev screen")
    if "previous" in plan:
        previous = Path(plan["previous"])
        config = read_json(previous / "plan.json")["config"]
        method_version = "fakeddit-block-regularized-v1"
    else:
        previous = Path(plan["config"]["base_source"])
        config = read_json(plan["config"]["reference_config"])
        method_version = "fakeddit-semantic-covariance-v1"
    verify_files(previous)
    study = Path(config["study"])
    train = feature_block(config["dataset"], study / "train_cache", "train")
    blocks = {
        role: feature_block(config["dataset"], study / "dev_cache", "dev", role=role)
        for role in ["dev_model", "cal_fit", "cal_eval", "dev_review"]
    }
    if (
        train["fingerprint"] != plan["train_fingerprint"]
        or blocks["dev_model"]["fingerprint"] != plan["dev_fingerprint"]
    ):
        raise ValueError("Frozen feature cache changed")
    if plan["test_opened"] is not False:
        raise ValueError("Test must remain closed")
    support = plan["support"]
    lookup = {key: i for i, key in enumerate(train["ids"])}
    raw_train = probe_features(train["v"], train["t"], "vtr_raw")
    raw = {role: probe_features(b["v"], b["t"], "vtr_raw") for role, b in blocks.items()}
    runs = read_json(previous / "runs.json")
    if "previous" in plan:
        baseline = {r["seed"]: r for r in runs if r["family"] == "flat" and r["params"] == dict(C=100)}
    else:
        baseline_choice = read_json(previous / "comparison.json")["admissible"]
        baseline = {r["seed"]: r for r in runs if r["key"] in baseline_choice["keys"]}
    new_runs = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in chosen["keys"]}
    comparison, saved_scores = {}, {}
    with exclusive_output(output) as out:
        write_json(
            out / "frozen_candidate.json",
            dict(
                source=str(source),
                method_version=method_version,
                selection=chosen,
                support=support,
                fit_labels_per_seed=384,
                default_seed=11,
                default_seed_rule="first_locked_seed_not_best_seed",
                cohort=config["cohort"],
                backbone=train["backbone"],
                encoder_assets={
                    k: read_json(study / "dev_cache/metadata.json")["identity"]["encoder"][k]
                    for k in [
                        "checkpoint_sha256",
                        "tokenizer_files",
                        "model_config_sha256",
                        "preprocessing",
                        "context_length",
                    ]
                },
                encoder_dependencies=read_json(study / "dev_cache/metadata.json")["identity"]["encoder"][
                    "dependencies"
                ],
                test_opened=False,
                source_scores_sha256=file_hash(source / "scores.npz"),
                validation_plan="No retuning on non-support train or cal_eval. T fitted cal_fit only; review threshold dev_review only.",
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        for seed in config["seeds"]:
            candidate = read_weights(source / "heads" / (new_runs[seed]["key"] + ".npz"))
            original = read_weights(previous / "heads" / (baseline[seed]["key"] + ".npz"))
            selected_groups = {train["group_ids"][lookup[k]] for k in support[str(seed)]}
            outside = np.array([g not in selected_groups for g in train["group_ids"]])
            if int(outside.sum()) != len(train["ids"]) - 384:
                raise ValueError("Unexpected support-group exclusion count")
            hold = {}
            for name, model in [("baseline", original), ("candidate", candidate)]:
                z = predict_affine(model, raw_train[outside])
                hold[name] = metrics(train["labels"][outside], z.argmax(1))
                saved_scores[f"train_outside_support_{name}_{seed}"] = z
            exported = export_fixed_head(candidate, train["v"].shape[1])
            root = out / f"seed_{seed}"
            root.mkdir()
            save_head(
                exported,
                root / "head",
                dict(
                    method_version=method_version,
                    seed=seed,
                    support_ids=support[str(seed)],
                    cohort=config["cohort"],
                    backbone=train["backbone"],
                    source=str(source),
                    normalization=chosen.get("method", "folded_semantic_prior_covariance"),
                    C=chosen.get("C", 100),
                    selection=chosen,
                    bias_allocation="equal_shared_intercept",
                    feature_scaling_folded=True,
                    sklearn_required_for_serving=False,
                    semantic_evidence_validated=False,
                ),
            )
            loaded = load_head(root / "head")
            exported_runs = {}
            max_error = 0.0
            for role, block in blocks.items():
                z = loaded.predict(block["v"], block["t"])["logits"]
                exact = predict_affine(candidate, raw[role])
                np.testing.assert_allclose(z, exact, atol=5e-4)
                np.testing.assert_array_equal(z.argmax(1), exact.argmax(1))
                max_error = max(max_error, float(np.abs(z - exact).max()))
                exported_runs[role] = z
                saved_scores[f"{role}_{seed}"] = z
            # Compare like-for-like temperatures, fitted independently on cal_fit.
            calibration = {}
            for name, model in [("baseline", original), ("candidate", candidate)]:
                fit_logits = predict_affine(model, raw["cal_fit"])
                eval_logits = predict_affine(model, raw["cal_eval"])
                t = fit_temperature(fit_logits, blocks["cal_fit"]["labels"])
                np.testing.assert_array_equal(eval_logits.argmax(1), probabilities(eval_logits, t).argmax(1))
                calibration[name] = dict(
                    temperature=t,
                    before=confidence_metrics(eval_logits, blocks["cal_eval"]["labels"]),
                    after=confidence_metrics(eval_logits, blocks["cal_eval"]["labels"], t),
                )
            # Finalize the serving calibration using exported float32 logits.
            t = fit_temperature(exported_runs["cal_fit"], blocks["cal_fit"]["labels"])
            after = confidence_metrics(exported_runs["cal_eval"], blocks["cal_eval"]["labels"], t)
            threshold = select_threshold(exported_runs["dev_review"], blocks["dev_review"]["labels"], t)
            write_json(
                root / "calibration.json",
                dict(
                    status="calibrated",
                    temperature=t,
                    classifier_identity=dict(
                        weights_sha256=file_hash(root / "head/weights.npz"),
                        model_sha256=file_hash(root / "head/model.json"),
                        cohort=config["cohort"],
                    ),
                    fitted_role="cal_fit",
                    fitted_ids=blocks["cal_fit"]["ids"],
                    evaluated_role="cal_eval",
                    evaluation_ids=blocks["cal_eval"]["ids"],
                    heldout_metrics=after,
                    review=threshold,
                    validated_languages=[],
                    language_note="English-dominant Fakeddit benchmark; no cross-language calibration validation",
                    evidence_rules=dict(audit_passed=False),
                    evidence_status="not_computed",
                    note="Fixed role evaluation, partially previously exposed; not fresh independent evidence. No keep/reject choice based on cal_eval.",
                ),
            )
            reliability_svg(after, root / "reliability.svg")
            comparison[str(seed)] = dict(
                non_support_train=hold,
                non_support_train_count=int(outside.sum()),
                non_support_train_interpretation="Exploratory robustness only; official train pool used by prior diagnostics, not an untouched holdout",
                dev_metrics=metrics(blocks["dev_model"]["labels"], exported_runs["dev_model"].argmax(1)),
                max_serving_logit_error=max_error,
                serving_predictions_match=True,
                calibration=calibration,
                review_coverage=threshold["coverage"],
                review_all=threshold["review_all"],
            )
            print(
                "VERIFIED seed",
                seed,
                "other-train gain",
                hold["candidate"]["macro_f1"] - hold["baseline"]["macro_f1"],
                flush=True,
            )
        np.savez_compressed(out / "scores.npz", **saved_scores)
        write_json(out / "query_ids.json", {role: b["ids"] for role, b in blocks.items()})
        write_json(
            out / "review.json",
            dict(
                runs=comparison,
                selected_on_repeated_dev=True,
                independent_superiority=False,
                test_opened=False,
                new_backbone_encodings=0,
                calibration_changes_accuracy=False,
                default_seed=11,
                explanation_semantically_validated=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/fakeddit_v3/diagnostics/block_regularization_v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prepare-bundle", action="store_true")
    parser.add_argument("--runtime", default="artifacts/fakeddit_v3/assets/runtime-lock.json")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.prepare_bundle:
            prepare_bundle(args.source, args.runtime, args.output)
        else:
            execute(args.source, args.output)
