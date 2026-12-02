"""Paired frozen-backbone trial: prepare, 120-example zero-shot pilot, explicit full dev/few-shot."""

import argparse
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import (
    SEEDS,
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import read_split
from fakeddit_v3.encoding import build_cache
from fakeddit_v3.evaluation import metrics, select_support
from fakeddit_v3.siglip import REPO, REVISION, SigLIPEncoder, checked_tokens, download_assets, verify_assets
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import build_prototypes, load_prototypes, predict


@contextmanager
def retained_trial(output):
    """Keep verified partial caches and an explicit failure record for expensive runs."""
    failure = None
    with exclusive_output(output) as stage:
        try:
            yield stage
        except Exception as error:
            failure = error
            write_json(
                stage / "failure.json",
                dict(
                    status="failed",
                    error_type=type(error).__name__,
                    message=str(error),
                    partial_artifacts_only=True,
                    test_opened=False,
                ),
            )
            seal_files(stage)
    if failure is not None:
        raise failure


def selection(config, dev, train, stage):
    if (
        config["test_enabled"] is not False
        or config["repo"] != REPO
        or config["revision"] != REVISION
        or config["seeds"] != SEEDS
        or dev["cohort"] != config["cohort_fingerprint"]
        or train["cohort"] != dev["cohort"]
        or len(dev["ids"]) != config["expected_full_dev_count"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Frozen cohort/support/backbone/role configuration mismatch")
    indices = []
    for label in range(6):
        candidates = sorted(
            [i for i, y in enumerate(dev["labels"]) if y == label],
            key=lambda i: digest(["siglip2-backbone-trial-v1", dev["ids"][i]]),
        )
        if len(candidates) < config["pilot_per_class"]:
            raise ValueError("Insufficient pilot quota; no replacement")
        indices.extend(candidates[: config["pilot_per_class"]])
    if stage in {"zero", "full"}:
        indices = list(range(len(dev["ids"])))
    rows = [
        dict(id=k, label=int(y), group_id=g, split="train")
        for k, y, g in zip(train["ids"], train["labels"], train["group_ids"], strict=True)
    ]
    support = {str(seed): select_support(rows, config["support_quota"], seed) for seed in config["seeds"]}
    return indices, support


def few_controls(train, dev, support, config, stage):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    index = {k: i for i, k in enumerate(train["ids"])}
    scores, report = {}, {}
    for feature in config["few_features"]:

        def features(block, feature=feature):
            return (
                block["v"]
                if feature == "image"
                else (block["t"] if feature == "title" else probe_features(block["v"], block["t"], feature))
            )

        x_train, x_dev = features(train), features(dev)
        runs = []
        for seed in config["seeds"]:
            ix = [index[k] for k in support[str(seed)]]
            classifier = LogisticRegression(C=config["linear_C"], solver="lbfgs", max_iter=2000, tol=1e-6)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                classifier.fit(x_train[ix], train["labels"][ix])
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                raise ValueError("Head did not converge; no silent acceptance")
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            z = classifier.decision_function(x_dev)
            inference_seconds = time.perf_counter() - start
            key = f"{feature}_{seed}"
            scores[key] = z
            np.savez_compressed(
                stage / f"{key}_head.npz",
                coef=classifier.coef_,
                intercept=classifier.intercept_,
                classes=classifier.classes_,
            )
            np.testing.assert_allclose(x_dev @ classifier.coef_.T + classifier.intercept_, z, atol=1e-8)
            runs.append(
                dict(
                    seed=seed,
                    metrics=metrics(dev["labels"], z.argmax(1)),
                    fit_seconds=fit_seconds,
                    inference_seconds=inference_seconds,
                )
            )
        values = [r["metrics"]["macro_f1"] for r in runs]
        report[feature] = dict(
            mean_macro_f1=float(np.mean(values)),
            std_macro_f1=float(np.std(values, ddof=1)),
            runs=runs,
            hyperparameter_search_budget=1,
        )
    np.savez_compressed(stage / "scores.npz", **scores)
    write_json(stage / "comparison.json", report)
    return report


def verify_native(pilot, output, device="cpu"):
    """Small real integration check against the library's complete forward pass."""
    import torch
    from PIL import Image, ImageOps

    pilot = Path(pilot)
    verify_files(pilot)
    plan = read_json(pilot / "plan.json")
    config = plan["config"]
    rows, _, _ = read_split(config["dataset"], "dev")
    by_id = {r["id"]: r for r in rows}
    meta = read_json(pilot / "dev_cache/metadata.json")
    ix = [0, config["pilot_per_class"], 2 * config["pilot_per_class"]]
    ids = [meta["ids"][i] for i in ix]
    titles = [by_id[k]["text"] for k in ids]
    torch.set_num_threads(4)
    encoder = SigLIPEncoder(config["assets"], device=device)
    images = []
    try:
        for key in ids:
            if file_hash(by_id[key]["image"]) != by_id[key]["image_sha256"]:
                raise ValueError("Image changed since pilot")
            with Image.open(by_id[key]["image"]) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        v, t = encoder.encode_images(images), encoder.encode_texts(titles)
        inputs = encoder.processor(
            text=titles,
            images=images,
            padding="max_length",
            max_length=encoder.context,
            truncation=False,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            official = encoder.model(**inputs)
        native = encoder.native_pair_logits(v, t)
        np.testing.assert_allclose(native, official.logits_per_image.cpu().numpy(), atol=3e-4)
        np.testing.assert_allclose(v, official.image_embeds.cpu().numpy(), atol=3e-5)
        np.testing.assert_allclose(t, official.text_embeds.cpu().numpy(), atol=3e-5)
        with np.load(pilot / "dev_cache/features.npz", allow_pickle=False) as data:
            cached_v, cached_t = data["v"][ix], data["t"][ix]
        np.testing.assert_allclose(v, cached_v, atol=3e-5)
        np.testing.assert_allclose(t, cached_t, atol=3e-5)
        translated = encoder.encode_texts(["Một người không cầm chiếc bánh.", "Nguyễn đang ở Hà Nội."])
        try:
            encoder.encode_texts(["example " * 128])
        except ValueError as error:
            if str(error) != "TEXT_CONTEXT_EXCEEDED":
                raise
        else:
            raise ValueError("Context guard did not reject overflow")
        with exclusive_output(output) as stage:
            np.savez_compressed(
                stage / "forward_parity.npz",
                wrapped_v=v,
                wrapped_t=t,
                native_logits=native,
                official_logits=official.logits_per_image.cpu().numpy(),
            )
            write_json(
                stage / "review.json",
                dict(
                    ids=ids,
                    source_pilot=str(pilot),
                    source_scores_sha256=file_hash(pilot / "zero_scores.npz"),
                    max_native_logit_error=float(
                        np.abs(native - official.logits_per_image.cpu().numpy()).max()
                    ),
                    max_cache_image_error=float(np.abs(v - cached_v).max()),
                    max_cache_text_error=float(np.abs(t - cached_t).max()),
                    frozen=not encoder.model.training
                    and all(not p.requires_grad for p in encoder.model.parameters()),
                    multilingual_tokenize_encode_passed=len(translated) == 2,
                    multilingual_prediction_quality_validated=False,
                    overflow_rejected=True,
                    test_opened=False,
                    wrapper_matches_official_forward=True,
                ),
            )
            seal_files(stage)
    finally:
        for image in images:
            image.close()
    print("Native forward, cache replay, multilingual input and context guard verified", flush=True)


def execute(config_path, stage_name, output, *, device="cpu", encoder_factory=None):
    if stage_name not in {"prepare", "pilot", "zero", "full"}:
        raise ValueError("Invalid stage")
    config = read_json(config_path)
    study, dataset = Path(config["reference_study"]), config["dataset"]
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    train = feature_block(dataset, study / "train_cache", "train")
    indices, support = selection(config, dev, train, stage_name)
    # Recheck exact old support IDs; do not create a new support definition for SigLIP.
    old_support = read_json(study / "few_evaluation/support.json")
    if old_support != support:
        raise ValueError("Support differs from frozen MetaCLIP reference")
    query = {
        **dev,
        **{key: np.asarray(dev[key])[indices] for key in ["v", "t", "labels"]},
        "ids": [dev["ids"][i] for i in indices],
    }
    rows, _, manifest = read_split(dataset, "dev")
    by_id = {r["id"]: r for r in rows}
    samples = [by_id[k] for k in query["ids"]]
    with retained_trial(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=config,
                stage=stage_name,
                ids=query["ids"],
                support=support,
                reference_dev_cache=dev["fingerprint"],
                reference_train_cache=train["fingerprint"],
                source={
                    p: file_hash(p) for p in [str(Path(__file__)), "src/fakeddit_v3/siglip.py", config_path]
                },
                test_opened=False,
                calibration_reused=False,
                note="Exploratory paired dev study, not held-out performance or compute-matched comparison",
            ),
        )
        write_json(out / "truth.json", dict(ids=query["ids"], labels=query["labels"].tolist()))
        if stage_name == "prepare":
            seal_files(out)
            print("Prepared120 dev pilot IDs and five original support sets; no encoder loaded", flush=True)
            return
        verify_assets(config["assets"])
        from transformers import AutoConfig, AutoProcessor

        processor = AutoProcessor.from_pretrained(
            config["assets"], local_files_only=True, use_fast=False, trust_remote_code=False
        )
        context = AutoConfig.from_pretrained(
            config["assets"], local_files_only=True
        ).text_config.max_position_embeddings
        extra_samples = []
        if stage_name == "full":
            train_rows, _, _ = read_split(dataset, "train")
            union = set(k for ids in support.values() for k in ids)
            extra_samples = [r for r in train_rows if r["id"] in union]
        overflow = []
        for row in samples + extra_samples:
            try:
                checked_tokens(processor.tokenizer, [row["text"]], context)
            except ValueError as error:
                if str(error) != "TEXT_CONTEXT_EXCEEDED":
                    raise
                overflow.append(row["id"])
        write_json(
            out / "context_preflight.json",
            dict(
                context=context,
                overflow_ids=overflow,
                checked=len(samples) + len(extra_samples),
                truncation=False,
            ),
        )
        if overflow:
            write_json(
                out / "report.json",
                dict(status="blocked_context_overflow", ids=overflow, quota_changed=False, test_opened=False),
            )
            seal_files(out)
            print(f"Context overflow: {len(overflow)} IDs; report preserved, no samples replaced", flush=True)
            return
        del processor
        import torch

        torch.set_num_threads(4)
        timings = {}
        started = time.perf_counter()
        encoder = encoder_factory() if encoder_factory else SigLIPEncoder(config["assets"], device=device)
        timings["encoder_initialization_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        sig_cache = build_cache(encoder, samples, manifest["cohort"], out / "dev_cache", config["batch_size"])
        timings["dev_encoding_seconds"] = time.perf_counter() - started
        sig_query = {**query, "v": sig_cache["v"], "t": sig_cache["t"]}
        bank = read_json(config["bank"])
        sig_proto = build_prototypes(
            encoder, bank, out / "prototypes", text_batch_size=config["text_batch_size"]
        )
        reference_proto = load_prototypes(study / "prototypes", bank)
        if digest(reference_proto["metadata"]["identity"]["encoder"]) != dev["backbone"]:
            raise ValueError("MetaCLIP prototype/query encoder mismatch")
        results, scores = {}, {}
        for name, block, proto in [("metaclip2", query, reference_proto), ("siglip2", sig_query, sig_proto)]:
            results[name] = {}
            for method in config["zero_methods"]:
                start = time.perf_counter()
                z = predict(block["v"], block["t"], proto, method, image_weight=config["image_weight"])[
                    "scores"
                ]
                scores[f"{name}_{method}"] = z
                results[name][method] = dict(
                    metrics=metrics(query["labels"], z.argmax(1)), scoring_seconds=time.perf_counter() - start
                )
                print(name, method, results[name][method]["metrics"]["macro_f1"], flush=True)
        if stage_name == "full":
            train_sig = build_cache(
                encoder, extra_samples, manifest["cohort"], out / "train_cache", config["batch_size"]
            )
            lookup = {k: i for i, k in enumerate(train["ids"])}
            ix = [lookup[k] for k in train_sig["ids"]]
            sig_train = dict(
                ids=train_sig["ids"], v=train_sig["v"], t=train_sig["t"], labels=train["labels"][ix]
            )
            for name, a, b in [("metaclip2", train, query), ("siglip2", sig_train, sig_query)]:
                folder = out / f"few_{name}"
                folder.mkdir()
                few_controls(a, b, support, config, folder)
        del encoder
        write_json(out / "timings.json", timings)
        np.savez_compressed(out / "zero_scores.npz", **scores)
        for name in results:
            for method in results[name]:
                if (
                    metrics(query["labels"], scores[f"{name}_{method}"].argmax(1))
                    != results[name][method]["metrics"]
                ):
                    raise ValueError("Metric replay mismatch")
        write_json(
            out / "comparison.json",
            dict(
                methods=results,
                test_opened=False,
                stage=stage_name,
                calibrated=False,
                explanation_validated=False,
                fitted_on_dev=False,
                warning="Native SigLIP sigmoid matching scores are not calibrated six-class probabilities",
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/siglip2_trial_v1.json")
    parser.add_argument(
        "--stage", choices=["download", "prepare", "pilot", "zero", "full", "verify"], default="prepare"
    )
    parser.add_argument("--output")
    parser.add_argument("--pilot")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "download":
        download_assets(read_json(args.config)["assets"])
    elif not args.output:
        parser.error("--output is required; existing artifacts are never overwritten")
    elif args.stage == "verify":
        if not args.pilot:
            parser.error("--pilot is required for native forward verification")
        verify_native(args.pilot, args.output, args.device)
    else:
        execute(args.config, args.stage, args.output, device=args.device)
