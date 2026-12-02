"""Archived DCLIP/Waffle prompt reference: bounded text encoding, saved dev queries only."""

import argparse
import contextlib
import importlib
import io
import runpy
import time
from pathlib import Path

import numpy as np

from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import binary_metrics_from_six, metrics
from fakeddit_v3.workflow import feature_block


def prepare(output):
    loader = runpy.run_path(str(Path(__file__).with_name("try_legacy_code.py")))["load_legacy"]
    loader("archive/legacy_v2_20261129/src/vlm_project")
    paper = importlib.import_module("legacy_fakeddit_reference.paper")
    sources = paper.verify_sources()
    api = paper.author_api()
    profile_path = Path("archive/legacy_v2_20261129/configs/fakeddit_prompts.json")
    profile = read_json(profile_path)
    trials = []
    with exclusive_output(output) as stage:
        for task in ["2way", "6way"]:
            names = profile["names"][task]
            descriptors = read_json(f"archive/legacy_v2_20261129/configs/descriptors/fakeddit_{task}.json")
            converted = stage / f"descriptors_{task}.json"
            write_json(converted, {name: descriptors["descriptors"][label] for label, name in names.items()})
            for method, seed in [("dclip", None)] + [("waffle", s) for s in range(7)]:
                with contextlib.redirect_stdout(io.StringIO()):
                    prompts, _ = paper.generate_prompts(
                        api, method, list(names.values()), converted, 15, seed or 0
                    )
                if list(prompts) != list(names.values()):
                    raise ValueError("Archived prompt order mismatch")
                trials.append(
                    dict(
                        task=task,
                        method=method,
                        seed=seed,
                        labels=list(names),
                        prompts=prompts,
                        descriptor_provenance=descriptors["provenance"],
                    )
                )
        texts = list(dict.fromkeys(t for trial in trials for rows in trial["prompts"].values() for t in rows))
        write_json(
            stage / "plan.json",
            dict(
                version="legacy_prompt_reference_v1",
                sources=sources,
                trials=trials,
                texts=texts,
                unique_prompt_count=len(texts),
                image_encoding=False,
                train=False,
                test_enabled=False,
                query_count=1497,
                cohort="ff8752e7e7ed2bda15af81a3095db92989202f0cfc793edcb86f067b15e09c56",
                aggregation_controls=["legacy_mean", "unit_mean"],
                modality="image_only",
                source_profile_sha256=file_hash(profile_path),
                generator_sha256=file_hash(Path(paper.__file__)),
                warning="Manually authored legacy descriptors; not original-paper benchmark results. Seven original Waffle seeds; no seed selection.",
            ),
        )
        seal_files(stage)


def score_trial(features, vectors, trial, aggregation):
    """Label-free scoring; labels are accessed only by the separate evaluator."""
    if aggregation not in ["legacy_mean", "unit_mean"]:
        raise ValueError("Unknown aggregation")
    prototypes = np.stack([vectors[rows].mean(0) for rows in trial])
    if aggregation == "unit_mean":
        prototypes = unit(prototypes)
    return features @ prototypes.T


def execute(plan_root, output, *, batch_size=8):
    verify_files(plan_root)
    plan = read_json(Path(plan_root) / "plan.json")
    if plan["test_enabled"] is not False or plan["image_encoding"] or batch_size < 1:
        raise ValueError("Unsafe reference plan")
    study = Path("artifacts/fakeddit_v3/studies/20261130T124439Z_fakeddit_zs_v2")
    block = feature_block(
        "data/sources/fakeddit_v3/balanced_ctx77_quality_v33", study / "dev_cache", "dev", role="dev_model"
    )
    if len(block["ids"]) != plan["query_count"] or block["cohort"] != plan["cohort"]:
        raise ValueError("Reference cohort/query mismatch")
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    query_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "context_length",
        "dtype",
        "preprocessing",
    ]:
        if lock[key] != query_encoder[key]:
            raise ValueError("Query/prompt semantic encoder mismatch: " + key)
    with exclusive_output(output) as stage:
        write_json(stage / "plan.json", plan)
        write_json(stage / "ids.json", block["ids"])
        write_json(stage / "labels_six.json", block["labels"].tolist())
        print(f"Encode {len(plan['texts'])} unique prompts; no image encoding, train or test", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        write_json(stage / "encoder.json", encoder.metadata)
        started = time.perf_counter()
        encoded = []
        for start in range(0, len(plan["texts"]), batch_size):
            encoded.append(encoder.encode_texts(plan["texts"][start : start + batch_size]))
            print(f"PROMPTS {min(start + batch_size, len(plan['texts']))}/{len(plan['texts'])}", flush=True)
        vectors = np.concatenate(encoded)
        del encoder
        np.savez_compressed(stage / "text_features.npz", vectors=vectors)
        lookup = {text: i for i, text in enumerate(plan["texts"])}
        # Freeze every posterior before consulting evaluation labels.
        frozen = []
        for trial in plan["trials"]:
            groups = [[lookup[t] for t in rows] for rows in trial["prompts"].values()]
            for aggregation in plan["aggregation_controls"]:
                scores = score_trial(block["v"], vectors, groups, aggregation)
                key = f"{trial['task']}_{trial['method']}_{aggregation}"
                folder = stage / key / ("fixed" if trial["seed"] is None else f"seed_{trial['seed']}")
                folder.mkdir(parents=True)
                np.savez_compressed(folder / "scores.npz", scores=scores)
                frozen.append((trial, aggregation, key, folder, scores))
        report = {}
        for trial, _aggregation, key, folder, scores in frozen:
            predicted = scores.argmax(1)
            if trial["task"] == "2way":
                # Archived class order Fake=0, Real=1.
                result = binary_metrics_from_six(block["labels"], np.where(predicted == 1, 0, 1))
                derived = None
            else:
                result = metrics(block["labels"], predicted)
                derived = binary_metrics_from_six(block["labels"], predicted)
            write_json(folder / "metrics.json", result)
            if derived is not None:
                write_json(folder / "derived_binary.json", derived)
            report.setdefault(key, []).append(
                dict(seed=trial["seed"], metrics=result, derived_binary=derived)
            )
        comparison = {
            name: dict(
                runs=runs,
                **{
                    metric: dict(
                        mean=np.mean([r["metrics"][metric] for r in runs], axis=0).tolist(),
                        std=np.std([r["metrics"][metric] for r in runs], axis=0, ddof=1).tolist()
                        if len(runs) > 1
                        else None,
                    )
                    for metric in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]
                },
            )
            for name, runs in report.items()
        }
        write_json(stage / "comparison.json", comparison)
        write_json(
            stage / "status.json",
            dict(
                status="passed",
                unique_prompt_count=len(plan["texts"]),
                text_seconds=time.perf_counter() - started,
                query_count=len(block["ids"]),
                test_opened=False,
                image_encoding=False,
                train=False,
                plan_fingerprint=digest(plan),
                warning="CPU prompts and cached CUDA queries; matching semantic encoder identity, different runtime. Post-hoc dev only.",
            ),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plan")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.output)
    else:
        if not args.plan:
            parser.error("--plan required for execution")
        execute(args.plan, args.output, batch_size=args.batch_size)
