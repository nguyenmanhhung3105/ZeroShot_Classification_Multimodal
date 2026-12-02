"""Run the archived Fakeddit predict/majority/hierarchy unchanged on current dev features."""

import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from fakeddit_v3.common import file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.workflow import feature_block


def load_legacy(directory):
    name = "legacy_fakeddit_reference"
    directory = Path(directory).resolve()
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return tuple(
        importlib.import_module(name + "." + module) for module in ["fakeddit", "backbone", "evaluate"]
    )


def run_task1_saved(output):
    """Archived binary Task 1 reference on current dev; never load a backbone."""
    import yaml

    from fakeddit_v3.common import exclusive_output
    from fakeddit_v3.evaluation import binary_metrics_from_six

    source = Path("archive/legacy_v2_20261129/src/vlm_project").resolve()
    load_legacy(source)
    task = importlib.import_module("legacy_fakeddit_reference.fakeddit_task1")
    study = Path("artifacts/fakeddit_v3/studies/20261130T124439Z_fakeddit_zs_v2")
    block = feature_block(
        "data/sources/fakeddit_v3/balanced_ctx77_quality_v33", study / "dev_cache", "dev", role="dev_model"
    )
    if len(block["ids"]) != 1497 or block["synthetic"]:
        raise ValueError("Expected real v3.3 dev_model")
    prompts = Path("artifacts/fakeddit_v3/legacy_code_trials/original_predict_20261130_v1")
    verify_files(prompts)
    prototype_encoder = read_json(prompts / "encoder.json")
    query_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "context_length",
        "dtype",
        "preprocessing",
    ]:
        if prototype_encoder[key] != query_encoder[key]:
            raise ValueError("Semantic encoder mismatch: " + key)
    with np.load(prompts / "prototypes.npz", allow_pickle=False) as arrays:
        image, title = arrays["binary_semantic"], arrays["binary_title"]
    spec_path = Path("archive/legacy_v2_20261129/configs/fakeddit_task1.yaml")
    spec = yaml.safe_load(spec_path.read_text())
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                purpose="legacy_task1_binary_reference",
                query_count=1497,
                cohort=block["cohort"],
                specification=spec,
                code_sha256={
                    n: file_hash(source / n)
                    for n in ["fakeddit_task1.py", "diagnostic.py", "adaptation.py", "methods.py"]
                },
                prototype_sha256=file_hash(prompts / "prototypes.npz"),
                weights_loaded=False,
                test_opened=False,
                labels_used_for_fitting=False,
                warning="Transductive binary reference; not main six-way zero-shot method.",
            ),
        )
        write_json(stage / "ids.json", block["ids"])
        write_json(stage / "labels_six.json", block["labels"].tolist())
        started = time.perf_counter()
        predictions, groups = task.predict(block["v"], block["t"], image, title, spec)
        # Ground truth enters only after every posterior is frozen.
        summary = {}
        for method, seed, posterior in predictions:
            name = method if seed is None else f"{method}_seed{seed}"
            np.savez_compressed(stage / (name + ".npz"), posterior=posterior)
            predicted_six = np.where(posterior.argmax(1) == 1, 0, 1)
            value = binary_metrics_from_six(block["labels"], predicted_six)
            summary.setdefault(method, []).append(dict(seed=seed, metrics=value))
        np.savez_compressed(stage / "groups.npz", **groups)
        report = {
            method: dict(
                runs=runs,
                **{
                    key: dict(
                        mean=np.mean([r["metrics"][key] for r in runs], axis=0).tolist(),
                        std=np.std([r["metrics"][key] for r in runs], axis=0, ddof=1).tolist()
                        if len(runs) > 1
                        else None,
                    )
                    for key in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]
                },
            )
            for method, runs in summary.items()
        }
        write_json(stage / "comparison.json", report)
        write_json(
            stage / "status.json",
            dict(
                status="passed",
                seconds=time.perf_counter() - started,
                test_opened=False,
                backbone_loaded=False,
            ),
        )
        seal_files(stage)
    return report


def run(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = Path("archive/legacy_v2_20261129/src/vlm_project").resolve()
    old, backbone, evaluate = load_legacy(source)
    profile_path = Path("archive/legacy_v2_20261129/configs/fakeddit_prompts.json").resolve()
    spec = old.profile(dict(model="metaclip2_vith14", fakeddit=dict(prompt_file=str(profile_path))))
    cache = "artifacts/fakeddit_v3/studies/20261129T194100Z_zs_v1/dev_cache"
    block = feature_block("data/sources/fakeddit_v3/balanced500_ctx77_v32", cache, "dev", role="dev_model")
    if len(block["ids"]) != 1500:
        raise ValueError("Same 1500-query role required")
    plan = dict(
        purpose="legacy_classifier_reference_on_new_cohort",
        query_count=1500,
        cohort=block["cohort"],
        cache_fingerprint=block["fingerprint"],
        source_hashes={
            name: file_hash(source / name)
            for name in ["fakeddit.py", "methods.py", "adaptation.py", "backbone.py", "evaluate.py"]
        },
        profile_sha256=file_hash(profile_path),
        seeds=spec["grouping_seeds"],
        adaptation_group_size=75,
        unchanged_functions=[
            "fakeddit.profile",
            "fakeddit.predict",
            "methods.majority",
            "methods.hierarchy",
            "adaptation.em_dirichlet",
            "adaptation.stata",
            "backbone.Backbone.prototypes",
            "evaluate.publish",
        ],
        adapter_changes=[
            "New cohort/cache reader instead of legacy data reader",
            "Local frozen encoder for missing binary prompts; reuse verified six-class prompt cache",
            "New output destination",
        ],
        excluded=["legacy dataset/cohort", "test", "ancillary DCLIP/Waffle reference generation"],
        binary_mapping="6way True=0 -> old 2way Real=1; all other six-class labels -> old Fake=0",
        main_v3_pipeline_changed=False,
    )
    write_json(output / "reference_plan.json", plan)
    write_json(output / "ids.json", block["ids"])
    write_json(output / "labels_6way.json", block["labels"].tolist())
    write_json(output / "status.json", dict(status="running"))
    previous = Path("artifacts/fakeddit_v3/prompt_trials/legacy6way_20261130_v1")
    verify_files(previous)
    if read_json(previous / "ids.json") != block["ids"]:
        raise ValueError("Prompt reference query mismatch")
    with np.load(previous / "prompts.npz", allow_pickle=False) as p:
        six_image, six_title = p["old_image"].mean(1), p["old_title"].mean(1)
    encoder = MetaCLIPEncoder(read_json("artifacts/fakeddit_v3/assets/runtime-lock.json"), device="cpu")

    class PromptAdapter:
        def __init__(self, frozen_encoder):
            self.encoder = frozen_encoder
            self._prototype_cache = {}
            self._text_batch_size = 4
            self.device, self.torch = "cpu", frozen_encoder.torch

        def encode_texts(self, texts, strict=False):
            return self.encoder.encode_texts(texts)

    adapter = PromptAdapter(encoder)
    print("Encode original binary prompts with original Backbone.prototypes; no image encoding", flush=True)
    means = {
        "6way": {"legacy": six_image},
        "2way": {
            name: backbone.Backbone.prototypes(adapter, bank)
            for name, bank in spec["image_prompts"]["2way"].items()
        },
    }
    text_means = {
        "6way": six_title,
        "2way": backbone.Backbone.prototypes(adapter, spec["text_prompts"]["2way"]),
    }
    write_json(output / "encoder.json", encoder.metadata)
    np.savez_compressed(
        output / "prototypes.npz",
        binary_legacy=means["2way"]["legacy"],
        binary_semantic=means["2way"]["semantic_v1"],
        binary_title=text_means["2way"],
        six_image=six_image,
        six_title=six_title,
    )
    del adapter, encoder
    print("Run original predict(): 1500 queries, 20 groups/seed, seeds 0/1/2", flush=True)
    started = time.perf_counter()
    predictions, diagnostics = old.predict(block["v"], block["t"], means, text_means, spec)
    seconds = time.perf_counter() - started
    np.savez_compressed(output / "majority_diagnostics.npz", **diagnostics)
    records, rows, details = [], [], {}
    for task, method, seed, pred in predictions:
        truth = (
            (block["labels"] == 0).astype(int).astype(str) if task == "2way" else block["labels"].astype(str)
        )
        values = evaluate.metric(truth, pred, list("01" if task == "2way" else "012345"))
        details[f"{task}:{method}:{seed}"] = values.pop("per_class")
        records.append(dict(task=task, method=method, seed=seed, samples=1500, **values))
        rows.extend(
            dict(task=task, method=method, seed=seed, id=i, truth=str(y), predicted=str(p))
            for i, y, p in zip(block["ids"], truth, pred, strict=True)
        )
        print(task, method, seed, values, flush=True)
    evaluate.publish(
        output,
        records,
        rows,
        details,
        {
            **plan,
            "seconds_predict": seconds,
            "test_evaluated": False,
            "old_prediction_code_called_directly": True,
        },
    )
    write_json(output / "status.json", dict(status="passed", seconds_predict=seconds, test_evaluated=False))
    seal_files(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--task1-saved",
        action="store_true",
        help="Run archived binary Task 1 on saved v3.3 features; no encoder",
    )
    args = parser.parse_args()
    try:
        if args.task1_saved:
            run_task1_saved(args.output)
        else:
            run(args.output)
    except BaseException as error:
        p = Path(args.output)
        if p.is_dir() and (p / "reference_plan.json").exists():
            write_json(
                p / "status.json", dict(status="failed", error=type(error).__name__ + ": " + str(error))
            )
        raise
