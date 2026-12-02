"""Offline first-token label scorer. This worker never reads dataset ground-truth labels."""

import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fakeddit_v3.common import file_hash, read_json, safe_path, seal_files, verify_files, write_json
from fakeddit_v3.vlm_reference import classification_prompt, label_token_ids, restrict_scores


def execute(prepared, output):
    prepared = safe_path(prepared)
    packet = read_json(prepared / "inputs.json")
    if file_hash(prepared / "inputs.json") != read_json(prepared / "checksums.json")["inputs.json"]:
        raise ValueError("Input packet checksum mismatch")
    cfg = packet["config"]
    if packet["test_opened"] is not False or len(packet["samples"]) != 24 or cfg["maximum_predictions"] != 60:
        raise ValueError("Bounded24-sample dev packet required")
    assets = safe_path(cfg["assets"])
    verify_files(assets)
    origin = read_json(assets / "origin.json")
    if origin["repo"] != cfg["model_repo"] or origin["revision"] != cfg["model_revision"]:
        raise ValueError("Checkpoint revision mismatch")
    os.environ.update(
        HF_HOME=str(assets.parent / "qwen_public_cache/hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image, ImageOps

    if importlib.metadata.version("mlx-vlm") != "0.3.4":
        raise ValueError("Backend pin mismatch")
    target = safe_path(output)
    target.mkdir(parents=True, exist_ok=False)
    try:
        model, processor = load(str(assets), trust_remote_code=False, local_files_only=True)
        model.eval()
        model.freeze()
        mx.random.seed(cfg["seed"])
        if tree_flatten(model.trainable_parameters()):
            raise ValueError("Reference must remain frozen")
        model_config = read_json(assets / "config.json")
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        tokens = {task: label_token_ids(tokenizer, 2 if task == "2way" else 6) for task in cfg["tasks"]}
        runtime = dict(
            model=origin,
            backend={
                k: importlib.metadata.version(k)
                for k in ["mlx-vlm", "mlx", "mlx-lm", "transformers", "Pillow", "numpy"]
            },
            label_token_ids=tokens,
            maximum_image_side=cfg["maximum_image_side"],
            maximum_prompt_tokens=cfg["maximum_prompt_tokens"],
            processor_use_fast=True,
            processor_tensor_backend="pytorch_cpu_then_numpy_to_mlx",
            execution_mode="live_local_reference",
            classifier="restricted_first_token_scores_no_text_generation",
            test_opened=False,
        )
        write_json(target / "runtime.json", runtime)
        records = []
        for row in packet["samples"]:
            image_path = safe_path(row["image"])
            if file_hash(image_path) != row["image_sha256"]:
                raise ValueError("Image content changed")
            with Image.open(image_path) as source:
                source.load()
                image = ImageOps.contain(
                    ImageOps.exif_transpose(source).convert("RGB"),
                    (cfg["maximum_image_side"], cfg["maximum_image_side"]),
                    Image.Resampling.BICUBIC,
                )
            calls = [(task, "joint") for task in cfg["tasks"]]
            if row["id"] in packet["ablation_ids"]:
                calls.extend([("6way", "image_only"), ("6way", "title_only")])
            for task, mode in calls:
                prompt, labels = classification_prompt(row["title"], task, include_title=mode != "image_only")
                formatted = apply_chat_template(
                    processor, model_config, prompt, num_images=0 if mode == "title_only" else 1
                )
                started = time.perf_counter()
                if mode == "title_only":
                    inputs = tokenizer(formatted, return_tensors="pt", truncation=False)
                else:
                    inputs = processor(
                        text=[formatted], images=[image], return_tensors="pt", padding=True, truncation=False
                    )
                values = {k: mx.array(v.cpu().numpy()) for k, v in inputs.items()}
                ids = values.pop("input_ids")
                pixels = values.pop("pixel_values", None)
                mask = values.pop("attention_mask", None)
                if ids.size > cfg["maximum_prompt_tokens"]:
                    raise ValueError("TEXT_CONTEXT_EXCEEDED_NO_TRUNCATION")
                logits = model(ids, pixels, mask=mask, **values).logits[0, -1, :].astype(mx.float32)
                logprobs = logits - mx.logsumexp(logits)
                mx.eval(logprobs)
                label_values = np.asarray(logprobs)[tokens[task]].astype(float).tolist()
                result = restrict_scores(label_values, list(range(len(labels))))
                record = dict(
                    id=row["id"],
                    task=task,
                    mode=mode,
                    labels=labels,
                    prompt_version=cfg["prompt_version"],
                    prompt_tokens=int(ids.size),
                    latency_seconds=time.perf_counter() - started,
                    original_title_sha256=row["text_sha256"],
                    image_sha256=row["image_sha256"],
                    **result,
                )
                records.append(record)
                with (target / "predictions.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    "VLM label scored",
                    len(records),
                    "/",
                    cfg["maximum_predictions"],
                    row["id"],
                    task,
                    mode,
                    flush=True,
                )
                del logits, logprobs, values, inputs
                mx.clear_cache()
            image.close()
        if len(records) != cfg["maximum_predictions"]:
            raise ValueError("No silent prediction quota change")
        write_json(
            target / "completed.json",
            dict(
                complete=True,
                predictions=len(records),
                test_opened=False,
                input_packet_sha256=file_hash(prepared / "inputs.json"),
                ground_truth_read_by_worker=False,
                generated_explanations=False,
            ),
        )
        seal_files(target)
    except BaseException as error:
        write_json(
            target / "failure.json",
            dict(complete=False, type=type(error).__name__, message=str(error), test_opened=False),
        )
        seal_files(target)
        raise


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.prepared, a.output)
