"""Fixed observable-subtype prompt experiment; bounded text encoding, saved queries."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import build_prototypes, predict, predict_representation, validate_bank


def execute(study, dataset, bank_path, output):
    study = Path(study)
    verify_files(study)
    block = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    bank = read_json(bank_path)
    validate_bank(bank)
    if bank.get("image_observability") != [True, True, True, False, True, True]:
        raise ValueError("Unexpected predeclared observability mask")
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    old = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for k in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if old[k] != lock[k]:
            raise ValueError("Backbone identity mismatch")
    methods = [
        "prototype_image",
        "prototype_title",
        "prototype_vt",
        "max_image",
        "max_title",
        "max_vt",
        "observable_vt",
        "observable_max_vt",
        "observable_vt_standard",
        "observable_max_vt_standard",
    ]
    torch.set_num_threads(4)
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                version="observable-subtypes-v1",
                methods=methods,
                fitted_with_support=False,
                query_labels_used_for_prediction=False,
                test_opened=False,
                class_modality_weights=[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0, 1], [0.5, 0.5], [0.5, 0.5]],
                cohort=block["cohort"],
                cache=block["fingerprint"],
                bank=bank,
                maximum_text_prompts=54,
                source=file_hash(Path(__file__)),
                note="Exploratory after reused dev audits; no automatic adoption",
            ),
        )
        print("Encode 54 text prompts only; no image encoding, support or test access", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        proto = build_prototypes(encoder, bank, stage / "prototypes", control_seeds=(), text_batch_size=8)
        del encoder
        scores, summary = {}, {}
        for method in methods:
            scorer = predict if method.startswith("prototype_") else predict_representation
            base = "max_vt" if "max" in method else "prototype_vt"
            if method.startswith("observable_"):
                out = (predict_representation if "max" in method else predict)(
                    block["v"], block["t"], proto, base
                )
                branches = out["branches"][:, :2, :].copy()
                if method.endswith("_standard"):
                    branches = (branches - branches.mean(-1, keepdims=True)) / np.maximum(
                        branches.std(-1, keepdims=True), 1e-6
                    )
                alpha = np.array([[0.5] * 6, [0.5] * 6], dtype=np.float32)
                alpha[:, 3] = [0, 1]
                z = (branches * alpha[None]).sum(1)
            else:
                z = scorer(block["v"], block["t"], proto, method)["scores"]
            scores[method] = z
            summary[method] = metrics(block["labels"], z.argmax(1))
            print(method, summary[method]["macro_f1"], flush=True)
        np.savez_compressed(stage / "dev_scores.npz", **scores)
        write_json(stage / "dev_labels.json", dict(ids=block["ids"], labels=block["labels"].tolist()))
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as saved:
            for method, result in summary.items():
                if metrics(block["labels"], saved[method].argmax(1)) != result:
                    raise ValueError("Prompt evaluation replay mismatch")
        write_json(
            stage / "comparison.json",
            dict(methods=summary, metric_runs_replayed=len(summary), test_opened=False),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bank", default="configs/fakeddit_v3/zeroshot_bank_v3.json")
    args = parser.parse_args()
    execute(args.study, args.dataset, args.bank, args.output)
