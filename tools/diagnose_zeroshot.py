"""Bounded dev diagnostic: encode 36 revised prompts, reuse query features, never test."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, read_json, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import build_prototypes, load_prototypes, predict


def run(output):
    repo = Path(__file__).resolve().parents[1]
    source = repo / "artifacts/fakeddit_v3/studies/20261129T194100Z_zs_v1"
    config_root = repo / "configs/fakeddit_v3"
    old_bank = read_json(source / "bank.json")
    new_bank = read_json(config_root / "zeroshot_bank_v2.json")
    config = read_json(config_root / "zeroshot_v2.json")
    block = feature_block(
        repo / "data/sources/fakeddit_v3/balanced500_ctx77_v32",
        source / "dev_cache",
        "dev",
        role="dev_model",
    )
    if len(block["ids"]) != 1500 or block["synthetic"]:
        raise ValueError("Expected the existing real 1500-query dev role")
    old_proto = load_prototypes(source / "prototypes", old_bank)
    lock = read_json(repo / "artifacts/fakeddit_v3/assets/runtime-lock.json")
    query_encoder = old_proto["metadata"]["identity"]["encoder"]
    # Explicit diagnostic permits CPU prompt / CUDA query runtime, never changes
    # production fingerprints or claims byte-identical runtime environments.
    for key in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "context_length",
        "dtype",
        "preprocessing",
    ]:
        if lock[key] != query_encoder[key]:
            raise ValueError("Semantic encoder mismatch: " + key)
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                purpose="exploratory_dev_factorial_diagnostic",
                query_count=1500,
                image_encoding=False,
                train=False,
                test_opened=False,
                bank=new_bank,
                config=config,
                query_encoder=query_encoder,
                warning="CPU prompts/CUDA queries; same locked weights/tokenizer/preprocessing. Not a held-out result.",
            ),
        )
        write_json(stage / "ids.json", block["ids"])
        write_json(stage / "labels.json", block["labels"].tolist())
        encoder = MetaCLIPEncoder(lock, device="cpu")
        revised = build_prototypes(encoder, new_bank, stage / "prototypes_v2", text_batch_size=4)
        del encoder
        report = {}
        # Cross prompt revision with fusion revision; do not select a winning seed.
        methods = [m for m in config["methods"] if m not in ["random_prompt", "shuffled_relation"]]
        for bank_name, proto in [("v1", old_proto), ("v2", revised)]:
            for method in methods:
                out = predict(block["v"], block["t"], proto, method, scale=config["routing_scale"])
                name = bank_name + "_" + method
                np.savez_compressed(stage / (name + ".npz"), **out)
                report[name] = dict(
                    metrics=metrics(block["labels"], out["scores"].argmax(1)),
                    predicted_counts=np.bincount(out["scores"].argmax(1), minlength=6).tolist(),
                    branch_counts=[
                        np.bincount(out["branches"][:, j].argmax(1), minlength=6).tolist() for j in range(3)
                    ],
                )
                print(name, report[name]["metrics"]["macro_f1"], flush=True)
        write_json(stage / "comparison.json", report)
        seal_files(stage)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New immutable diagnostic directory")
    args = parser.parse_args()
    run(args.output)
