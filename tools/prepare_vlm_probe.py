"""Prepare a label-free local VLM input packet; no model download or inference."""

import argparse
from pathlib import Path

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import read_split
from fakeddit_v3.workflow import feature_block


def execute(config_path, output):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if (
        cfg["test_enabled"] is not False
        or cfg["maximum_samples"] != 24
        or cfg["samples_per_class"] != 4
        or cfg["maximum_predictions"] != 60
    ):
        raise ValueError("Explicit24-sample/60-call dev probe required")
    dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
    rows, _, _ = read_split(ref["dataset"], "dev")
    lookup = {r["id"]: r for r in rows}
    chosen = []
    ablation = []
    for c in range(6):
        candidates = [i for i, y in enumerate(dev["labels"]) if y == c]
        indices = sorted(candidates, key=lambda i: digest([cfg["selection_salt"], dev["ids"][i]]))[:4]
        if len(indices) != 4:
            raise ValueError("No silent quota reduction")
        chosen.extend(indices)
        ablation.append(dev["ids"][indices[0]])
    samples = []
    for i in chosen:
        row = lookup[dev["ids"][i]]
        if file_hash(row["image"]) != row["image_sha256"]:
            raise ValueError("Input image hash mismatch")
        samples.append(
            dict(
                id=row["id"],
                image=row["image"],
                image_sha256=row["image_sha256"],
                title=row["text"],
                text_sha256=digest(row["text"]),
            )
        )
    with exclusive_output(output) as out:
        packet = dict(
            config=cfg,
            samples=samples,
            ablation_ids=ablation,
            cohort=dev["cohort"],
            feature_fingerprint=dev["fingerprint"],
            test_opened=False,
        )
        # No ground-truth labels, community IDs or predictions enter the worker packet.
        write_json(out / "inputs.json", packet)
        write_json(
            out / "truth.json",
            dict(
                ids=[s["id"] for s in samples],
                labels_6way=dev["labels"][chosen].tolist(),
                labels_2way=(dev["labels"][chosen] > 0).astype(int).tolist(),
            ),
        )
        write_json(
            out / "plan.json",
            dict(
                status="prepared_not_executed",
                maximum_samples=24,
                maximum_predictions=60,
                packet_sha256=file_hash(out / "inputs.json"),
                model_downloaded=False,
                test_opened=False,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    print("Prepared24 dev inputs,60 maximum label-only calls; no weights loaded:", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/qwen_zero_probe_v1.json")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    execute(args.config, args.output)
