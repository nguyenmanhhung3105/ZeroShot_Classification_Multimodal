"""Evaluate frozen zero/few-shot choices on every prepared official validate row."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.binary import binary_labels, binary_metrics, fit_binary, group_anchors, predict_binary
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.common import exclusive_output, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes

ROOT = Path("artifacts/fakeddit_v3/studies/20261130T153245Z_fakeddit_zs_v3")
REFERENCE = Path("configs/fakeddit_v3/hierarchy_trials_v1.json")
TASK2 = Path("artifacts/fakeddit_v3/diagnostics/two_tasks_v1/identity.json")


def execute(output):
    ref = read_json(REFERENCE)
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev")
    if len(dev["ids"]) != 2997 or train["cohort"] != dev["cohort"]:
        raise ValueError("Expected the complete 2,997-row official validate split")
    if set(train["ids"]) & set(dev["ids"]) or set(train["group_ids"]) & set(dev["group_ids"]):
        raise ValueError("Train/validate ID or group overlap")

    labels6 = dev["labels"]
    labels2 = binary_labels(labels6)
    prototypes = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    img6, title6 = [unit(prototypes[k].mean(1)) for k in ("image", "title")]
    img2, title2 = group_anchors(img6), group_anchors(title6)
    zero = {
        "6way_weighted_vt": 0.75 * (dev["v"] @ img6.T) + 0.25 * (dev["t"] @ title6.T),
        "2way_weighted_vt": 0.75 * (dev["v"] @ img2.T) + 0.25 * (dev["t"] @ title2.T),
    }

    old_task2 = read_json(TASK2)
    if (
        old_task2["test_opened"] is not False
        or old_task2["train_fingerprint"] != train["fingerprint"]
        or old_task2["cohort"] != train["cohort"]
    ):
        raise ValueError("Frozen support/cohort identity mismatch")
    support2 = old_task2["task2_support"]
    support6 = read_json(study / "few_evaluation/support.json")
    train_index = {sample_id: i for i, sample_id in enumerate(train["ids"])}
    scores, runs = dict(zero), []
    for seed in [11, 23, 37, 53, 71]:
        for task, support_map, c in [("2way", support2, 1), ("6way", support6, 100)]:
            ids = support_map[str(seed)]
            ix = [train_index[k] for k in ids]
            if task == "2way":
                model = fit_binary(
                    train["v"][ix], train["t"][ix], binary_labels(train["labels"][ix]),
                    "semantic_covariance", c, img2, title2,
                )
                z = predict_binary(model, dev["v"], dev["t"])["logits"]
                y, metric_fn = labels2, binary_metrics
            else:
                model = fit_semantic_covariance(
                    train["v"][ix], train["t"][ix], train["labels"][ix], c, img6, title6
                )
                from fakeddit_v3.adaptation import probe_features

                z = predict_affine(model, probe_features(dev["v"], dev["t"], "vtr_raw"))
                y, metric_fn = labels6, metrics
            key = f"few_{task}_seed{seed}"
            scores[key] = z
            runs.append(dict(key=key, task=task, seed=seed, support_ids=ids, metrics=metric_fn(y, z.argmax(1))))

    report = {}
    for task, y, metric_fn in [("2way", labels2, binary_metrics), ("6way", labels6, metrics)]:
        zero_key = f"{task}_weighted_vt"
        selected = [r["metrics"]["macro_f1"] for r in runs if r["task"] == task]
        report[task] = dict(
            n=len(y),
            label_distribution=np.bincount(y, minlength=2 if task == "2way" else 6).tolist(),
            zero_shot=metric_fn(y, zero[zero_key].argmax(1)),
            few_shot_macro_f1_mean=float(np.mean(selected)),
            few_shot_macro_f1_std=float(np.std(selected, ddof=1)),
            few_shot_runs=[r for r in runs if r["task"] == task],
        )
    with exclusive_output(output) as out:
        write_json(out / "plan.json", dict(
            version="full_official_validate_frozen_choices_v1", n_dev=len(dev["ids"]),
            query_ids=dev["ids"], train_fingerprint=train["fingerprint"],
            dev_fingerprint=dev["fingerprint"], support_source=str(TASK2),
            six_support_source=str(study / "few_evaluation/support.json"),
            choices={"task2": {"method": "semantic_covariance", "C": 1},
                     "task6": {"method": "semantic_covariance", "C": 100}},
            calibration="not_applied", test_opened=False,
            note="Frozen choices selected in earlier dev experiments; full validation results are exploratory, not an untouched final test.",
        ))
        write_json(out / "truth.json", dict(ids=dev["ids"], labels_2way=labels2.tolist(), labels_6way=labels6.tolist()))
        write_json(out / "summary.json", report)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
    print(f"Saved full official validate evaluation ({len(dev['ids'])} rows): {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    execute(args.output)
