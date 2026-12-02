"""Unlabeled-reference score bias diagnosis; explicitly separate from reference-free zero-shot."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from fakeddit_v3.binary import group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    parameters = {}
    anchors = {}
    for task in ["2way", "6way"]:
        a = [unit(p[k].mean(1)) for k in ["image", "title"]]
        if task == "2way":
            a = [group_anchors(k) for k in a]
        anchors[task] = a
        # Only scores enter estimation; no train or query labels.
        score = 0.75 * (train["v"] @ a[0].T) + 0.25 * (train["t"] @ a[1].T)
        parameters[task] = dict(mean=score.mean(0), std=np.maximum(score.std(0), 1e-6))
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="unlabeled-score-offset-v1",
                code_sha256=file_hash(__file__),
                regime="Zero-label reference adaptation, not reference-free zero-shot",
                reference_ids=train["ids"],
                reference_fingerprint=train["fingerprint"],
                estimator="Per class score mean/std from2999 unlabeled reference pairs; no label/prior fitting.",
                strengths=[0.25, 0.5, 1],
                test_opened=False,
                dev_selection=False,
            ),
        )
        write_json(
            out / "parameters.json", {k: {n: a.tolist() for n, a in v.items()} for k, v in parameters.items()}
        )
        dev = feature_block(ref["dataset"], study / "dev_cache", "dev")
        if train["cohort"] != dev["cohort"] or set(train["group_ids"]) & set(dev["group_ids"]):
            raise ValueError("Split mismatch")
        rows = []
        arrays = {}
        for task in ["2way", "6way"]:
            y = (dev["labels"] > 0).astype(int) if task == "2way" else dev["labels"]
            a = anchors[task]
            z = 0.75 * (dev["v"] @ a[0].T) + 0.25 * (dev["t"] @ a[1].T)
            mu = parameters[task]["mean"]
            std = parameters[task]["std"]
            variants = {"baseline": z, "common_offset_control": z - mu.mean(), "class_zscore": (z - mu) / std}
            for strength in [0.25, 0.5, 1]:
                variants[f"class_offset_{strength}"] = z - strength * mu
                variants[f"permuted_offset_control_{strength}"] = z - strength * np.roll(mu, 1)
            for name, value in variants.items():
                k = task + "/" + name
                arrays[k] = value
                pred = value.argmax(1)
                rows.append(
                    dict(
                        key=k,
                        task=task,
                        method=name,
                        macro_f1=float(f1_score(y, pred, average="macro")),
                        recall=recall_score(y, pred, average=None).tolist(),
                        confusion=confusion_matrix(y, pred).tolist(),
                    )
                )
            np.testing.assert_array_equal(variants["common_offset_control"].argmax(1), z.argmax(1))
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels2=(dev["labels"] > 0).astype(int).tolist(),
                labels6=dev["labels"].tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print([(r["key"], round(r["macro_f1"] * 100, 3)) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.output)
