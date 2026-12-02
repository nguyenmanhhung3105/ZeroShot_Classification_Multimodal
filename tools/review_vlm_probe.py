"""Evaluate sealed label-only predictions after the offline worker has finished."""

import argparse
import json
from pathlib import Path

import numpy as np

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.vlm_reference import classification_prompt, restrict_scores


def checked_records(packet, records):
    expected = []
    for row in packet["samples"]:
        expected.extend((row["id"], task, "joint") for task in packet["config"]["tasks"])
        if row["id"] in packet["ablation_ids"]:
            expected.extend((row["id"], "6way", mode) for mode in ["image_only", "title_only"])
    if [(r["id"], r["task"], r["mode"]) for r in records] != expected:
        raise ValueError("Prediction order, coverage or quota mismatch")
    lookup = {r["id"]: r for r in packet["samples"]}
    for record in records:
        row = lookup[record["id"]]
        _, labels = classification_prompt(row["title"], record["task"])
        if (
            record["labels"] != labels
            or record["image_sha256"] != row["image_sha256"]
            or record["original_title_sha256"] != row["text_sha256"]
            or len(record["raw_label_logprobs"]) != len(labels)
            or record["prompt_version"] != packet["config"]["prompt_version"]
        ):
            raise ValueError("Prediction contract mismatch")
        replay = restrict_scores(record["raw_label_logprobs"], list(range(len(labels))))
        if record["predicted_label"] != replay["predicted_label"]:
            raise ValueError("Prediction differs from saved label scores")
        np.testing.assert_allclose(record["restricted_scores"], replay["restricted_scores"], atol=1e-12)
    return records


def execute(prepared, source, baseline, output):
    prepared, source, baseline = map(Path, [prepared, source, baseline])
    for folder in [prepared, source, baseline]:
        verify_files(folder)
    packet = read_json(prepared / "inputs.json")
    truth = read_json(prepared / "truth.json")
    done = read_json(source / "completed.json")
    runtime = read_json(source / "runtime.json")
    cfg = packet["config"]
    if (
        done["complete"] is not True
        or done["test_opened"] is not False
        or done["input_packet_sha256"] != file_hash(prepared / "inputs.json")
        or done["ground_truth_read_by_worker"] is not False
        or runtime["model"]["revision"] != cfg["model_revision"]
        or truth["ids"] != [r["id"] for r in packet["samples"]]
    ):
        raise ValueError("Unfinished or changed reference identity")
    with (source / "predictions.jsonl").open() as stream:
        records = checked_records(packet, [json.loads(line) for line in stream])
    base_truth = read_json(baseline / "truth.json")
    base_plan = read_json(baseline / "plan.json")
    if base_plan["cohort"] != packet["cohort"] or base_plan["test_opened"] is not False:
        raise ValueError("Baseline cohort mismatch")
    index = {key: i for i, key in enumerate(base_truth["ids"])}
    selected = [index[key] for key in truth["ids"]]
    np.testing.assert_array_equal(np.asarray(base_truth["labels_6way"])[selected], truth["labels_6way"])
    runs = []
    with np.load(baseline / "scores.npz", allow_pickle=False) as saved:
        for task in cfg["tasks"]:
            metric = binary_metrics if task == "2way" else metrics
            y = np.asarray(truth["labels_" + task])
            rows = [r for r in records if r["task"] == task and r["mode"] == "joint"]
            runs.append(
                dict(
                    task=task,
                    method="qwen_joint",
                    n=len(y),
                    metrics=metric(y, [r["predicted_label"] for r in rows]),
                )
            )
            z = saved["zero_" + task + "_center"][selected]
            runs.append(
                dict(task=task, method="metaclip_center_same_ids", n=len(y), metrics=metric(y, z.argmax(1)))
            )
        for mode in ["joint", "image_only", "title_only"]:
            rows = [
                r
                for r in records
                if r["task"] == "6way" and r["mode"] == mode and r["id"] in packet["ablation_ids"]
            ]
            lookup = dict(zip(truth["ids"], truth["labels_6way"], strict=True))
            y = np.asarray([lookup[r["id"]] for r in rows])
            runs.append(
                dict(
                    task="6way",
                    method="ablation_" + mode,
                    n=len(y),
                    metrics=metrics(y, [r["predicted_label"] for r in rows]),
                )
            )
    with exclusive_output(output) as out:
        write_json(out / "runs.json", runs)
        write_json(
            out / "provenance.json",
            dict(
                prepared=str(prepared),
                source=str(source),
                baseline=str(baseline),
                cohort=packet["cohort"],
                model_revision=cfg["model_revision"],
                test_opened=False,
                full_cohort_result=False,
                note="24-sample adaptive dev micro-pilot; conditional label scores uncalibrated; no full-cohort superiority claim",
            ),
        )
        seal_files(out)
    print([(r["task"], r["method"], r["n"], r["metrics"]["macro_f1"]) for r in runs])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--baseline", default="artifacts/fakeddit_v3/diagnostics/full_frame_dev_v1")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.prepared, a.source, a.baseline, a.output)
