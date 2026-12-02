"""Replay six-way error ranks and relative margins; no inference or test access."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.ambiguity import ambiguity_report
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics


def execute(source, output):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    truth = read_json(source / "truth.json")
    cfg = read_json(plan["config"]["reference_config"])
    if plan["test_opened"] is not False or plan["full_cohort_result"] is not True:
        raise ValueError("Completed test-closed dev source required")
    y = np.asarray(truth["labels_6way"], dtype=int)
    records, prediction = {}, {}
    with np.load(source / "scores.npz", allow_pickle=False) as scores:
        keys = ["zero_6way_center"] + [f"few_6way_center_{s}" for s in cfg["seeds"]]
        for key in keys:
            z = scores[key]
            records[key] = dict(metrics=metrics(y, z.argmax(1)), **ambiguity_report(z, y))
            prediction[key] = z.argmax(1)
    stack = np.stack([prediction[f"few_6way_center_{s}"] for s in cfg["seeds"]])
    correct = stack == y[None, :]
    same = np.all(stack == stack[:1], axis=0)
    wrong_count = (~correct).sum(0)
    n_errors = sum(records[f"few_6way_center_{s}"]["errors"] for s in cfg["seeds"])
    second = sum(records[f"few_6way_center_{s}"]["wrong_with_gold_in_top2"] for s in cfg["seeds"])
    summary = dict(
        zero=records["zero_6way_center"],
        few_seed_mean_macro_f1=float(
            np.mean([records[f"few_6way_center_{s}"]["metrics"]["macro_f1"] for s in cfg["seeds"]])
        ),
        few_error_prediction_events=n_errors,
        few_wrong_with_gold_second=second,
        few_wrong_second_fraction=second / n_errors,
        few_unique_always_correct=int(correct.all(0).sum()),
        few_unique_always_wrong=int((~correct).all(0).sum()),
        few_unique_same_wrong_label_every_seed=int(((~correct).all(0) & same).sum()),
        few_unique_correctness_varies_by_seed=int(((wrong_count > 0) & (wrong_count < len(stack))).sum()),
        interpretation="Gold rank2 does not imply a small margin; relative margin is not calibrated confidence. Association does not prove indecision causes errors. Five prediction events can refer to the same ID.",
    )
    with exclusive_output(output) as out:
        write_json(out / "report.json", summary)
        write_json(out / "per_seed.json", records)
        write_json(
            out / "provenance.json",
            dict(
                source=str(source),
                cohort=plan["cohort"],
                ids=truth["ids"],
                seeds=cfg["seeds"],
                test_opened=False,
                no_new_inference=True,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        np.savez_compressed(out / "error_replay.npz", truth=y, **prediction)
        seal_files(out)
    print({k: v for k, v in summary.items() if k != "zero"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="artifacts/fakeddit_v3/diagnostics/full_frame_dev_v1")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.source, a.output)
