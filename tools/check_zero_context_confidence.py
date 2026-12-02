"""Diagnostic confidence metrics only: no temperature or review threshold fitted on dev."""

from pathlib import Path

import numpy as np
from calibrate_train_selected import confidence

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    paths = [
        "context_geometry_v1",
        "context_temperature_v1",
        "context_decoding_v1",
        "refined_mix_confirmation_v1",
        "zero_memory_mix_v1",
    ]
    for name in paths:
        verify_files(root / name)
    truth = read_json(root / "context_geometry_v1/truth.json")
    records = []
    for task, method, source, key_template in [
        ("2way", "old_prompt_stata", "zero_memory_mix_v1", "binary_stata_w0.25_seed{seed}"),
        ("2way", "style_stata150", "context_geometry_v1", "2way_paired_batch150_k3_seed{seed}_posterior"),
        ("6way", "v2", "refined_mix_confirmation_v1", "full"),
        ("6way", "context_raw", "context_temperature_v1", "6way_paired_temperature25_seed{seed}"),
        ("6way", "context_conservative", "context_decoding_v1", "6way_fuse0.1_seed{seed}"),
    ]:
        y = np.array(truth["labels2" if task == "2way" else "labels6"])
        with np.load(root / source / "scores.npz") as saved:
            for seed in [11, 23, 37, 53, 71]:
                p = saved[key_template.format(seed=seed)]
                z = np.log(np.maximum(np.asarray(p, dtype=float), 1e-15))
                m = confidence(z, y)
                m.pop("bins")
                records.append(
                    dict(
                        task=task,
                        method=method,
                        grouping_seed=seed,
                        metrics=m,
                        zero_probability_entries=int((p == 0).sum()),
                    )
                )
    summary = []
    for method in sorted({r["method"] for r in records}):
        rr = [r for r in records if r["method"] == method]
        summary.append(
            dict(
                method=method,
                task=rr[0]["task"],
                **{k: float(np.mean([r["metrics"][k] for r in rr])) for k in ["nll", "brier", "ece"]},
            )
        )
    # Evaluate selected-reference label purity only after the selection has been frozen.
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    tr = feature_block(cfg["dataset"], Path(cfg["study"]) / "train_cache", "train")
    ix = {k: i for i, k in enumerate(tr["ids"])}
    ids = read_json(root / "teacher_repair_v1/pseudo_ids.json")
    purity = {
        name: np.bincount(tr["labels"][[ix[k] for k in ids[name][0]]], minlength=6).tolist()
        for name in ["6way_original_K200", "6way_refined_K200"]
    }
    report = dict(
        records=records,
        summary=summary,
        post_fit_true_memory_label_counts=purity,
        probability_floor_for_nll=1e-15,
        temperature_fitted=False,
        threshold_fitted=False,
        test_opened=False,
        warning="Exploratory dev confidence diagnostics, not calibration or deployment guarantees. True labels used solely for post-fit reference-purity audit.",
    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_context_confidence_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print(summary)
    print(purity)


if __name__ == "__main__":
    run()
