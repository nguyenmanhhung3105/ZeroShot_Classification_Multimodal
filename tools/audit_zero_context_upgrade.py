"""Independent metrics, all-five-seed runtime replay and conditional paired bootstrap."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.refined_head import load_repaired_head
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_context import load_context_head


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    few = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/support_prior_context_v1")
    sources = [
        root / name
        for name in [
            "teacher_repair_v1",
            "prior_repair_v1",
            "teacher_repair_confirmation_v1",
            "repaired_binary_modes_v1",
            "repaired_stata_v1",
            "context_geometry_v1",
            "context_temperature_v1",
            "context_decoding_v1",
            "context_reference_confirmation_v1",
        ]
    ] + [few]
    metric_count = 0
    for folder in sources:
        verify_files(folder)
        truth = read_json(folder / "truth.json")
        with np.load(folder / "scores.npz") as saved:
            for row in read_json(folder / "runs.json"):
                y = np.array(truth["labels2" if row["task"] == "2way" else "labels6"])
                pred = saved[row["key"]].argmax(1)
                for key, value in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(value, row["metrics"][key], atol=1e-12)
                metric_count += 1
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    dv = feature_block(cfg["dataset"], Path(cfg["study"]) / "dev_cache", "dev")
    # Replay the deployable inductive prior and all grouping seeds of both contextual variants.
    repaired = load_repaired_head("configs/fakeddit_v3/zero_candidate_v4.json")
    with np.load(root / "teacher_repair_confirmation_v1/scores.npz") as saved:
        np.testing.assert_allclose(
            repaired.predict(dv["v"], dv["t"])["scores"], saved["repaired_full"], atol=1e-10
        )
    predictions = {}
    with (
        np.load(root / "context_geometry_v1/scores.npz") as binary,
        np.load(root / "context_temperature_v1/scores.npz") as rawsix,
        np.load(root / "context_decoding_v1/scores.npz") as conservative,
    ):
        for version in ["v1", "v2"]:
            for task in ["2way", "6way"]:
                if version == "v2" and task == "2way":
                    continue
                head = load_context_head(f"configs/fakeddit_v3/zero_context_candidate_{version}.json", task)
                for seed in [11, 23, 37, 53, 71]:
                    result = head.predict_batch(dv["v"], dv["t"], grouping_seed=seed)
                    expected = (
                        binary[f"2way_paired_batch150_k3_seed{seed}_posterior"]
                        if task == "2way"
                        else rawsix[f"6way_paired_temperature25_seed{seed}"]
                        if version == "v1"
                        else conservative[f"6way_fuse0.1_seed{seed}"]
                    )
                    np.testing.assert_allclose(result["scores"], expected, atol=1e-6)
                    np.testing.assert_array_equal(result["scores"].argmax(1), expected.argmax(1))
                    assert np.isfinite(result["logits"]).all() and result["fallback_rows"] == []
                    predictions[(version, task, seed)] = result["scores"].argmax(1)
                print(version, task, "five seeds replayed", flush=True)
    report = dict(
        metric_replays=metric_count,
        inductive_prior_replay=True,
        contextual_runs_replayed=15,
        finite_logits=True,
        test_opened=False,
    )
    # Same examples resampled for every model/seed. This does not remove adaptive dev selection bias.
    intervals = {}
    rng = np.random.default_rng(53)
    with (
        np.load(root / "zero_memory_mix_v1/scores.npz") as oldbinary,
        np.load(root / "refined_mix_confirmation_v1/scores.npz") as oldsix,
    ):
        for task in ["2way", "6way"]:
            y = np.where(dv["labels"] == 0, 0, 1) if task == "2way" else dv["labels"]
            pools = [np.flatnonzero(y == c) for c in np.unique(y)]
            baseline = (
                [oldbinary[f"binary_stata_w0.25_seed{s}"].argmax(1) for s in [11, 23, 37, 53, 71]]
                if task == "2way"
                else [oldsix["full"].argmax(1)] * 5
            )
            newer = [predictions[("v1" if task == "2way" else "v2", task, s)] for s in [11, 23, 37, 53, 71]]
            gains = []
            for _ in range(1000):
                ix = np.concatenate([rng.choice(p, len(p), replace=True) for p in pools])
                gains.append(
                    np.mean(
                        [
                            f1_score(y[ix], a[ix], average="macro") - f1_score(y[ix], b[ix], average="macro")
                            for a, b in zip(newer, baseline, strict=True)
                        ]
                    )
                )
            intervals[task] = np.quantile(gains, [0.025, 0.975]).tolist()
    report["conditional_paired_bootstrap_gain_ci95"] = intervals
    report["bootstrap_warning"] = (
        "Conditional on reused-dev selected method; no independent validation or multiple-search correction."
    )
    report["fewshot_transfer"] = read_json(few / "summary.json")
    report["method_configs_sha256"] = {
        str(p): file_hash(p)
        for p in [
            Path("configs/fakeddit_v3/zero_candidate_v4.json"),
            Path("configs/fakeddit_v3/zero_context_candidate_v1.json"),
            Path("configs/fakeddit_v3/zero_context_candidate_v2.json"),
        ]
    }
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_context_upgrade_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print("Passed", metric_count, "metrics and15 contextual runs; CI", intervals, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
