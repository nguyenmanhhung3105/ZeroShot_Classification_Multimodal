"""Independent metrics, six-way inductive replay and few-shot exported-head replay."""

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.pseudo_memory import memory_density
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_refined_memory


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    few = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997")
    sources = [
        root / "diverse_memory_transfer_v1",
        root / "refinement_bridge_v1",
        root / "refined_mix_v1",
        root / "refined_mix_confirmation_v1",
        few / "memory_feature_bridge_v1",
        few / "refined_feature_bridge_v1",
    ]
    count = 0
    for folder in sources:
        verify_files(folder)
        truth = read_json(folder / "truth.json")
        with np.load(folder / "scores.npz") as saved:
            for row in read_json(folder / "runs.json"):
                y = np.array(truth["labels2" if row["task"] == "2way" else "labels6"])
                pred = saved[row["key"]].argmax(1)
                for name, value in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(value, row["metrics"][name], atol=1e-12)
                count += 1
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    old = root / "zero_memory_confirmation_v1"
    ref = root / "refined_mix_confirmation_v1"
    verify_files(old)
    with np.load(old / "states/full.npz") as loaded:
        state = dict(loaded)
    with np.load(ref / "states/full.npz") as loaded:
        assignment = loaded["assignments"]
        reference = x[loaded["reference_indices"]]
    actual = predict_refined_memory(dv["v"], dv["t"], state, reference, assignment)["scores"]
    with np.load(ref / "scores.npz") as saved:
        np.testing.assert_allclose(actual, saved["full"], atol=1e-10)
        baseline = saved["baseline"].argmax(1)
    np.testing.assert_allclose(
        predict_refined_memory(dv["v"][:1], dv["t"][:1], state, reference, assignment)["scores"],
        actual[:1],
        atol=1e-10,
    )
    order = np.random.default_rng(11).permutation(len(q))
    np.testing.assert_allclose(
        predict_refined_memory(dv["v"][order], dv["t"][order], state, reference, assignment)["scores"],
        actual[order],
        atol=1e-10,
    )
    # Replay every newly exported refined feature head using coefficients, not saved residual logits.
    folder = few / "refined_feature_bridge_v1"
    raw = probe_features(dv["v"], dv["t"], "vtr_raw")
    heads = 0
    with np.load(folder / "scores.npz") as saved:
        for row in read_json(folder / "runs.json"):
            if row["method"] == "baseline":
                continue
            with np.load(folder / "heads" / f"{row['key']}.npz") as h:
                feature = memory_density(q, h["reference"], h["assignments"], beta=30)
                features = np.concatenate(
                    [
                        (raw - h["raw_mean"]) / h["raw_scale"],
                        h["strength"] * (feature - h["feature_mean"]) / h["feature_scale"],
                    ],
                    axis=1,
                )
                replay = (
                    0.9 * (features @ h["weight"] + h["bias"])
                    + raw @ h["covariance_weight"].T
                    + h["covariance_bias"]
                )
                np.testing.assert_allclose(replay, saved[row["key"]], atol=1e-10)
                heads += 1
    y = dv["labels"]
    pred = actual.argmax(1)
    with np.load(old / "scores.npz") as saved:
        previous = saved["full_memory0.25"].argmax(1)
    rng = np.random.default_rng(53)
    pools = [np.flatnonzero(y == c) for c in range(6)]
    gains = []
    for _ in range(1000):
        ix = np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in pools])
        gains.append(
            [
                f1_score(y[ix], pred[ix], average="macro") - f1_score(y[ix], p[ix], average="macro")
                for p in [baseline, previous]
            ]
        )
    report = dict(
        metric_replays=count,
        refined_feature_heads_replayed=heads,
        zero_full_state_replay=True,
        query_order_and_singleton_invariant=True,
        macro_f1=float(f1_score(y, pred, average="macro")),
        bootstrap_gain_ci95_vs_baseline=np.quantile(np.array(gains)[:, 0], [0.025, 0.975]).tolist(),
        bootstrap_gain_ci95_vs_previous=np.quantile(np.array(gains)[:, 1], [0.025, 0.975]).tolist(),
        test_opened=False,
        warning="Conditional bootstrap after adaptive reused-dev selection, not independent confirmation; no serving/calibration/explanation validation for candidate.",
    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_transfer_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    # Versioned candidate declaration. No existing production/default config replaced.
    config = read_json("configs/fakeddit_v3/zero_candidate_v1.json")
    config["version"] = "zero_candidate_v2"
    config["six_way"].update(
        predictor="fakeddit_v3.zero_adapt.predict_refined_memory",
        refinement_state=str(ref / "states/full.npz"),
        refinement_state_sha256=file_hash(ref / "states/full.npz"),
        reference_cache=str(study / "train_cache"),
        reference_fingerprint=tr["fingerprint"],
        refinement_temperature=0.01,
        refinement_steps=3,
        refinement_damping=0.5,
        refinement_density_weight=0.75,
        refined_score_scale=100,
        final_refined_weight=0.25,
    )
    config["results"].append(
        dict(
            name="refined_memory_v2",
            task="6way",
            metrics=next(r["metrics"] for r in read_json(ref / "runs.json") if r["seed"] is None),
            reference_subset_mean=float(
                np.mean(
                    [r["metrics"]["macro_f1"] for r in read_json(ref / "runs.json") if r["seed"] is not None]
                )
            ),
            reference_subset_std=float(
                np.std(
                    [r["metrics"]["macro_f1"] for r in read_json(ref / "runs.json") if r["seed"] is not None],
                    ddof=1,
                )
            ),
        )
    )
    destination = Path("configs/fakeddit_v3/zero_candidate_v2.json")
    if destination.exists():
        raise FileExistsError(destination)
    write_json(destination, config)
    print(report, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
