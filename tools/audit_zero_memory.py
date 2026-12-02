"""Independent metric/replay checks for the zero-label memory campaign; no test access."""

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_proxy_memory


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    count = 0
    for name in [
        "zero_memory_mix_v1",
        "zero_memory_confirmation_v1",
        "zero_memory_capacity_v1",
        "zero_binary_modes_v1",
    ]:
        folder = root / name
        verify_files(folder)
        truth = read_json(folder / "truth.json")
        with np.load(folder / "scores.npz") as scores:
            for row in read_json(folder / "runs.json"):
                task = row.get("task", "6way")
                y = np.array(truth.get("labels", truth.get("labels2" if task == "2way" else "labels6")))
                pred = scores[row["key"]].argmax(1)
                for key, value in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(value, row["metrics"][key], atol=1e-12)
                count += 1
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    dev = feature_block(cfg["dataset"], Path(cfg["study"]) / "dev_cache", "dev")
    folder = root / "zero_memory_confirmation_v1"
    truth = read_json(folder / "truth.json")
    assert truth["ids"] == dev["ids"]
    with np.load(folder / "states/full.npz") as loaded:
        state = dict(loaded)
    with np.load(folder / "scores.npz") as scores:
        baseline = scores["baseline"].argmax(1)
        expected = scores["full_memory0.25"]
    actual = predict_proxy_memory(dev["v"], dev["t"], state)["scores"]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    order = np.random.default_rng(37).permutation(len(actual))
    np.testing.assert_allclose(
        predict_proxy_memory(dev["v"][order], dev["t"][order], state)["scores"], actual[order], atol=1e-12
    )
    np.testing.assert_allclose(
        predict_proxy_memory(dev["v"][:1], dev["t"][:1], state)["scores"], actual[:1], atol=1e-12
    )
    y = dev["labels"]
    pred = actual.argmax(1)
    rng = np.random.default_rng(71)
    pools = [np.flatnonzero(y == c) for c in range(6)]
    gains = []
    for _ in range(1000):
        ix = np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in pools])
        gains.append(
            f1_score(y[ix], pred[ix], average="macro") - f1_score(y[ix], baseline[ix], average="macro")
        )
    swapped = predict_proxy_memory(dev["v"], dev["t"][order], state)["scores"].argmax(1)
    report = dict(
        metric_replays=count,
        memory_state_replay=True,
        single_and_permuted_query_replay=True,
        macro_f1=float(f1_score(y, pred, average="macro")),
        baseline_f1=float(f1_score(y, baseline, average="macro")),
        paired_stratified_bootstrap_gain_ci95=np.quantile(gains, [0.025, 0.975]).tolist(),
        replicates=1000,
        changed_predictions_under_title_permutation=float((pred != swapped).mean()),
        title_stress_f1=float(f1_score(y, swapped, average="macro")),
        warning="Repeatedly reused dev: exploratory, bootstrap conditional on chosen model. Swapped pairs have no validated labels; not semantic correctness evidence.",
        test_opened=False,
        real_labels_used_for_fit=False,
    )
    out = "artifacts/fakeddit_v3/result_audits/zero_memory_v1"
    with exclusive_output(out) as directory:
        write_json(directory / "report.json", report)
        seal_files(directory)
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
