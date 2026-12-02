"""Reference-only hub correction and refined pseudo-reference selection, both tasks."""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_proxy_memory


def density(kernel, weights):
    return (
        np.stack(
            [
                logsumexp(kernel + np.log(np.maximum(weights[:, c], 1e-100)), axis=1)
                - np.log(weights[:, c].sum())
                for c in range(weights.shape[1])
            ],
            axis=1,
        )
        / 30
    )


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    kernel = 30 * (x @ x.T)
    np.fill_diagonal(kernel, -np.inf)
    hub = logsumexp(kernel, axis=0) - np.log(len(x) - 1)
    kq = 30 * (q @ x.T)
    rows, arrays = [], {}
    verify_files(root / "refinement_bridge_v1")
    verify_files(root / "zero_memory_confirmation_v1")
    with exclusive_output(root / "hub_correction_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                fit_real_labels=0,
                hub_powers=[0.5, 1, 2],
                reference_k=[50, 200],
                density_weights=[0.25, 0.75],
                mixture_weights=[0.1, 0.25, 0.5],
                test_opened=False,
                warning="Exploratory reference-only density hypotheses; no claim of paper reproduction.",
            ),
        )
        for task in ["2way", "6way"]:
            with np.load(root / "refinement_bridge_v1/states" / f"{task}_temp0.01_iter3.npz") as state:
                assignments = state["assignments"]
                a = state["teacher_anchors"]
            base = q @ a.T
            weights = {
                f"hub{power}": assignments * np.exp(-power * (hub - hub.mean()))[:, None]
                for power in [0.5, 1, 2]
            }
            for count in [50, 200]:
                selected = np.argsort(-assignments, axis=0, kind="stable")[:count]
                w = np.zeros_like(assignments)
                for c in range(assignments.shape[1]):
                    w[selected[:, c], c] = 1
                weights[f"refined_top{count}"] = w
            if task == "6way":
                with np.load(root / "zero_memory_confirmation_v1/states/full.npz") as state:
                    previous = predict_proxy_memory(dv["v"], dv["t"], dict(state))["scores"]
            else:
                with np.load(root / "zero_pipeline_search_v1/scores.npz") as saved:
                    previous = softmax(100 * saved["2way_main_baseline"], axis=1)
            for name, weight in weights.items():
                z = density(kq, weight)
                for dw in [0.25, 0.75]:
                    refined = softmax(100 * ((1 - dw) * base + dw * z), axis=1)
                    for mw in [0.1, 0.25, 0.5]:
                        key = f"{task}_{name}_density{dw}_mix{mw}"
                        score = (1 - mw) * previous + mw * refined
                        y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                        m = (binary_metrics if task == "2way" else metrics)(y, score.argmax(1))
                        rows.append(dict(key=key, task=task, metrics=m))
                        arrays[key] = score
                print(task, name, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        np.savez_compressed(out / "hub_state.npz", hub_log_mass=hub)
        seal_files(out)
    for task in ["2way", "6way"]:
        print(
            task,
            [
                (r["key"], 100 * r["metrics"]["macro_f1"])
                for r in sorted(
                    [r for r in rows if r["task"] == task], key=lambda r: -r["metrics"]["macro_f1"]
                )[:5]
            ],
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
