"""Five-reference-pool confirmation of a fixed hub-corrected six-way candidate."""

from pathlib import Path

import numpy as np
from check_zero_hubs import density
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_proxy_memory


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    rows, arrays = [], {}
    old = root / "zero_memory_confirmation_v1"
    ref = root / "refined_mix_confirmation_v1"
    verify_files(old)
    verify_files(ref)
    with exclusive_output(root / "hub_confirmation_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                hub_power=0.5,
                beta=30,
                density_weight=0.75,
                final_weight=0.5,
                seeds=[11, 23, 37, 53, 71],
                true_labels_fit=0,
                test_opened=False,
                warning="Exploratory reference sensitivity, not independent test.",
            ),
        )
        for name in ["full", "11", "23", "37", "53", "71"]:
            with np.load(ref / "states" / f"{name}.npz") as state:
                xx = x[state["reference_indices"]]
                assignment = state["assignments"]
                a = state["teacher_anchors"]
            kernel = 30 * (xx @ xx.T)
            np.fill_diagonal(kernel, -np.inf)
            hub = logsumexp(kernel, axis=0) - np.log(len(xx) - 1)
            weight = assignment * np.exp(-0.5 * (hub - hub.mean()))[:, None]
            z = softmax(100 * (0.25 * (q @ a.T) + 0.75 * density(30 * (q @ xx.T), weight)), axis=1)
            with np.load(old / "states" / f"{name}.npz") as state:
                previous = predict_proxy_memory(dv["v"], dv["t"], dict(state))["scores"]
            score = 0.5 * previous + 0.5 * z
            arrays[name] = score
            rows.append(
                dict(
                    key=name,
                    task="6way",
                    seed=None if name == "full" else int(name),
                    metrics=metrics(dv["labels"], score.argmax(1)),
                )
            )
            print(name, 100 * rows[-1]["metrics"]["macro_f1"], flush=True)
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels6=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print(
        "mean/std",
        100 * np.mean([r["metrics"]["macro_f1"] for r in rows[1:]]),
        100 * np.std([r["metrics"]["macro_f1"] for r in rows[1:]], ddof=1),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
