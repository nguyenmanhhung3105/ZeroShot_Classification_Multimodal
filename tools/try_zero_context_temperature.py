"""Isolate Gaussian-likelihood strength from class prior and graph smoothing."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import batch_stata, paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    style = Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes")
    p = load_prototypes(style, read_json(style / "metadata.json")["bank"])
    ai, at = [group_anchors(unit(p[k].mean(1))) for k in ["image", "title"]]
    _, a2 = paired_space(tr["v"], tr["t"], ai, at)
    base2 = softmax(100 * (q @ a2.T), axis=1)
    with np.load(root / "teacher_repair_confirmation_v1/scores.npz") as saved:
        base6 = saved["repaired_full"]
    idx = {k: i for i, k in enumerate(tr["ids"])}
    chosen = [
        [idx[k] for k in row]
        for row in read_json(root / "teacher_repair_confirmation_v1/pseudo_ids.json")["full"]
    ]
    a6 = unit(np.stack([x[ix].mean(0) for ix in chosen]))
    rows, arrays = [], {}
    with exclusive_output(root / "context_temperature_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                seeds=[11, 23, 37, 53, 71],
                likelihood_temperatures=[25, 100, 200],
                graph_strength_held_constant=True,
                pca_dimensions=[64, 256],
                pca_fit="unlabeled train only; seed11 fixed for decomposition",
                fit_real_labels=0,
                test_opened=False,
                regime="transductive_query_batch",
                warning="Exploratory repeated dev. Likelihood temperature is an inference hyperparameter, not confidence temperature scaling.",
            ),
        )
        for task, base, anchors, size in [("2way", base2, a2, 150), ("6way", base6, a6, 75)]:
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for temp in [25, 100, 200]:
                for seed in [11, 23, 37, 53, 71]:
                    result = batch_stata(
                        q, anchors, seed, batch_size=size, class_prior=base, likelihood_temperature=temp
                    )
                    key = f"{task}_paired_temperature{temp}_seed{seed}"
                    arrays[key] = result["posterior"]
                    np.savez_compressed(
                        out / "states" / f"{key}.npz",
                        prior=result["prior"],
                        posterior=result["posterior"],
                        groups=result["groups"],
                        anchors=anchors,
                    )
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            seed=seed,
                            geometry="paired",
                            temperature=temp,
                            metrics=(binary_metrics if task == "2way" else metrics)(
                                y, result["posterior"].argmax(1)
                            ),
                        )
                    )
                print(task, temp, "done", flush=True)
        # Separately test whether noisy high-dimensional covariance is the bottleneck.
        mean = x.mean(0)
        _, _, basis = randomized_svd(x - mean, n_components=256, n_iter=4, random_state=11)
        np.savez_compressed(out / "pca.npz", mean=mean, basis=basis)
        for width in [64, 256]:
            rx = unit((x - mean) @ basis[:width].T)
            qq = unit((q - mean) @ basis[:width].T)
            aa = unit(np.stack([rx[ix].mean(0) for ix in chosen]))
            for seed in [11, 23, 37, 53, 71]:
                result = batch_stata(qq, aa, seed, class_prior=base6)
                key = f"6way_pca{width}_seed{seed}"
                arrays[key] = result["posterior"]
                np.savez_compressed(
                    out / "states" / f"{key}.npz",
                    prior=result["prior"],
                    posterior=result["posterior"],
                    groups=result["groups"],
                    anchors=aa,
                )
                rows.append(
                    dict(
                        key=key,
                        task="6way",
                        seed=seed,
                        geometry=f"pca{width}",
                        temperature=50,
                        metrics=metrics(dv["labels"], result["posterior"].argmax(1)),
                    )
                )
            print("6way PCA", width, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        summary = []
        for key in sorted({(r["geometry"], r["temperature"]) for r in rows if r["task"] == task}):
            vv = [
                r["metrics"]["macro_f1"]
                for r in rows
                if r["task"] == task and (r["geometry"], r["temperature"]) == key
            ]
            summary.append((key, 100 * np.mean(vv), 100 * np.std(vv, ddof=1)))
        print(task, summary, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
