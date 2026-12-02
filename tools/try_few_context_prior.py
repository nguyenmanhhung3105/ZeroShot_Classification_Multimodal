"""Same384 support heads, unlabeled query adaptation; separate support and grouping seed axes."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import batch_stata
from fakeddit_v3.workflow import feature_block


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    plan = read_json(source / "plan.json")
    support = plan["support"]
    assert read_json(source / "truth.json")["ids"] == dv["ids"]
    lookup = {k: i for i, k in enumerate(tr["ids"])}
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    rows, arrays = [], {}
    outpath = source.parent / "support_prior_context_v1"
    with exclusive_output(outpath) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                support=support,
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                seeds=[11, 23, 37, 53, 71],
                grouping_seeds=[11, 23, 37, 53, 71],
                prior_temperatures=[1, 2],
                labels_per_support=384,
                additional_train_labels=0,
                prototype_source="means of current labeled support only",
                batch_size=75,
                neighbors=3,
                max_iter=10,
                regime="transductive_few_shot",
                test_opened=False,
                warning="Prior temperature is an adaptation hyperparameter, not held-out confidence calibration. Factorial25 cells are not25 independent seed trials.",
            ),
        )
        selected = [r for r in read_json(source / "runs.json") if r["selected"]]
        with np.load(source / "scores.npz") as saved:
            for original in selected:
                task, seed = original["task"], original["seed"]
                ix = [lookup[k] for k in support[str(seed)]]
                yy = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                anchors = unit(np.stack([x[ix][yy == c].mean(0) for c in range(2 if task == "2way" else 6)]))
                y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                base = saved[original["key"]]
                arrays[f"baseline_{task}_{seed}"] = base
                rows.append(
                    dict(
                        key=f"baseline_{task}_{seed}",
                        task=task,
                        seed=seed,
                        grouping_seed=None,
                        temperature=None,
                        method="baseline",
                        metrics=original["metrics"],
                    )
                )
                for temp in [1, 2]:
                    p = softmax(base / temp, axis=1)
                    for grouping in [11, 23, 37, 53, 71]:
                        result = batch_stata(q, anchors, grouping, class_prior=p)
                        keybase = f"{task}_seed{seed}_temp{temp}_group{grouping}"
                        np.savez_compressed(
                            out / "states" / f"{keybase}.npz",
                            prior=result["prior"],
                            posterior=result["posterior"],
                            groups=result["groups"],
                            anchors=anchors,
                        )
                        for method, z in [
                            ("posterior", result["posterior"]),
                            ("blend25", 0.75 * p + 0.25 * result["posterior"]),
                        ]:
                            key = f"{keybase}_{method}"
                            arrays[key] = z
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    seed=seed,
                                    grouping_seed=grouping,
                                    temperature=temp,
                                    method=method,
                                    metrics=(binary_metrics if task == "2way" else metrics)(y, z.argmax(1)),
                                )
                            )
                print(task, seed, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        summary = []
        for task in ["2way", "6way"]:
            for temp in [1, 2]:
                for method in ["posterior", "blend25"]:
                    rr = [
                        r
                        for r in rows
                        if r["task"] == task and r["temperature"] == temp and r["method"] == method
                    ]
                    support_means = [
                        float(np.mean([r["metrics"]["macro_f1"] for r in rr if r["seed"] == seed]))
                        for seed in [11, 23, 37, 53, 71]
                    ]
                    grouping_means = [
                        float(np.mean([r["metrics"]["macro_f1"] for r in rr if r["grouping_seed"] == seed]))
                        for seed in [11, 23, 37, 53, 71]
                    ]
                    item = dict(
                        task=task,
                        temperature=temp,
                        method=method,
                        support_marginal_mean=float(np.mean(support_means)),
                        support_marginal_std=float(np.std(support_means, ddof=1)),
                        grouping_marginal_std=float(np.std(grouping_means, ddof=1)),
                        support_means=support_means,
                    )
                    summary.append(item)
                    print(item, flush=True)
        write_json(out / "summary.json", summary)
        seal_files(out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
