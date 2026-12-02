"""Eight configurations per kernel family, support-only metric, train-only model selection."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.metric_kernel import angular_kernel, fit_margin, fit_reference, metric_state, predict
from fakeddit_v3.workflow import feature_block


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    old = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    assert tr["fingerprint"] == old["train_fingerprint"]
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    selector = [index[k] for k in old["roles"]["selection"]]
    raw = probe_features(tr["v"][selector], tr["t"][selector], "vtr_raw")
    candidates = [("angular", 1.0, gamma, c) for gamma in [1, 5] for c in [0.1, 1, 10, 100]] + [
        ("mahalanobis", shrink, gamma, c) for shrink in [0.1, 0.7] for gamma in [1, 5] for c in [1, 10]
    ]
    rows, references, models = [], {}, {}
    with exclusive_output(source.parent / "metric_kernel_v1") as out:
        (out / "references").mkdir()
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                support=old["support"],
                selection_ids=old["roles"]["selection"],
                train_fingerprint=tr["fingerprint"],
                fit_labels_per_seed=384,
                selection_labels=377,
                seeds=[11, 23, 37, 53, 71],
                candidates=candidates,
                candidates_per_family=8,
                regime="inductive_few_shot",
                test_opened=False,
                historical_dev_exposure=True,
                warning="Within-class covariance learned from current support only. Angular normalization avoids extrapolating query norms from sample covariance. No batch query adaptation.",
            ),
        )
        for task in ["2way", "6way"]:
            fn = binary_metrics if task == "2way" else metrics
            ysel = binary_labels(tr["labels"][selector]) if task == "2way" else tr["labels"][selector]
            for seed in [11, 23, 37, 53, 71]:
                ix = [index[k] for k in old["support"][str(seed)]]
                y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                reference = fit_reference(tr["v"][ix], tr["t"][ix], y, balance=choices[task]["balance"])
                references[(task, seed)] = reference
                np.savez_compressed(out / "references" / f"{task}_{seed}.npz", **reference)
                q = (raw - reference["mean"]) / reference["scale"]
                for shrink in [1.0, 0.1, 0.7]:
                    state = metric_state(reference, shrink)
                    for gamma in [1, 5]:
                        gram = angular_kernel(reference, state, reference["reference"], gamma)
                        cross = angular_kernel(reference, state, q, gamma)
                        np.testing.assert_allclose(gram, gram.T, atol=1e-10)
                        for candidate, (family, ss, gg, c) in enumerate(candidates):
                            if ss != shrink or gg != gamma:
                                continue
                            model = fit_margin(gram, y, c)
                            model.update(shrinkage=np.array(shrink), gamma=np.array(gamma))
                            key = f"{task}_{candidate}_{seed}"
                            models[key] = model
                            np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                            z = cross @ model["coef"] + model["bias"]
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    candidate=candidate,
                                    family=family,
                                    seed=seed,
                                    split="train_selection",
                                    metrics=fn(ysel, z.argmax(1)),
                                )
                            )
                print(task, seed, "metric fits done", flush=True)
        selected = []
        for task in ["2way", "6way"]:
            for family in ["angular", "mahalanobis"]:
                options = []
                for candidate, params in enumerate(candidates):
                    if params[0] != family:
                        continue
                    v = [
                        r["metrics"]["macro_f1"]
                        for r in rows
                        if r["task"] == task and r["candidate"] == candidate
                    ]
                    options.append(
                        dict(
                            task=task,
                            candidate=candidate,
                            family=family,
                            params=params,
                            mean=float(np.mean(v)),
                            std=float(np.std(v, ddof=1)),
                        )
                    )
                selected.append(
                    dict(
                        task=task,
                        family=family,
                        candidates=options,
                        selected=max(options, key=lambda r: (r["mean"], -r["candidate"])),
                    )
                )
        write_json(out / "selection.json", dict(families=selected, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        arrays = {}
        for family in selected:
            choice = family["selected"]
            task = choice["task"]
            fn = binary_metrics if task == "2way" else metrics
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for seed in [11, 23, 37, 53, 71]:
                key = f"{task}_{choice['candidate']}_{seed}"
                z = predict(references[(task, seed)], models[key], dv["v"], dv["t"])
                arrays[key] = z
                rows.append(
                    dict(
                        key=key,
                        task=task,
                        candidate=choice["candidate"],
                        family=choice["family"],
                        seed=seed,
                        split="dev",
                        metrics=fn(y, z.argmax(1)),
                    )
                )
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"],
                labels6=dv["labels"].tolist(),
                labels2=binary_labels(dv["labels"]).tolist(),
                selection_ids=old["roles"]["selection"],
                selection_labels6=tr["labels"][selector].tolist(),
                selection_labels2=binary_labels(tr["labels"][selector]).tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("SELECTION", selected, flush=True)
    for family in selected:
        c = family["selected"]
        v = [
            r["metrics"]["macro_f1"]
            for r in rows
            if r["split"] == "dev" and r["task"] == c["task"] and r["candidate"] == c["candidate"]
        ]
        print(
            c["task"], c["family"], c["params"], "dev", 100 * np.mean(v), 100 * np.std(v, ddof=1), flush=True
        )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
