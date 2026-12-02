"""Support-only class-variance residual and train-selected binary decision thresholds."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.block_heads import support_scaling
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block


def fold_residual(base, raw, y, scaling, rho, spherical, weight):
    if rho == 0:
        return dict(
            weight=base["weight"],
            quadratic=np.zeros_like(base["weight"]),
            bias=base["bias"],
            classes=base["classes"],
        )
    x = (raw - scaling["mean"]) / scaling["scale"]
    classes = base["classes"]
    mu = np.stack([x[y == c].mean(0) for c in classes])
    var = np.stack([x[y == c].var(0, ddof=1) for c in classes])
    shared = var.mean(0)
    floor = max(float(shared.mean()), 1e-12)
    v0 = (1 - spherical) * shared + spherical * floor
    v1 = (1 - spherical) * ((1 - rho) * shared + rho * var) + spherical * floor
    inv = 1 / np.maximum(v1, 1e-12) - 1 / np.maximum(v0, 1e-12)
    w2 = -0.5 * inv
    w1 = mu * inv
    bias = -0.5 * np.sum(mu**2 * inv + np.log(v1) - np.log(v0), axis=1)
    delta = x**2 @ w2.T + x @ w1.T + bias
    k = weight * predict_affine(base, raw).std(1).mean() / max(float(delta.std(1).mean()), 1e-6)
    mean, scale = scaling["mean"], scaling["scale"]
    result = dict(
        weight=base["weight"] + k * w1 / scale - 2 * k * w2 * mean / scale**2,
        quadratic=k * w2 / scale**2,
        bias=base["bias"] + k * bias - k * w1 @ (mean / scale) + k * w2 @ (mean**2 / scale**2),
        classes=classes,
    )
    np.testing.assert_allclose(
        raw @ result["weight"].T + raw**2 @ result["quadratic"].T + result["bias"],
        predict_affine(base, raw) + k * delta,
        atol=1e-8,
    )
    return result


def score(model, raw):
    return raw @ model["weight"].T + raw**2 @ model["quadratic"].T + model["bias"]


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    old = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    selector = [index[k] for k in old["roles"]["selection"]]
    rawsel = probe_features(tr["v"][selector], tr["t"][selector], "vtr_raw")
    candidates = (
        [(0, 0.9, 0)] + [(rho, s, 0.1) for rho in [0.1, 0.3, 0.7] for s in [0.5, 0.9]] + [(0.3, 0.9, 0.25)]
    )
    rows, models, selection = [], {}, []
    with exclusive_output(source.parent / "covariance_residual_v1") as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                support=old["support"],
                selection_ids=old["roles"]["selection"],
                fit_labels_per_seed=384,
                selection_labels=377,
                candidates=candidates,
                binary_thresholds=[-2, -1, -0.5, 0, 0.5, 1, 2],
                seeds=[11, 23, 37, 53, 71],
                test_opened=False,
                historical_dev_exposure=True,
                warning="Class-decision thresholds differ from confidence-review thresholds. Gaussian residual includes log determinant, is support-shrunk and folded to a small quadratic head.",
            ),
        )
        for task in ["2way", "6way"]:
            fn = binary_metrics if task == "2way" else metrics
            ys = binary_labels(tr["labels"][selector]) if task == "2way" else tr["labels"][selector]
            for seed in [11, 23, 37, 53, 71]:
                chosen = choices[task]
                keyold = f"{task}_balanced{chosen['balance']}_C{chosen['C']}_seed{seed}"
                with np.load(source / "heads" / f"{keyold}.npz") as saved:
                    base = dict(saved)
                ix = [index[k] for k in old["support"][str(seed)]]
                raw = probe_features(tr["v"][ix], tr["t"][ix], "vtr_raw")
                y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                scaling = support_scaling(tr["v"][ix], tr["t"][ix], "block_rms_relation_half")
                for candidate, params in enumerate(candidates):
                    model = fold_residual(base, raw, y, scaling, *params)
                    key = f"{task}_cov{candidate}_{seed}"
                    models[key] = model
                    np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            candidate=candidate,
                            kind="covariance",
                            seed=seed,
                            split="train_selection",
                            metrics=fn(ys, score(model, rawsel).argmax(1)),
                        )
                    )
                if task == "2way":
                    for threshold in [-2, -1, -0.5, 0, 0.5, 1, 2]:
                        model = fold_residual(base, raw, y, scaling, 0, 0.9, 0)
                        model["bias"] = model["bias"] + np.array([threshold / 2, -threshold / 2])
                        key = f"2way_threshold{threshold}_{seed}"
                        models[key] = model
                        np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                candidate=threshold,
                                kind="threshold",
                                seed=seed,
                                split="train_selection",
                                metrics=fn(ys, score(model, rawsel).argmax(1)),
                            )
                        )
            for kind in ["covariance", "threshold"] if task == "2way" else ["covariance"]:
                options = []
                for candidate in sorted(
                    {r["candidate"] for r in rows if r["task"] == task and r["kind"] == kind}
                ):
                    v = [
                        r["metrics"]["macro_f1"]
                        for r in rows
                        if r["task"] == task and r["kind"] == kind and r["candidate"] == candidate
                    ]
                    options.append(
                        dict(
                            task=task,
                            kind=kind,
                            candidate=candidate,
                            mean=float(np.mean(v)),
                            std=float(np.std(v, ddof=1)),
                        )
                    )
                selection.append(
                    dict(
                        task=task,
                        kind=kind,
                        candidates=options,
                        selected=max(options, key=lambda r: (r["mean"], -abs(r["candidate"]))),
                    )
                )
        write_json(out / "selection.json", dict(families=selection, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        rawq = probe_features(dv["v"], dv["t"], "vtr_raw")
        arrays = {}
        for family in selection:
            selected = family["selected"]
            task = selected["task"]
            kind = selected["kind"]
            fn = binary_metrics if task == "2way" else metrics
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for candidate in sorted({0, selected["candidate"]}):
                for seed in [11, 23, 37, 53, 71]:
                    key = (
                        f"{task}_cov{candidate}_{seed}"
                        if kind == "covariance"
                        else f"2way_threshold{candidate}_{seed}"
                    )
                    z = score(models[key], rawq)
                    arrays[key] = z
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            kind=kind,
                            candidate=candidate,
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
    print("SELECTION", selection, flush=True)
    for family in selection:
        s = family["selected"]
        rr = [
            r["metrics"]["macro_f1"]
            for r in rows
            if r["task"] == s["task"]
            and r["kind"] == s["kind"]
            and r["candidate"] == s["candidate"]
            and r["split"] == "dev"
        ]
        print(
            s["task"],
            s["kind"],
            s["candidate"],
            "dev",
            100 * np.mean(rr),
            100 * np.std(rr, ddof=1),
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
