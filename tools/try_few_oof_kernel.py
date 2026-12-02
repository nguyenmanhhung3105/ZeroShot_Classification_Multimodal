"""Nonlinear score correction trained on fixed support OOF predictions, train-selected before dev."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.decision_correction import fit_kernel_correction, predict_kernel_correction
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997")
    source = root / "train_selected_v1"
    oof = root / "oof_correction_v1"
    verify_files(source)
    verify_files(oof)
    plan = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    select = [index[k] for k in plan["roles"]["selection"]]
    xsel = probe_features(tr["v"][select], tr["t"][select], "vtr_raw")
    candidates = [("identity", 0.0, 0.0)] + [("kernel", c, g) for c in [0.1, 1, 10] for g in [0.1, 1]]
    rows, models = [], {}
    with exclusive_output(root / "oof_kernel_v1") as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                support=plan["support"],
                selection_ids=plan["roles"]["selection"],
                train_fingerprint=tr["fingerprint"],
                fit_labels_per_seed=384,
                selection_labels=377,
                candidates=candidates,
                oof_source=str(oof),
                seeds=[11, 23, 37, 53, 71],
                test_opened=False,
                historical_dev_exposure=True,
                warning="Supervised OOF score mapper, not confidence calibration. No extra support labels or query adaptation.",
            ),
        )
        selected = []
        for task in ["2way", "6way"]:
            fn = binary_metrics if task == "2way" else metrics
            ys = binary_labels(tr["labels"][select]) if task == "2way" else tr["labels"][select]
            candidates_summary = []
            for candidate, (kind, c, gamma) in enumerate(candidates):
                values = []
                for seed in [11, 23, 37, 53, 71]:
                    original = choices[task]
                    keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                    with np.load(source / "heads" / f"{keyold}.npz") as saved:
                        base = dict(saved)
                    z = predict_affine(base, xsel)
                    key = f"{task}_{candidate}_{seed}"
                    if kind == "kernel":
                        with np.load(oof / "oof" / f"{task}_{seed}.npz") as data:
                            model = fit_kernel_correction(data["scores"], data["labels"], c, gamma)
                        models[key] = model
                        np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                        z = predict_kernel_correction(model, z)
                    m = fn(ys, z.argmax(1))
                    values.append(m["macro_f1"])
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            candidate=candidate,
                            seed=seed,
                            split="train_selection",
                            metrics=m,
                        )
                    )
                candidates_summary.append(
                    dict(
                        task=task,
                        candidate=candidate,
                        kind=kind,
                        C=c,
                        gamma=gamma,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)),
                    )
                )
            selected.append(
                dict(
                    task=task,
                    candidates=candidates_summary,
                    selected=max(candidates_summary, key=lambda r: (r["mean"], -r["candidate"])),
                )
            )
        write_json(out / "selection.json", dict(tasks=selected, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        arrays = {}
        with np.load(source / "scores.npz") as saved:
            for choice in selected:
                task = choice["task"]
                fn = binary_metrics if task == "2way" else metrics
                y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                for candidate in sorted({0, choice["selected"]["candidate"]}):
                    for seed in [11, 23, 37, 53, 71]:
                        original = choices[task]
                        keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                        z = saved[keyold]
                        key = f"{task}_{candidate}_{seed}"
                        if candidate:
                            z = predict_kernel_correction(models[key], z)
                        arrays[key] = z
                        rows.append(
                            dict(
                                key=key,
                                task=task,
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
                selection_ids=plan["roles"]["selection"],
                selection_labels6=tr["labels"][select].tolist(),
                selection_labels2=binary_labels(tr["labels"][select]).tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("SELECTION", selected, flush=True)
    for task in ["2way", "6way"]:
        for candidate in sorted({r["candidate"] for r in rows if r["task"] == task and r["split"] == "dev"}):
            values = [
                r["metrics"]["macro_f1"]
                for r in rows
                if r["task"] == task and r["split"] == "dev" and r["candidate"] == candidate
            ]
            print(task, candidate, "dev", 100 * np.mean(values), 100 * np.std(values, ddof=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
