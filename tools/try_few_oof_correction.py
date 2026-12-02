"""Support-only cross-fitted classifier correction; choices frozen on held-out train before dev."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.binary_first import fit_stage, group_folds
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.decision_correction import fit_correction, fold_correction, predict_correction
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    old = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    assert tr["fingerprint"] == old["train_fingerprint"]
    support = old["support"]
    ixmap = {k: i for i, k in enumerate(tr["ids"])}
    selected_indices = np.array([ixmap[k] for k in old["roles"]["selection"]])
    assert not {k for row in support.values() for k in row} & set(old["roles"]["selection"])
    xsel = probe_features(tr["v"][selected_indices], tr["t"][selected_indices], "vtr_raw")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    aa = [unit(p[k].mean(1)) for k in ["image", "title"]]
    candidates = [("identity", 0.1), ("temperature", 0.1)] + [
        (kind, penalty) for kind in ["bias", "diagonal", "full"] for penalty in [0.01, 0.1]
    ]
    rows, models = {}, {}
    selection = []
    folder = source.parent / "oof_correction_v1"
    with exclusive_output(folder) as out:
        (out / "heads").mkdir()
        (out / "oof").mkdir()
        write_json(
            out / "plan.json",
            dict(
                support=support,
                train_fingerprint=tr["fingerprint"],
                selection_ids=old["roles"]["selection"],
                fit_labels_per_seed=384,
                selection_labels=377,
                folds=4,
                fold_stratification="six source classes; no group crossing",
                C_same_as_final=True,
                candidates=candidates,
                seeds=[11, 23, 37, 53, 71],
                test_opened=False,
                historical_dev_exposure=True,
                warning="OOF correction is a supervised classifier component, not a calibrated-confidence claim or zero-shot upgrade. No new support labels.",
            ),
        )
        for task in ["2way", "6way"]:
            anchor = [group_anchors(a) for a in aa] if task == "2way" else aa
            fn = binary_metrics if task == "2way" else metrics
            ysel = (
                binary_labels(tr["labels"][selected_indices])
                if task == "2way"
                else tr["labels"][selected_indices]
            )
            for seed in [11, 23, 37, 53, 71]:
                ix = np.array([ixmap[k] for k in support[str(seed)]])
                labels = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                folds = group_folds(tr["labels"][ix], [tr["group_ids"][i] for i in ix], seed)
                z = np.empty((len(ix), 2 if task == "2way" else 6))
                for fold in range(4):
                    train = ix[folds != fold]
                    held = ix[folds == fold]
                    yt = binary_labels(tr["labels"][train]) if task == "2way" else tr["labels"][train]
                    model = fit_stage(
                        tr["v"][train],
                        tr["t"][train],
                        yt,
                        choices[task]["C"],
                        *anchor,
                        balance=choices[task]["balance"],
                    )
                    z[folds == fold] = predict_affine(
                        model, probe_features(tr["v"][held], tr["t"][held], "vtr_raw")
                    )
                np.savez_compressed(out / "oof" / f"{task}_{seed}.npz", scores=z, folds=folds, labels=labels)
                original = choices[task]
                keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                with np.load(source / "heads" / f"{keyold}.npz") as saved:
                    base = dict(saved)
                for candidate, (kind, penalty) in enumerate(candidates):
                    correction = fit_correction(z, labels, kind, penalty)
                    model = fold_correction(base, correction)
                    key = f"{task}_{candidate}_{seed}"
                    models[key] = model
                    np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                    expected = predict_correction(correction, predict_affine(base, xsel))
                    np.testing.assert_allclose(expected, predict_affine(model, xsel), atol=1e-8)
                    m = fn(ysel, expected.argmax(1))
                    rows[key] = dict(
                        key=key,
                        task=task,
                        candidate=candidate,
                        kind=kind,
                        penalty=penalty,
                        seed=seed,
                        split="train_selection",
                        metrics=m,
                    )
                print(task, seed, "OOF done", flush=True)
            scores = []
            for candidate, (kind, penalty) in enumerate(candidates):
                values = [
                    r["metrics"]["macro_f1"]
                    for r in rows.values()
                    if r["task"] == task and r["candidate"] == candidate
                ]
                scores.append(
                    dict(
                        task=task,
                        candidate=candidate,
                        kind=kind,
                        penalty=penalty,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)),
                    )
                )
            selection.append(
                dict(
                    task=task,
                    candidates=scores,
                    selected=max(scores, key=lambda r: (r["mean"], -r["candidate"])),
                )
            )
        write_json(out / "selection.json", dict(tasks=selection, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        q = probe_features(dv["v"], dv["t"], "vtr_raw")
        arrays = {}
        for task_entry in selection:
            task = task_entry["task"]
            fn = binary_metrics if task == "2way" else metrics
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            # Only prospective selected candidate plus identity control on dev.
            for candidate in sorted({0, task_entry["selected"]["candidate"]}):
                for seed in [11, 23, 37, 53, 71]:
                    key = f"{task}_{candidate}_{seed}"
                    z = predict_affine(models[key], q)
                    arrays[key] = z
                    rows[f"dev_{key}"] = dict(
                        key=key,
                        task=task,
                        candidate=candidate,
                        seed=seed,
                        split="dev",
                        metrics=fn(y, z.argmax(1)),
                    )
        write_json(out / "runs.json", list(rows.values()))
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"],
                labels6=dv["labels"].tolist(),
                labels2=binary_labels(dv["labels"]).tolist(),
                selection_ids=old["roles"]["selection"],
                selection_labels6=tr["labels"][selected_indices].tolist(),
                selection_labels2=binary_labels(tr["labels"][selected_indices]).tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("SELECTION", selection, flush=True)
    for task in ["2way", "6way"]:
        for candidate in sorted(
            {r["candidate"] for r in rows.values() if r["task"] == task and r["split"] == "dev"}
        ):
            values = [
                r["metrics"]["macro_f1"]
                for r in rows.values()
                if r["task"] == task and r["candidate"] == candidate and r["split"] == "dev"
            ]
            print(task, candidate, "dev", 100 * np.mean(values), 100 * np.std(values, ddof=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
