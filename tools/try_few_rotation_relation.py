"""Joint orthogonal feature views preserve CLIP scores but expand coordinate relation heads."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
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
    plan = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    assert tr["fingerprint"] == plan["train_fingerprint"]
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    selector = np.array([index[k] for k in plan["roles"]["selection"]])
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    aa = [unit(p[k].mean(1)).astype(float) for k in ["image", "title"]]
    d = tr["v"].shape[1]
    rotation_seeds = [101, 103, 107, 109, 113]
    policies = [
        ("identity", 0),
        ("rotation", 0.25),
        ("rotation", 0.5),
        ("rotation", 0.75),
        ("rotation", 1),
        ("bootstrap", 0.25),
        ("bootstrap", 0.5),
        ("bootstrap", 1),
    ]
    models, source_selection, view_selection, bootstrap_selection = {}, {}, {}, {}
    rows, selection = [], []
    rotations = []
    with exclusive_output(source.parent / "rotation_relation_v1") as out:
        (out / "heads").mkdir()
        (out / "rotations").mkdir()
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                support=plan["support"],
                train_fingerprint=tr["fingerprint"],
                selection_ids=plan["roles"]["selection"],
                fit_labels_per_seed=384,
                selection_labels=377,
                rotation_seeds=rotation_seeds,
                bootstrap_seeds=[501, 503, 507, 509, 513],
                policies=policies,
                test_opened=False,
                historical_dev_exposure=True,
                regime="inductive_few_shot",
                note="Five small heads per ensemble, one frozen backbone; larger head/compute budget explicitly compared with a five-head bootstrap control. Bootstrap preserves source-class counts but repeats existing IDs; no extra labels.",
            ),
        )
        for view_seed in rotation_seeds:
            q, r = np.linalg.qr(np.random.default_rng(view_seed).normal(size=(d, d)))
            rotation = q * np.sign(np.diag(r))[None, :]
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(d), atol=1e-12)
            np.savez_compressed(out / "rotations" / f"{view_seed}.npz", rotation=rotation)
            rotations.append(rotation)
        # All supervised fitting and policy selection precede official validate access.
        for task in ["2way", "6way"]:
            anchors = [group_anchors(a) for a in aa] if task == "2way" else aa
            fn = binary_metrics if task == "2way" else metrics
            ysel = binary_labels(tr["labels"][selector]) if task == "2way" else tr["labels"][selector]
            for seed in [11, 23, 37, 53, 71]:
                chosen = choices[task]
                keyold = f"{task}_balanced{chosen['balance']}_C{chosen['C']}_seed{seed}"
                with np.load(source / "heads" / f"{keyold}.npz") as saved:
                    base = dict(saved)
                source_selection[(task, seed)] = predict_affine(
                    base, probe_features(tr["v"][selector], tr["t"][selector], "vtr_raw")
                )
                ix = np.array([index[k] for k in plan["support"][str(seed)]])
                y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                member_scores = []
                for member, rotation in enumerate(rotations):
                    v, t = [tr[k][ix].astype(float) @ rotation for k in ["v", "t"]]
                    image, title = [a @ rotation for a in anchors]
                    np.testing.assert_allclose(
                        v @ image.T, tr["v"][ix].astype(float) @ anchors[0].T, atol=1e-10
                    )
                    model = fit_stage(v, t, y, chosen["C"], image, title, balance=chosen["balance"])
                    key = f"{task}_rotation{member}_seed{seed}"
                    models[key] = model
                    np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                    vv, tt = [tr[k][selector].astype(float) @ rotation for k in ["v", "t"]]
                    member_scores.append(predict_affine(model, probe_features(vv, tt, "vtr_raw")))
                view_selection[(task, seed)] = np.mean(member_scores, axis=0)
                member_scores = []
                for member, bseed in enumerate([501, 503, 507, 509, 513]):
                    rng = np.random.default_rng(bseed + seed * 1000)
                    rows_boot = np.concatenate(
                        [rng.choice(ix[tr["labels"][ix] == c], 64, replace=True) for c in range(6)]
                    )
                    yy = binary_labels(tr["labels"][rows_boot]) if task == "2way" else tr["labels"][rows_boot]
                    model = fit_stage(
                        tr["v"][rows_boot],
                        tr["t"][rows_boot],
                        yy,
                        chosen["C"],
                        *anchors,
                        balance=chosen["balance"],
                    )
                    key = f"{task}_bootstrap{member}_seed{seed}"
                    models[key] = model
                    np.savez_compressed(out / "heads" / f"{key}.npz", **model, bootstrap_indices=rows_boot)
                    member_scores.append(
                        predict_affine(model, probe_features(tr["v"][selector], tr["t"][selector], "vtr_raw"))
                    )
                bootstrap_selection[(task, seed)] = np.mean(member_scores, axis=0)
                for candidate, (family, w) in enumerate(policies):
                    z = (
                        source_selection[(task, seed)]
                        if family == "identity"
                        else (1 - w) * source_selection[(task, seed)]
                        + w * (view_selection if family == "rotation" else bootstrap_selection)[(task, seed)]
                    )
                    rows.append(
                        dict(
                            key=f"{task}_{candidate}_{seed}",
                            task=task,
                            candidate=candidate,
                            family=family,
                            weight=w,
                            seed=seed,
                            split="train_selection",
                            metrics=fn(ysel, z.argmax(1)),
                        )
                    )
                print(task, seed, "five rotations and five bootstrap fits done", flush=True)
            options = []
            for candidate, (family, w) in enumerate(policies):
                values = [
                    r["metrics"]["macro_f1"]
                    for r in rows
                    if r["task"] == task and r["candidate"] == candidate
                ]
                options.append(
                    dict(
                        task=task,
                        candidate=candidate,
                        family=family,
                        weight=w,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)),
                    )
                )
            selection.append(
                dict(
                    task=task,
                    candidates=options,
                    selected=max(options, key=lambda r: (r["mean"], -r["candidate"])),
                    rotation=max(
                        [r for r in options if r["family"] == "rotation"],
                        key=lambda r: (r["mean"], -r["candidate"]),
                    ),
                    bootstrap=max(
                        [r for r in options if r["family"] == "bootstrap"],
                        key=lambda r: (r["mean"], -r["candidate"]),
                    ),
                )
            )
        write_json(out / "selection.json", dict(tasks=selection, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        raw = probe_features(dv["v"], dv["t"], "vtr_raw")
        rotated = [
            probe_features(dv["v"].astype(float) @ r, dv["t"].astype(float) @ r, "vtr_raw") for r in rotations
        ]
        arrays = {}
        with np.load(source / "scores.npz") as archived:
            for choice in selection:
                task = choice["task"]
                fn = binary_metrics if task == "2way" else metrics
                y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                for seed in [11, 23, 37, 53, 71]:
                    chosen = choices[task]
                    keyold = f"{task}_balanced{chosen['balance']}_C{chosen['C']}_seed{seed}"
                    base = archived[keyold]
                    rotation = np.mean(
                        [
                            predict_affine(models[f"{task}_rotation{m}_seed{seed}"], rotated[m])
                            for m in range(5)
                        ],
                        axis=0,
                    )
                    bootstrap = np.mean(
                        [predict_affine(models[f"{task}_bootstrap{m}_seed{seed}"], raw) for m in range(5)],
                        axis=0,
                    )
                    for candidate in sorted(
                        {
                            0,
                            choice["rotation"]["candidate"],
                            choice["bootstrap"]["candidate"],
                            choice["selected"]["candidate"],
                        }
                    ):
                        family, w = policies[candidate]
                        z = (
                            base
                            if family == "identity"
                            else (1 - w) * base + w * (rotation if family == "rotation" else bootstrap)
                        )
                        key = f"{task}_{candidate}_{seed}"
                        arrays[key] = z
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                candidate=candidate,
                                family=family,
                                weight=w,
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
                selection_labels6=tr["labels"][selector].tolist(),
                selection_labels2=binary_labels(tr["labels"][selector]).tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("SELECTION", selection, flush=True)
    for task in ["2way", "6way"]:
        for candidate in sorted({r["candidate"] for r in rows if r["task"] == task and r["split"] == "dev"}):
            values = [
                r["metrics"]["macro_f1"]
                for r in rows
                if r["task"] == task and r["candidate"] == candidate and r["split"] == "dev"
            ]
            print(task, candidate, "dev", 100 * np.mean(values), 100 * np.std(values, ddof=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
