"""Few-shot contextual controls preserving support-learned relation or score geometry."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.block_heads import support_scaling
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import batch_stata
from fakeddit_v3.workflow import feature_block


def geometry(raw, z, scaling, score_scale, kind, strength):
    evidence = (z - z.mean(1, keepdims=True)) / score_scale
    if kind == "evidence":
        return unit(np.c_[evidence, np.ones(len(z))])
    x = (raw - scaling["mean"]) / scaling["scale"]
    return unit(x if strength == 0 else np.c_[x, strength * evidence])


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    plan = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    selector = [index[k] for k in plan["roles"]["selection"]]
    rawsel = probe_features(tr["v"][selector], tr["t"][selector], "vtr_raw")
    cases = [
        ("identity", 0, 50),
        ("vtr", 0, 50),
        ("vtr", 0, 200),
        ("vtr", 1, 50),
        ("vtr", 1, 200),
        ("vtr", 3, 200),
        ("evidence", 1, 10),
        ("evidence", 1, 1e6),
    ]
    states, rows, selection = {}, [], []
    with exclusive_output(source.parent / "learned_context_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                support=plan["support"],
                selection_ids=plan["roles"]["selection"],
                cases=cases,
                fit_labels_per_seed=384,
                selection_labels=377,
                selection_grouping_seed=11,
                dev_grouping_seeds=[11, 23, 37, 53, 71],
                regime="transductive_few_shot",
                test_opened=False,
                warning="Eight prospective cases selected on held-out train only; query geometry uses support-trained head. Evidence geometry appends a constant to retain binary margin magnitude.",
            ),
        )
        for task in ["2way", "6way"]:
            ys = binary_labels(tr["labels"][selector]) if task == "2way" else tr["labels"][selector]
            fn = binary_metrics if task == "2way" else metrics
            for seed in [11, 23, 37, 53, 71]:
                ix = [index[k] for k in plan["support"][str(seed)]]
                y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                original = choices[task]
                keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                with np.load(source / "heads" / f"{keyold}.npz") as f:
                    base = dict(f)
                raw = probe_features(tr["v"][ix], tr["t"][ix], "vtr_raw")
                z = predict_affine(base, raw)
                zsel = predict_affine(base, rawsel)
                scaling = support_scaling(tr["v"][ix], tr["t"][ix], "block_rms_relation_half")
                score_scale = max(float(np.sqrt(np.mean((z - z.mean(1, keepdims=True)) ** 2))), 1e-6)
                for candidate, (kind, strength, temp) in enumerate(cases):
                    key = f"{task}_{candidate}_{seed}"
                    p = softmax(zsel, axis=1)
                    if candidate:
                        x = geometry(raw, z, scaling, score_scale, kind, strength)
                        q = geometry(rawsel, zsel, scaling, score_scale, kind, strength)
                        anchors = unit(np.stack([x[y == c].mean(0) for c in range(len(base["classes"]))]))
                        states[key] = dict(
                            anchors=anchors,
                            mean=scaling["mean"],
                            scale=scaling["scale"],
                            score_scale=score_scale,
                        )
                        np.savez_compressed(out / "states" / f"{key}.npz", **states[key])
                        p = batch_stata(q, anchors, 11, class_prior=p, likelihood_temperature=temp)[
                            "posterior"
                        ]
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            candidate=candidate,
                            seed=seed,
                            grouping_seed=11,
                            split="train_selection",
                            metrics=fn(ys, p.argmax(1)),
                        )
                    )
                print(task, seed, "selection done", flush=True)
            options = []
            for candidate, case in enumerate(cases):
                v = [
                    r["metrics"]["macro_f1"]
                    for r in rows
                    if r["task"] == task and r["candidate"] == candidate
                ]
                options.append(
                    dict(
                        task=task,
                        candidate=candidate,
                        case=case,
                        mean=float(np.mean(v)),
                        std=float(np.std(v, ddof=1)),
                    )
                )
            selection.append(
                dict(
                    task=task,
                    candidates=options,
                    selected=max(options, key=lambda r: (r["mean"], -r["candidate"])),
                )
            )
        write_json(out / "selection.json", dict(tasks=selection, selected_on="train_selection_only"))
        dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        rawq = probe_features(dv["v"], dv["t"], "vtr_raw")
        arrays = {}
        with np.load(source / "scores.npz") as archived:
            for selected in selection:
                task = selected["task"]
                fn = binary_metrics if task == "2way" else metrics
                y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                for candidate in sorted({0, selected["selected"]["candidate"]}):
                    kind, strength, temp = cases[candidate]
                    for seed in [11, 23, 37, 53, 71]:
                        original = choices[task]
                        keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                        z = archived[keyold]
                        p = softmax(z, axis=1)
                        state = states.get(f"{task}_{candidate}_{seed}")
                        q = (
                            geometry(rawq, z, state, state["score_scale"], kind, strength)
                            if candidate
                            else None
                        )
                        for grouping in [None] if candidate == 0 else [11, 23, 37, 53, 71]:
                            score = (
                                p
                                if grouping is None
                                else batch_stata(
                                    q, state["anchors"], grouping, class_prior=p, likelihood_temperature=temp
                                )["posterior"]
                            )
                            key = f"{task}_{candidate}_{seed}_group{grouping}"
                            arrays[key] = score
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    candidate=candidate,
                                    seed=seed,
                                    grouping_seed=grouping,
                                    split="dev",
                                    metrics=fn(y, score.argmax(1)),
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
            marginal = [
                np.mean(
                    [
                        r["metrics"]["macro_f1"]
                        for r in rows
                        if r["task"] == task
                        and r["split"] == "dev"
                        and r["candidate"] == candidate
                        and r["seed"] == seed
                    ]
                )
                for seed in [11, 23, 37, 53, 71]
            ]
            print(
                task,
                candidate,
                "support mean/std",
                100 * np.mean(marginal),
                100 * np.std(marginal, ddof=1),
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
