"""Matched eight-candidate families, train-only selection, fixed384 support and five seeds."""

import argparse
import time
from pathlib import Path

import numpy as np
from run_train_selected import validate_support
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run(output):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    old = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    train = feature_block(cfg["dataset"], study / "train_cache", "train")
    support = old["support"]
    validate_support(train, support)
    lookup = {sid: i for i, sid in enumerate(train["ids"])}
    selector = np.array([lookup[sid] for sid in old["roles"]["selection"]])
    support_union = {sid for ids in support.values() for sid in ids}
    assert not support_union & set(old["roles"]["selection"])
    assert len(selector) == 377
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    aa = [unit(p[k].mean(1)) for k in ["image", "title"]]
    query = probe_features(train["v"][selector], train["t"][selector], "vtr_raw")
    rows, models, selections = [], {}, {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="few-regularization-v1",
                source=str(source),
                train_fingerprint=train["fingerprint"],
                support=support,
                selection_ids=old["roles"]["selection"],
                candidates_per_family=8,
                fit_labels_per_seed=384,
                selection_labels=377,
                seeds=[11, 23, 37, 53, 71],
                reserved_roles_untouched=["cal_fit", "cal_eval", "review"],
                test_opened=False,
                historical_dev_exposure=True,
                note="Three families each eight candidates in this stage; conditional families inherit C selected in earlier train-only search, so total historical search budget is not fully matched.",
                code_sha256=file_hash(__file__),
            ),
        )
        for task in ["2way", "6way"]:
            anchor = [group_anchors(a) for a in aa] if task == "2way" else aa
            c0 = choices[task]["C"]
            balance = choices[task]["balance"]
            candidates = []
            for c in [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]:
                candidates.append(("baseline_C", dict(c=c)))
            for r in [0.25, 0.5, 1, 2]:
                for prior in [0, 30]:
                    candidates.append(
                        ("relation_prior", dict(c=c0, relation_multiplier=r, prior_strength=prior))
                    )
            for shrink in [0.1, 0.3, 0.7, 1]:
                for mix in [0.1, 0.3]:
                    candidates.append(
                        ("covariance_mix", dict(c=c0, covariance_shrinkage=shrink, covariance_weight=mix))
                    )
            yq = binary_labels(train["labels"][selector]) if task == "2way" else train["labels"][selector]
            fn = binary_metrics if task == "2way" else metrics
            for candidate, (family, params) in enumerate(candidates):
                values = []
                for seed in [11, 23, 37, 53, 71]:
                    ix = np.array([lookup[sid] for sid in support[str(seed)]])
                    y = binary_labels(train["labels"][ix]) if task == "2way" else train["labels"][ix]
                    started = time.perf_counter()
                    model = fit_stage(
                        train["v"][ix],
                        train["t"][ix],
                        y,
                        image=anchor[0],
                        title=anchor[1],
                        balance=balance,
                        **params,
                    )
                    key = f"{task}_candidate{candidate}_seed{seed}"
                    models[key] = model
                    np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                    m = fn(yq, predict_affine(model, query).argmax(1))
                    values.append(m["macro_f1"])
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            candidate=candidate,
                            family=family,
                            params=params,
                            seed=seed,
                            split="train_selection",
                            metrics=m,
                            fit_seconds=time.perf_counter() - started,
                        )
                    )
                selections[(task, candidate)] = dict(
                    task=task,
                    candidate=candidate,
                    family=family,
                    params=params,
                    mean=float(np.mean(values)),
                    std=float(np.std(values, ddof=1)),
                )
                print(task, family, params, "train_selection", round(100 * np.mean(values), 3), flush=True)
        selected = []
        for task in ["2way", "6way"]:
            for family in ["baseline_C", "relation_prior", "covariance_mix"]:
                selected.append(
                    max(
                        [x for x in selections.values() if x["task"] == task and x["family"] == family],
                        key=lambda x: (x["mean"], -x["candidate"]),
                    )
                )
        # Freeze choices before loading any official validate feature or label.
        write_json(
            out / "selection.json",
            dict(
                selected=selected,
                candidates=list(selections.values()),
                selected_on="train_selection_only",
                test_opened=False,
            ),
        )
        dev = feature_block(cfg["dataset"], study / "dev_cache", "dev")
        assert dev["ids"] == read_json(source / "truth.json")["ids"]
        q = probe_features(dev["v"], dev["t"], "vtr_raw")
        arrays = {}
        with np.load(source / "scores.npz") as archived:
            for task in ["2way", "6way"]:
                anchor = [group_anchors(a) for a in aa] if task == "2way" else aa
                for seed in [11, 23, 37, 53, 71]:
                    original = choices[task]
                    keyold = f"{task}_balanced{original['balance']}_C{original['C']}_seed{seed}"
                    matches = [
                        r
                        for r in rows
                        if r["task"] == task
                        and r["family"] == "baseline_C"
                        and r["params"]["c"] == original["C"]
                        and r["seed"] == seed
                    ]
                    assert len(matches) == 1
                    np.testing.assert_allclose(
                        predict_affine(models[matches[0]["key"]], q), archived[keyold], atol=1e-6
                    )
                    arrays[f"old_baseline_{task}_{seed}"] = archived[keyold]
        for item in selected:
            task = item["task"]
            fn = binary_metrics if task == "2way" else metrics
            y = binary_labels(dev["labels"]) if task == "2way" else dev["labels"]
            for seed in [11, 23, 37, 53, 71]:
                key = f"{task}_candidate{item['candidate']}_seed{seed}"
                z = predict_affine(models[key], q)
                arrays[key] = z
                rows.append(
                    dict(
                        key=key,
                        task=task,
                        candidate=item["candidate"],
                        family=item["family"],
                        params=item["params"],
                        seed=seed,
                        split="dev",
                        metrics=fn(y, z.argmax(1)),
                    )
                )
        summary = []
        for item in selected:
            rr = [
                r
                for r in rows
                if r["split"] == "dev" and r["task"] == item["task"] and r["candidate"] == item["candidate"]
            ]
            v = [r["metrics"]["macro_f1"] for r in rr]
            summary.append(dict(**item, dev_mean=float(np.mean(v)), dev_std=float(np.std(v, ddof=1))))
        write_json(out / "summary.json", summary)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels6=dev["labels"].tolist(),
                labels2=binary_labels(dev["labels"]).tolist(),
                selection_ids=[train["ids"][i] for i in selector],
                selection_labels6=train["labels"][selector].tolist(),
                selection_labels2=binary_labels(train["labels"][selector]).tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("SELECTED", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.output)
