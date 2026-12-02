"""Train-selected modality controls and nested support curves on the locked feature cache."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.block_heads import support_scaling
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.head_trials import fit_affine, predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes

BASE = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
SEEDS = [11, 23, 37, 53, 71]


def score(y, z):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        recall_score,
    )

    pred = z.argmax(1)
    return dict(
        macro_f1=float(f1_score(y, pred, average="macro")),
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        recall=recall_score(y, pred, average=None).tolist(),
        confusion=confusion_matrix(y, pred).tolist(),
    )


def execute(output):
    verify_files(BASE)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    plan = read_json(BASE / "plan.json")
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    if tr["fingerprint"] != plan["train_fingerprint"]:
        raise ValueError("Changed train cache")
    lookup = {k: i for i, k in enumerate(tr["ids"])}
    reserved = {tr["group_ids"][lookup[k]] for ids in plan["roles"].values() for k in ids}
    pool = [i for i, g in enumerate(tr["group_ids"]) if g not in reserved]
    q = np.array([lookup[k] for k in plan["roles"]["selection"]])
    x = probe_features(tr["v"], tr["t"], "vtr_raw")
    dim = tr["v"].shape[1]
    blocks = {
        "image": np.arange(dim),
        "title": np.arange(dim, 2 * dim),
        "vt": np.arange(2 * dim),
        "relation": np.arange(2 * dim, 4 * dim + 1),
        "vtr": np.arange(4 * dim + 1),
    }
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    anchors = {"2way": (group_anchors(ai), group_anchors(at)), "6way": (ai, at)}
    identities = {}
    selected = {}
    summaries = []
    heads = {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="remaining-diagnostics-v1",
                code_sha256=file_hash(__file__),
                source=str(BASE),
                support=plan["support"],
                train_roles=plan["roles"],
                quotas=[16, 32, 64, 128, 200],
                C=[0.1, 1, 10, 100],
                selection="377 heldout train, never choose configuration/seed by validate",
                ablations="Support-only block RMS scaling; affine logistic heads, no prompt prior in modality controls.",
                learning_curves="Semantic-covariance balanced binary, same prior rule; fixed C selected on train per quota.",
                test_opened=False,
                new_encodings=0,
            ),
        )
        for task in ["2way", "6way"]:
            yt = binary_labels(tr["labels"]) if task == "2way" else tr["labels"]
            for method, columns in blocks.items():
                candidates = []
                for c in [0.1, 1, 10, 100]:
                    values = []
                    for seed in SEEDS:
                        ix = np.array([lookup[k] for k in plan["support"][str(seed)]])
                        sc = support_scaling(tr["v"][ix], tr["t"][ix], "block_rms_relation_half")
                        ztrain = (x[ix][:, columns] - sc["mean"][columns]) / sc["scale"][columns]
                        h = fit_affine(ztrain, yt[ix], c, binary_balance=(task == "2way"))
                        w = h["weight"] / sc["scale"][columns]
                        h = dict(weight=w, bias=h["bias"] - w @ sc["mean"][columns], classes=h["classes"])
                        # sklearn binary coef is one log-odds row; expand explicitly.
                        if len(h["weight"]) == 1:
                            h = dict(
                                weight=np.r_[-h["weight"] / 2, h["weight"] / 2],
                                bias=np.r_[-h["bias"] / 2, h["bias"] / 2],
                                classes=h["classes"],
                            )
                        key = f"ablation_{task}_{method}_C{c}_seed{seed}"
                        heads[key] = (h, columns)
                        values.append(score(yt[q], predict_affine(h, x[q][:, columns]))["macro_f1"])
                    candidates.append(
                        dict(C=c, mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
                    )
                choice = max(candidates, key=lambda r: (r["mean"], -r["C"]))
                selected[f"ablation_{task}_{method}"] = choice
                summaries.append(
                    dict(family="ablation", task=task, method=method, candidates=candidates, selected=choice)
                )
                print("ablation selected", task, method, choice, flush=True)
            for quota in [16, 32, 64, 128, 200]:
                support = {}
                for seed in SEEDS:
                    if quota == 64:
                        ix = [lookup[k] for k in plan["support"][str(seed)]]
                    else:
                        ix = []
                        original = [lookup[k] for k in plan["support"][str(seed)]]
                        for label in range(6):
                            base = [i for i in original if tr["labels"][i] == label]
                            extra = sorted(
                                [i for i in pool if tr["labels"][i] == label and i not in base],
                                key=lambda i: digest(["curve-v1", seed, tr["group_ids"][i], tr["ids"][i]]),
                            )
                            ix.extend((base + extra)[:quota])
                    if len(set(ix)) != 6 * quota or len({tr["group_ids"][i] for i in ix}) != len(ix):
                        raise ValueError("Curve quota/group mismatch")
                    support[str(seed)] = ix
                identities[str(quota)] = {s: [tr["ids"][i] for i in ix] for s, ix in support.items()}
                candidates = []
                for c in [0.1, 1, 10, 100]:
                    values = []
                    for seed in SEEDS:
                        ix = np.array(support[str(seed)])
                        h = fit_stage(
                            tr["v"][ix], tr["t"][ix], yt[ix], c, *anchors[task], balance=(task == "2way")
                        )
                        key = f"curve_{task}_q{quota}_C{c}_seed{seed}"
                        heads[key] = (h, np.arange(x.shape[1]))
                        values.append(score(yt[q], predict_affine(h, x[q]))["macro_f1"])
                    candidates.append(
                        dict(C=c, mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
                    )
                choice = max(candidates, key=lambda r: (r["mean"], -r["C"]))
                selected[f"curve_{task}_q{quota}"] = choice
                summaries.append(
                    dict(family="curve", task=task, quota=quota, candidates=candidates, selected=choice)
                )
                print("curve selected", task, quota, choice, flush=True)
        write_json(
            out / "selection.json", dict(selected=selected, records=summaries, curve_support=identities)
        )
        # Evaluate only frozen selections, after writing the selection record.
        dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
        if tr["cohort"] != dv["cohort"] or set(tr["group_ids"]) & set(dv["group_ids"]):
            raise ValueError("Split identity mismatch")
        xd = probe_features(dv["v"], dv["t"], "vtr_raw")
        scores = {}
        runs = []
        for row in summaries:
            task = row["task"]
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            prefix = (
                f"ablation_{task}_{row['method']}"
                if row["family"] == "ablation"
                else f"curve_{task}_q{row['quota']}"
            )
            c = row["selected"]["C"]
            vals = []
            for seed in SEEDS:
                key = f"{prefix}_C{c}_seed{seed}"
                h, col = heads[key]
                np.savez_compressed(out / "heads" / f"{key}.npz", **h, columns=col)
                z = predict_affine(h, xd[:, col])
                scores[key] = z
                m = score(y, z)
                vals.append(m["macro_f1"])
                runs.append(dict(key=key, task=task, seed=seed, metrics=m))
            row.update(dev_mean=float(np.mean(vals)), dev_std=float(np.std(vals, ddof=1)))
        write_json(out / "summary.json", summaries)
        write_json(out / "runs.json", runs)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels2=binary_labels(dv["labels"]).tolist(), labels6=dv["labels"].tolist()),
        )
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
    print("Completed train-selected ablations and learning curves", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
