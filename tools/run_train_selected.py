"""Select two independent heads on held-out official train; evaluate full validate last."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import binary_metrics_from_six, metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def measure(y, pred, count):
    return binary_metrics_from_six(y, pred) if count == 2 else metrics(y, pred)


def validate_support(train, support):
    """Reject corrupted quotas, duplicate IDs/groups, unknown rows and missing seeds."""
    if train.get("split") != "train" or set(support) != {str(s) for s in [11, 23, 37, 53, 71]}:
        raise ValueError("Five seeds and official train required")
    index = {k: i for i, k in enumerate(train["ids"])}
    if len(index) != len(train["ids"]):
        raise ValueError("Duplicate train IDs")
    for ids in support.values():
        if len(ids) != 384 or len(set(ids)) != 384 or not set(ids) <= set(index):
            raise ValueError("384 unique known support IDs required")
        ix = [index[k] for k in ids]
        if len({train["group_ids"][i] for i in ix}) != 384:
            raise ValueError("Support must contain distinct groups")
        if not np.array_equal(np.bincount(train["labels"][ix], minlength=6), [64] * 6):
            raise ValueError("Support source class quota mismatch")


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    support = read_json(study / "few_evaluation/support.json")
    validate_support(tr, support)
    index = {k: i for i, k in enumerate(tr["ids"])}
    used_groups = {tr["group_ids"][index[k]] for ids in support.values() for k in ids}
    groups = {}
    for i, (g, label) in enumerate(zip(tr["group_ids"], tr["labels"], strict=True)):
        if g in used_groups:
            continue
        entry = groups.setdefault(g, dict(label=int(label), indices=[]))
        if entry["label"] != label:
            raise ValueError("Conflicting group labels")
        entry["indices"].append(i)
    roles = {k: [] for k in ["selection", "cal_fit", "cal_eval", "review"]}
    for label in range(6):
        keys = sorted(
            [g for g in groups if groups[g]["label"] == label], key=lambda g: digest(["train-only-v1", g])
        )
        if len(keys) < 8:
            raise ValueError("Insufficient train groups after all-seed support exclusion")
        for n, g in enumerate(keys):
            role = list(roles)[n % 4]
            roles[role].extend(groups[g]["indices"])
    for k in roles:
        roles[k] = np.array(roles[k], dtype=int)
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    anchors = {"2way": (group_anchors(ai), group_anchors(at)), "6way": (ai, at)}
    records, models = [], {}
    q = roles["selection"]
    xq = probe_features(tr["v"][q], tr["t"][q], "vtr_raw")
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="train-only-selection-v1",
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                cohort=tr["cohort"],
                support=support,
                roles={k: [tr["ids"][i] for i in ix] for k, ix in roles.items()},
                budget="384 unique support/seed, plus held-out train labels for selection. Reserved confidence roles not used to select heads.",
                C=[0.1, 1, 10, 100],
                seeds=[11, 23, 37, 53, 71],
                test_opened=False,
                historical_dev_exposure=True,
            ),
        )
        for task in ["2way", "6way"]:
            yq = binary_labels(tr["labels"][q]) if task == "2way" else tr["labels"][q]
            for balance in [False, True] if task == "2way" else [False]:
                for c in [0.1, 1, 10, 100]:
                    values = []
                    for seed in [11, 23, 37, 53, 71]:
                        ix = np.array([index[k] for k in support[str(seed)]])
                        if len(ix) != 384 or not np.array_equal(np.bincount(tr["labels"][ix]), [64] * 6):
                            raise ValueError("Support quota mismatch")
                        y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                        model = fit_stage(tr["v"][ix], tr["t"][ix], y, c, *anchors[task], balance=balance)
                        key = f"{task}_balanced{balance}_C{c}_seed{seed}"
                        models[key] = model
                        np.savez_compressed(out / "heads" / f"{key}.npz", **model)
                        z = predict_affine(model, xq)
                        values.append(measure(yq, z.argmax(1), 2 if task == "2way" else 6)["macro_f1"])
                    records.append(
                        dict(
                            task=task,
                            balance=balance,
                            C=c,
                            mean=float(np.mean(values)),
                            std=float(np.std(values, ddof=1)),
                        )
                    )
                    print(task, balance, c, "train_selection", round(np.mean(values), 4), flush=True)
        selected = {
            task: max(
                [r for r in records if r["task"] == task],
                key=lambda r: (r["mean"], -r["C"], not r["balance"]),
            )
            for task in ["2way", "6way"]
        }
        # Persist choices BEFORE loading validate features or labels.
        write_json(
            out / "selection.json",
            dict(candidates=records, selected=selected, selected_on="official train only"),
        )
        dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
        if (
            len(dv["ids"]) != 2997
            or tr["cohort"] != dv["cohort"]
            or tr["backbone"] != dv["backbone"]
            or set(tr["ids"]) & set(dv["ids"])
            or set(tr["group_ids"]) & set(dv["group_ids"])
        ):
            raise ValueError("Train/validate identity or overlap mismatch")
        xd = probe_features(dv["v"], dv["t"], "vtr_raw")
        runs = []
        scores = {}
        # All fixed candidates are evaluated for the diagnosis; selected candidates are already frozen.
        for choice in records:
            task = choice["task"]
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for seed in [11, 23, 37, 53, 71]:
                key = f"{task}_balanced{choice['balance']}_C{choice['C']}_seed{seed}"
                z = predict_affine(models[key], xd)
                scores[key] = z
                runs.append(
                    dict(
                        key=key,
                        task=task,
                        balance=choice["balance"],
                        C=choice["C"],
                        seed=seed,
                        selected=(choice == selected[task]),
                        metrics=measure(y, z.argmax(1), 2 if task == "2way" else 6),
                    )
                )
        summary = []
        for choice in records:
            rows = [
                r
                for r in runs
                if (r["task"], r["balance"], r["C"]) == (choice["task"], choice["balance"], choice["C"])
            ]
            values = [r["metrics"]["macro_f1"] for r in rows]
            summary.append(
                dict(
                    **choice,
                    selected=(choice == selected[choice["task"]]),
                    dev_mean=float(np.mean(values)),
                    dev_std=float(np.std(values, ddof=1)),
                )
            )
        write_json(out / "summary.json", summary)
        write_json(out / "runs.json", runs)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
    print("Selected on train:", [r for r in summary if r["selected"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.output)
