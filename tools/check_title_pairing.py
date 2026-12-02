"""Dev-only title permutation audit using frozen saved heads; no fitting or encoding."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def audit(output):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    dev = feature_block(cfg["dataset"], study / "dev_cache", "dev", role="dev_model")
    v, t, y = dev["v"], dev["t"], dev["labels"]
    base = Path("results/few_shot/learned_relation/dev_n1497/relation_learning_v1")
    verify_files(base)
    if read_json(base / "truth.json")["ids"] != dev["ids"]:
        raise ValueError("Dev ID order mismatch")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    permutations = {}
    for seed in cfg["seeds"]:
        permutations[f"global_{seed}"] = derangement(dev["group_ids"], seed)
        ix = np.arange(len(y))
        for c in range(6):
            rows = np.flatnonzero(y == c)
            ix[rows] = rows[derangement([dev["group_ids"][i] for i in rows], seed)]
        permutations[f"within_class_{seed}"] = ix
    records, scores = [], {}
    original = probe_features(v, t, "vtr_raw")
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                cohort=dev["cohort"],
                fingerprint=dev["fingerprint"],
                ids=dev["ids"],
                seeds=cfg["seeds"],
                test_opened=False,
                fit_performed=False,
                source_hash=file_hash(__file__),
                head_source=str(base),
                note="Swapped pairs have no verified truth labels. Metrics against original labels are sensitivity diagnostics only. Within-class shuffle uses labels ONLY to construct a diagnostic control. Relation-only intervention creates an inconsistent feature vector to isolate the relation block; it is not a real input.",
            ),
        )
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=y.tolist()))
        np.savez_compressed(out / "permutations.npz", **permutations)
        for task in ["2way", "6way"]:
            truth = (y > 0).astype(int) if task == "2way" else y
            metric = binary_metrics if task == "2way" else metrics
            anchors = tuple(map(group_anchors, (ai, at))) if task == "2way" else (ai, at)
            models = [("zero_weighted_vt", None, None)]
            for seed in cfg["seeds"]:
                path = base / "base" / f"{task}_{seed}.npz"
                with np.load(path, allow_pickle=False) as data:
                    models.append(("few_vtr", seed, {k: data[k] for k in data.files}))
            for name, support_seed, model in models:

                def predict(x, title, model=model, anchors=anchors):
                    if model is None:
                        return 100 * (0.75 * v @ anchors[0].T + 0.25 * title @ anchors[1].T)
                    return predict_affine(model, x)

                z0 = predict(original, t)
                target = z0.argmax(1)
                for key in ["original", *permutations]:
                    ix = np.arange(len(y)) if key == "original" else permutations[key]
                    changed = probe_features(v, t[ix], "vtr_raw")
                    for intervention in (
                        ["full_input"]
                        if key == "original" or model is None
                        else ["full_input", "relation_only"]
                    ):
                        x = changed.copy()
                        if intervention == "relation_only":
                            x[:, : 2 * v.shape[1]] = original[:, : 2 * v.shape[1]]
                        z = predict(x, t[ix])
                        pred = z.argmax(1)
                        k = f"{task}_{name}_{support_seed}_{key}_{intervention}"
                        scores[k] = z
                        records.append(
                            dict(
                                key=k,
                                task=task,
                                method=name,
                                support_seed=support_seed,
                                permutation=key,
                                intervention=intervention,
                                metrics=metric(truth, pred),
                                prediction_flip_rate=float(np.mean(pred != target)),
                                initial_target_score_change=float(
                                    np.mean(z[np.arange(len(y)), target] - z0[np.arange(len(y)), target])
                                ),
                                per_class_flip_rate=[
                                    float(np.mean(pred[y == c] != target[y == c])) for c in range(6)
                                ],
                            )
                        )
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", records)
        summary = []
        for task in ["2way", "6way"]:
            for method in ["zero_weighted_vt", "few_vtr"]:
                for kind in ["original", "global", "within_class"]:
                    for mode in ["full_input", "relation_only"]:
                        rows = [
                            r
                            for r in records
                            if r["task"] == task
                            and r["method"] == method
                            and r["permutation"].startswith(kind)
                            and r["intervention"] == mode
                        ]
                        if rows:
                            summary.append(
                                dict(
                                    task=task,
                                    method=method,
                                    permutation=kind,
                                    intervention=mode,
                                    cells=len(rows),
                                    macro_f1=float(np.mean([r["metrics"]["macro_f1"] for r in rows])),
                                    flip_rate=float(np.mean([r["prediction_flip_rate"] for r in rows])),
                                    recall=np.mean([r["metrics"]["recall"] for r in rows], axis=0).tolist(),
                                )
                            )
        write_json(out / "summary.json", summary)
        # Replay every saved score independently through the metric interface.
        with np.load(out / "scores.npz", allow_pickle=False) as saved:
            for row in records:
                yy = y if row["task"] == "6way" else (y > 0).astype(int)
                fn = metrics if row["task"] == "6way" else binary_metrics
                assert fn(yy, saved[row["key"]].argmax(1)) == row["metrics"]
        write_json(
            out / "verification.json",
            dict(metric_records_replayed=len(records), test_opened=False, new_encodings=0),
        )
        seal_files(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        for row in audit(args.output):
            print(row)
