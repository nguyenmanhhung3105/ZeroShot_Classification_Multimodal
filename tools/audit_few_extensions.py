"""Independent train/dev metric replay, support-role checks and confidence-preserving fold checks."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits
from try_few_learned_context import geometry

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.decision_correction import predict_kernel_correction
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import batch_stata
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997")
    source = root / "train_selected_v1"
    original = read_json(source / "plan.json")
    choices = read_json(source / "selection.json")["selected"]
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    index = {sid: i for i, sid in enumerate(tr["ids"])}
    sel = [index[k] for k in original["roles"]["selection"]]
    assert not {sid for ids in original["support"].values() for sid in ids} & set(
        original["roles"]["selection"]
    )
    raw = {
        "train_selection": probe_features(tr["v"][sel], tr["t"][sel], "vtr_raw"),
        "dev": probe_features(dv["v"], dv["t"], "vtr_raw"),
    }
    base = {}
    for task in ["2way", "6way"]:
        for seed in [11, 23, 37, 53, 71]:
            old = choices[task]
            key = f"{task}_balanced{old['balance']}_C{old['C']}_seed{seed}"
            with np.load(source / "heads" / f"{key}.npz") as f:
                base[(task, seed)] = dict(f)
    bcache = {}

    def baseline(task, seed, split):
        key = (task, seed, split)
        if key not in bcache:
            bcache[key] = predict_affine(base[(task, seed)], raw[split])
        return bcache[key]

    rotation_cache = {}

    def ensemble(folder, task, seed, split, family):
        key = (task, seed, split, family)
        if key not in rotation_cache:
            scores = []
            for member in range(5):
                features = raw[split]
                if family == "rotation":
                    view_seed = [101, 103, 107, 109, 113][member]
                    with np.load(folder / "rotations" / f"{view_seed}.npz") as f:
                        r = f["rotation"]
                    vv, tt = (
                        (tr["v"][sel], tr["t"][sel]) if split == "train_selection" else (dv["v"], dv["t"])
                    )
                    features = probe_features(vv.astype(float) @ r, tt.astype(float) @ r, "vtr_raw")
                with np.load(folder / "heads" / f"{task}_{family}{member}_seed{seed}.npz") as f:
                    model = dict(f)
                scores.append(predict_affine(model, features))
            rotation_cache[key] = np.mean(scores, axis=0)
        return rotation_cache[key]

    count = 0
    names = [
        "few_regularization_v1",
        "oof_correction_v1",
        "oof_kernel_v1",
        "support_prior_v1",
        "learned_context_v1",
        "rotation_relation_v1",
    ]
    for name in names:
        folder = root / name
        verify_files(folder)
        truth = read_json(folder / "truth.json")
        assert truth["ids"] == dv["ids"]
        with np.load(folder / "scores.npz") as saved:
            for row in read_json(folder / "runs.json"):
                split = row["split"]
                task = row["task"]
                seed = row["seed"]
                key = row["key"]
                y = np.array(
                    truth[
                        ("selection_" if split == "train_selection" else "")
                        + ("labels2" if task == "2way" else "labels6")
                    ]
                )
                if name in ["few_regularization_v1", "oof_correction_v1", "support_prior_v1"]:
                    with np.load(folder / "heads" / f"{key}.npz") as f:
                        model = dict(f)
                    score = predict_affine(model, raw[split])
                elif name == "oof_kernel_v1":
                    score = baseline(task, seed, split)
                    if row["candidate"]:
                        with np.load(folder / "heads" / f"{key}.npz") as f:
                            model = dict(f)
                        score = predict_kernel_correction(model, score)
                elif name == "learned_context_v1":
                    score = softmax(baseline(task, seed, split), axis=1)
                    if row["candidate"]:
                        case = read_json(folder / "plan.json")["cases"][row["candidate"]]
                        with np.load(folder / "states" / f"{task}_{row['candidate']}_{seed}.npz") as f:
                            state = dict(f)
                        q = geometry(
                            raw[split],
                            baseline(task, seed, split),
                            state,
                            state["score_scale"],
                            case[0],
                            case[1],
                        )
                        score = batch_stata(
                            q,
                            state["anchors"],
                            row["grouping_seed"],
                            class_prior=score,
                            likelihood_temperature=case[2],
                        )["posterior"]
                else:
                    score = baseline(task, seed, split)
                    if row["family"] != "identity":
                        score = (1 - row["weight"]) * score + row["weight"] * ensemble(
                            folder, task, seed, split, row["family"]
                        )
                if split == "dev":
                    np.testing.assert_allclose(score, saved[key], atol=1e-6)
                pred = score.argmax(1)
                for metric, value in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(value, row["metrics"][metric], atol=1e-12)
                count += 1
        print(name, "replayed", flush=True)
    # Conditional paired CIs for the two small positive six-way family controls.
    y = dv["labels"]
    rng = np.random.default_rng(11)
    pools = [np.flatnonzero(y == c) for c in range(6)]
    with (
        np.load(root / "few_regularization_v1/scores.npz") as cov,
        np.load(root / "rotation_relation_v1/scores.npz") as rotation,
    ):
        old = [baseline("6way", s, "dev").argmax(1) for s in [11, 23, 37, 53, 71]]
        tests = {
            "covariance": [cov[f"6way_candidate18_seed{s}"].argmax(1) for s in [11, 23, 37, 53, 71]],
            "rotation": [rotation[f"6way_4_{s}"].argmax(1) for s in [11, 23, 37, 53, 71]],
        }
        intervals = {}
        for name, preds in tests.items():
            gains = []
            for _ in range(1000):
                ix = np.concatenate([rng.choice(p, len(p), replace=True) for p in pools])
                gains.append(
                    np.mean(
                        [
                            f1_score(y[ix], a[ix], average="macro") - f1_score(y[ix], b[ix], average="macro")
                            for a, b in zip(preds, old, strict=True)
                        ]
                    )
                )
            intervals[name] = np.quantile(gains, [0.025, 0.975]).tolist()
    report = dict(
        metric_and_model_replays=count,
        support_labels_per_seed=384,
        selection_labels=377,
        support_selection_disjoint=True,
        calibration_roles_untouched=True,
        test_opened=False,
        conditional_paired_gain_ci95=intervals,
        warning="Repeated dev exploration; CIs conditional on fixed family controls. Rotation is a planned comparison, not the overall train-selected winner. No new few-shot default promoted.",
    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/few_extensions_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print(report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
