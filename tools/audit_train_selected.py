"""Adversarial replay and paired diagnostics for the train-selected heads; no fitting."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import branch_contributions, prior_objective
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from tools.run_train_selected import validate_support


def audit(output):
    root = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(root)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
    plan = read_json(root / "plan.json")
    validate_support(tr, plan["support"])
    truth = read_json(root / "truth.json")
    assert truth["ids"] == dv["ids"]
    roles = plan["roles"]
    index = dict(zip(tr["ids"], tr["group_ids"], strict=True))
    groups = {index[k] for ids in plan["support"].values() for k in ids}
    for ids in roles.values():
        other = {index[k] for k in ids}
        assert not groups & other
        groups |= other
    selection = read_json(root / "selection.json")
    candidates = selection["candidates"]
    for task in ["2way", "6way"]:
        chosen = max(
            [r for r in candidates if r["task"] == task], key=lambda r: (r["mean"], -r["C"], not r["balance"])
        )
        assert chosen == selection["selected"][task]
    x = probe_features(dv["v"], dv["t"], "vtr_raw")
    rng = np.random.default_rng(20261202)
    order = rng.permutation(len(x))
    permutation = rng.permutation(len(x))
    diagnostics = []
    paired = []
    with np.load(root / "scores.npz") as scores:
        for task in ["2way", "6way"]:
            choice = selection["selected"][task]
            y = np.array(truth["labels2" if task == "2way" else "labels6"])
            for seed in [11, 23, 37, 53, 71]:
                key = f"{task}_balanced{choice['balance']}_C{choice['C']}_seed{seed}"
                with np.load(root / "heads" / (key + ".npz")) as h:
                    model = {k: h[k] for k in h.files}
                z = predict_affine(model, x)
                np.testing.assert_array_equal(z, scores[key])
                # No sample grouping/order dependence in affine inference.
                np.testing.assert_allclose(predict_affine(model, x[order]), z[order], atol=1e-10)
                np.testing.assert_allclose(predict_affine(model, x[:1]), z[:1], atol=1e-10)
                parts = branch_contributions(model, dv["v"], dv["t"])
                np.testing.assert_allclose(parts.sum(1), z, atol=1e-8)
                shuffled = predict_affine(model, probe_features(dv["v"], dv["t"][permutation], "vtr_raw"))
                p = softmax(z, axis=1)
                pred = z.argmax(1)
                correct = pred == y
                diagnostics.append(
                    dict(
                        key=key,
                        macro_f1=f1_score(y, pred, average="macro"),
                        shuffled_title_f1=f1_score(y, shuffled.argmax(1), average="macro"),
                        shuffled_prediction_change=float((pred != shuffled.argmax(1)).mean()),
                        confidence_raw_correct=float(p.max(1)[correct].mean()),
                        confidence_raw_wrong=float(p.max(1)[~correct].mean()),
                        wrong_high_confidence_09=int(((p.max(1) >= 0.9) & ~correct).sum()),
                        warning="Raw softmax is uncalibrated; shuffled pair truth is not relabeled.",
                    )
                )
                if task == "2way":
                    old = scores[f"2way_balancedFalse_C1_seed{seed}"].argmax(1)
                    paired.append((old, pred))
        # Stratified paired query bootstrap, conditional on these five fixed seeds.
        y = np.array(truth["labels2"])
        pools = [np.flatnonzero(y == c) for c in [0, 1]]
        deltas = []
        for _ in range(1000):
            ix = np.concatenate([rng.choice(a, len(a), replace=True) for a in pools])
            deltas.append(
                np.mean(
                    [
                        f1_score(y[ix], b[ix], average="macro") - f1_score(y[ix], a[ix], average="macro")
                        for a, b in paired
                    ]
                )
            )
    # Finite-difference check weighted loss gradient, independent of full-size fitting.
    small = rng.normal(size=(9, 4))
    labels = np.arange(9) % 2
    prior = rng.normal(size=(4, 2))
    theta = rng.normal(size=10)
    grad_errors = []
    for weights in [None, np.array([1.0, 2.0, 3.0] * 3)]:
        _, g = prior_objective(theta, small, labels, prior, 0.1, weights)
        numeric = []
        for j in range(len(theta)):
            step = np.zeros_like(theta)
            step[j] = 1e-5
            numeric.append(
                (
                    prior_objective(theta + step, small, labels, prior, 0.1, weights)[0]
                    - prior_objective(theta - step, small, labels, prior, 0.1, weights)[0]
                )
                / 2e-5
            )
        error = float(np.max(np.abs(g - numeric)))
        assert error < 1e-6
        grad_errors.append(error)
    report = dict(
        test_opened=False,
        new_fits=0,
        selection_replayed=True,
        group_roles_disjoint=True,
        head_and_batch_replays=10,
        branch_replays=10,
        diagnostics=diagnostics,
        weighted_objective_gradient_errors=grad_errors,
        balanced_binary_gain_query_bootstrap=dict(
            replicates=1000,
            ci95=np.quantile(deltas, [0.025, 0.975]).tolist(),
            scope="Stratified paired queries conditional on the same five seeds; not seed/population/test certainty.",
        ),
        unresolved=[
            "binary calibration/output/demo not integrated",
            "runtime cache/serving dependency mismatch",
            "historical dev selection exposure",
            "semantic image families not exhausted",
            "raw source labels not revalidated",
        ],
    )
    with exclusive_output(output) as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print(report["balanced_binary_gain_query_bootstrap"])
    print("Passed replay, ordering/batch/branch, selection and weighted gradient checks")


if __name__ == "__main__":
    audit("artifacts/fakeddit_v3/result_audits/qa_train_selected_v2")
