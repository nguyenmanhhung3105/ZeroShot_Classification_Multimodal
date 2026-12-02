"""Describe remaining paired-input errors without choosing or altering predictions."""

from pathlib import Path

import numpy as np
from scipy.special import softmax

from fakeddit_v3.block_heads import branch_contributions
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.dataset import read_split
from fakeddit_v3.workflow import feature_block


def execute():
    p = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(p)
    selection = read_json(p / "selection.json")["selected"]
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    d = feature_block(ref["dataset"], study / "dev_cache", "dev")
    rows, _, _ = read_split(ref["dataset"], "dev")
    reports = []
    examples = {}
    with np.load(p / "scores.npz") as scores:
        for task in ["2way", "6way"]:
            cfg = selection[task]
            y = (d["labels"] > 0).astype(int) if task == "2way" else d["labels"]
            for seed in [11, 23, 37, 53, 71]:
                k = f"{task}_balanced{cfg['balance']}_C{cfg['C']}_seed{seed}"
                z = scores[k]
                with np.load(p / "heads" / (k + ".npz")) as h:
                    parts = branch_contributions(h, d["v"], d["t"])
                pred = z.argmax(1)
                correct = pred == y
                prob = softmax(z, axis=1)
                top = np.argsort(-z, axis=1)
                true_rank = np.argmax(top == y[:, None], axis=1) + 1
                votes = parts.argmax(2)
                agree = (votes == votes[:, 0, None]).all(1)
                error = ~correct
                groups = {}
                for name, mask in {
                    "all": np.ones(len(y), dtype=bool),
                    "branch_agreement": agree,
                    "branch_disagreement": ~agree,
                    "titles_5_to_7": np.array([r["word_count"] <= 7 for r in rows]),
                    "titles_8_plus": np.array([r["word_count"] >= 8 for r in rows]),
                    "small_short_side_under128": np.array([min(r["oriented_size"]) < 128 for r in rows]),
                    "short_side_128_plus": np.array([min(r["oriented_size"]) >= 128 for r in rows]),
                }.items():
                    groups[name] = dict(
                        n=int(mask.sum()),
                        errors=int((mask & error).sum()),
                        accuracy=float(correct[mask].mean()) if mask.any() else None,
                    )
                n = int(error.sum())
                reports.append(
                    dict(
                        task=task,
                        seed=seed,
                        errors=n,
                        true_class_rank_counts=np.bincount(true_rank[error], minlength=z.shape[1] + 1)[
                            1:
                        ].tolist(),
                        wrong_with_all_branches_agree=int((error & agree).sum()),
                        groups=groups,
                        warning="Branch logits share bias by convention; agreement/confidence correlations are descriptive, not proof of causality.",
                    )
                )
                if task == "6way" and seed == 11:
                    examples = dict(
                        ids=d["ids"],
                        true=y.tolist(),
                        predicted=pred.tolist(),
                        true_rank=true_rank.tolist(),
                        raw_confidence=prob.max(1).tolist(),
                        branches_vote=votes.tolist(),
                        wrong_id_order=[d["ids"][i] for i in np.flatnonzero(error)],
                    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/residual_errors_v1") as out:
        write_json(
            out / "report.json", dict(records=reports, test_opened=False, new_fits=0, labels_changed=False)
        )
        write_json(out / "examples.json", examples)
        seal_files(out)
    for task in ["2way", "6way"]:
        rr = [r for r in reports if r["task"] == task]
        print(
            task,
            "errors mean",
            np.mean([r["errors"] for r in rr]),
            "wrong with all branches agreeing",
            np.mean([r["wrong_with_all_branches_agree"] for r in rr]),
        )
        print("true rank error counts", np.mean([r["true_class_rank_counts"] for r in rr], axis=0))


if __name__ == "__main__":
    execute()
