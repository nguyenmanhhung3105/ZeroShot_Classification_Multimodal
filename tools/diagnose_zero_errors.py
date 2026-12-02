"""Post-fit error attribution and pseudo-reference quality; evaluation labels never fit a model."""

from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    verify_files(root / "refined_mix_confirmation_v1")
    verify_files(root / "zero_memory_confirmation_v1")
    with np.load(root / "refined_mix_confirmation_v1/states/full.npz") as state:
        pseudo = state["assignments"].argmax(1)
    ref = read_json(root / "zero_memory_confirmation_v1/reference_ids.json")["full"]
    index = {k: i for i, k in enumerate(tr["ids"])}
    purity = [
        np.bincount(tr["labels"][[index[k] for k in row]], minlength=6).tolist() for row in ref["pseudo_ids"]
    ]
    with (
        np.load(root / "refined_mix_confirmation_v1/scores.npz") as a,
        np.load(root / "hub_confirmation_v1/scores.npz") as b,
        np.load(root / "zero_pipeline_search_v1/scores.npz") as c,
    ):
        pred = a["full"].argmax(1)
        old = c["6way_main_baseline"].argmax(1)
        order = np.argsort(-a["full"], axis=1)
        y = dv["labels"]
        error = pred != y
        ranks = (order == y[:, None]).argmax(1) + 1
        report = dict(
            scope="Diagnostic use of true labels only after model fitting; no new thresholds, relabeling or pseudo-label cleanup fitted from these labels.",
            task="6way",
            n=len(y),
            errors=int(error.sum()),
            top2_in_errors=float((ranks[error] == 2).mean()),
            top3_in_errors=float((ranks[error] <= 3).mean()),
            predicted_counts=np.bincount(pred, minlength=6).tolist(),
            support_counts=np.bincount(y, minlength=6).tolist(),
            confusion=confusion_matrix(y, pred).tolist(),
            pseudo_reference_confusion_true_vs_pseudo=confusion_matrix(tr["labels"], pseudo).tolist(),
            top50_memory_true_label_counts=purity,
            corrected_from_original=int(((old != y) & (pred == y)).sum()),
            broken_from_original=int(((old == y) & (pred != y)).sum()),
            hub_corrected=int(((pred != y) & (b["full"].argmax(1) == y)).sum()),
            hub_broken=int(((pred == y) & (b["full"].argmax(1) != y)).sum()),
            test_opened=False,
        )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_error_focus_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print(report)


if __name__ == "__main__":
    run()
