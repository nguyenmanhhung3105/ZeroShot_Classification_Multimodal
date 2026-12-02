"""Test whether better unlabeled priors help batch StatA; report all five grouping seeds."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import apply_stata_delta, batch_stata, paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    verify_files(root / "teacher_repair_confirmation_v1")
    with np.load(root / "teacher_repair_confirmation_v1/scores.npz") as saved:
        base6 = saved["repaired_full"]
    with np.load(root / "teacher_repair_confirmation_v1/states/full.npz") as saved:
        six_prompt = saved["teacher_anchors"]
        six_centroid = unit(saved["memory"].mean(1))
    style = Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes")
    p = load_prototypes(style, read_json(style / "metadata.json")["bank"])
    ai, at = [group_anchors(unit(p[k].mean(1))) for k in ["image", "title"]]
    _, a2 = paired_space(tr["v"], tr["t"], ai, at)
    base2 = softmax(100 * (q @ a2.T), axis=1)
    rt = x @ a2.T
    mem = []
    for c in range(2):
        ix = np.argsort(-(rt[:, c] - rt[:, 1 - c]), kind="stable")[:200]
        mem.append(x[ix].mean(0))
    centroid2 = unit(np.array(mem))
    rows, arrays = [], {}
    with exclusive_output(root / "repaired_stata_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                seeds=[11, 23, 37, 53, 71],
                prior_6way="repaired200_memory",
                prior_2way="style_prompts",
                prototype_sources=["prompt", "unlabeled_reference_centroid"],
                fit_real_labels=0,
                batch_size=75,
                max_iter=10,
                neighbors=3,
                test_opened=False,
                regime="transductive_unlabeled_query_batch",
                warning="Project adaptation with supplied prior, not original StatA reproduction. No best grouping seed selection.",
            ),
        )
        for task, base, prototypes in [
            ("2way", base2, {"prompt": a2, "reference_centroid": centroid2}),
            ("6way", base6, {"prompt": six_prompt, "reference_centroid": six_centroid}),
        ]:
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for name, anchors in prototypes.items():
                for seed in [11, 23, 37, 53, 71]:
                    result = batch_stata(q, anchors, seed, class_prior=base)
                    np.savez_compressed(
                        out / "states" / f"{task}_{name}_{seed}.npz",
                        **{k: v for k, v in result.items() if k != "fallback_rows"},
                        anchors=anchors,
                    )
                    for method, z in [
                        ("posterior", result["posterior"]),
                        ("blend25", 0.75 * base + 0.25 * result["posterior"]),
                        (
                            "delta25",
                            apply_stata_delta(
                                np.log(np.maximum(base, 1e-30)), result["prior"], result["posterior"], 0.25
                            ),
                        ),
                    ]:
                        key = f"{task}_{name}_{method}_seed{seed}"
                        arrays[key] = z
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                prototype=name,
                                method=method,
                                seed=seed,
                                metrics=(binary_metrics if task == "2way" else metrics)(y, z.argmax(1)),
                            )
                        )
                print(task, name, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        for proto in ["prompt", "reference_centroid"]:
            for method in ["posterior", "blend25", "delta25"]:
                rr = [
                    r["metrics"]["macro_f1"]
                    for r in rows
                    if r["task"] == task and r["prototype"] == proto and r["method"] == method
                ]
                print(task, proto, method, 100 * np.mean(rr), 100 * np.std(rr, ddof=1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
