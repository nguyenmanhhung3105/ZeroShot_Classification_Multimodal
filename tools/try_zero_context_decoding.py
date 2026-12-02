"""Conservative fixed fusion and declared-cohort prior matching of unlabeled query scores."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.zero_adapt import fit_score_prior


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    for name in ["context_geometry_v1", "context_temperature_v1", "refined_mix_confirmation_v1"]:
        verify_files(root / name)
    truth = read_json(root / "context_geometry_v1/truth.json")
    rows, arrays = [], {}
    with exclusive_output(root / "context_decoding_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                grouping_seeds=[11, 23, 37, 53, 71],
                fusion_weights=[0.1, 0.25, 0.5],
                prior_strengths=[0.25, 0.5, 1],
                declared_priors={"2way": [1 / 6, 5 / 6], "6way": [1 / 6] * 6},
                fit_real_labels=0,
                regime="transductive_query_scores_with_declared_cohort_prior",
                test_opened=False,
                warning="Prior matching uses all unlabeled query scores and the known quota design; not natural-deployment calibration or ordinary independent predictions. Reused dev exploratory.",
            ),
        )
        with (
            np.load(root / "context_geometry_v1/scores.npz") as b,
            np.load(root / "context_temperature_v1/scores.npz") as c,
            np.load(root / "refined_mix_confirmation_v1/scores.npz") as old,
        ):
            for task in ["2way", "6way"]:
                y = np.array(truth["labels2" if task == "2way" else "labels6"])
                fn = binary_metrics if task == "2way" else metrics
                prior = np.array([1 / 6, 5 / 6]) if task == "2way" else np.ones(6) / 6
                for seed in [11, 23, 37, 53, 71]:
                    base = (
                        b[f"2way_paired_batch150_k3_seed{seed}_posterior"]
                        if task == "2way"
                        else c[f"6way_paired_temperature25_seed{seed}"]
                    )
                    logp = np.log(np.maximum(base, 1e-30))
                    state = fit_score_prior(logp, prior, 1)
                    np.savez_compressed(out / "states" / f"{task}_seed{seed}.npz", **state)
                    for strength in [0.25, 0.5, 1]:
                        key = f"{task}_prior{strength}_seed{seed}"
                        z = softmax(logp + strength * state["bias"], axis=1)
                        arrays[key] = z
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                seed=seed,
                                method="declared_prior",
                                weight=strength,
                                metrics=fn(y, z.argmax(1)),
                            )
                        )
                    if task == "6way":
                        for weight in [0.1, 0.25, 0.5]:
                            key = f"6way_fuse{weight}_seed{seed}"
                            z = (1 - weight) * old["full"] + weight * base
                            arrays[key] = z
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    seed=seed,
                                    method="fixed_v2_fusion",
                                    weight=weight,
                                    metrics=fn(y, z.argmax(1)),
                                )
                            )
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", truth)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        for method in ["declared_prior", "fixed_v2_fusion"]:
            for w in [0.25, 0.5, 1] if method == "declared_prior" else [0.1, 0.25, 0.5]:
                rr = [
                    r["metrics"]["macro_f1"]
                    for r in rows
                    if r["task"] == task and r["method"] == method and r["weight"] == w
                ]
                if rr:
                    print(task, method, w, 100 * np.mean(rr), 100 * np.std(rr, ddof=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
