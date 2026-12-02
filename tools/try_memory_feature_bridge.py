"""Use zero-shot pseudo-memory as nonlinear features; fit only the fixed labeled support."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.block_heads import fit_prompt_prior, prior_objective, support_scaling
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.pseudo_memory import memory_density, select_diverse
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run(output, refined=False):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    previous = read_json(source / "plan.json")
    support = previous["support"]
    choice = read_json(source / "selection.json")["selected"]
    assert read_json(source / "truth.json")["ids"] == dv["ids"]
    index = {k: i for i, k in enumerate(tr["ids"])}
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    xraw = probe_features(tr["v"], tr["t"], "vtr_raw")
    qraw = probe_features(dv["v"], dv["t"], "vtr_raw")
    x, a = paired_space(tr["v"], tr["t"], ai, at)
    q, _ = paired_space(dv["v"], dv["t"], ai, at)
    x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
    teacher = x @ a.T
    rows, arrays, pseudo_ids = [], {}, {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                support=support,
                C=choice,
                beta=30,
                pseudo_classes=6,
                memory_per_class=50,
                feature_methods=["refined_density6"] if refined else ["density6", "kernel300"],
                strengths=[0.5, 1, 2],
                reference_excludes_current_support=True,
                new_task_labels=0,
                test_opened=False,
                warning="Exploratory fixed grid; no best-seed selection. Reference uses image/title features only.",
            ),
        )
        with np.load(source / "scores.npz") as base_scores:
            for task in ["2way", "6way"]:
                aa = [group_anchors(z) for z in [ai, at]] if task == "2way" else [ai, at]
                c = choice[task]["C"]
                for seed in [11, 23, 37, 53, 71]:
                    ix = np.array([index[k] for k in support[str(seed)]])
                    ref = np.setdiff1d(np.arange(len(x)), ix)
                    picked = ref[select_diverse(x[ref], teacher[ref], count=50, pool=500, penalty=0)]
                    assert not set(picked.ravel()) & set(ix)
                    pseudo_ids[f"{task}_{seed}"] = [[tr["ids"][i] for i in row] for row in picked]
                    memory = x[picked.reshape(-1)]
                    htrain = np.exp(30 * (x[ix] @ memory.T - 1))
                    hquery = np.exp(30 * (q @ memory.T - 1))
                    assignment = np.repeat(np.eye(6), 50, axis=0)
                    dtrain = memory_density(x[ix], memory, assignment, beta=30)
                    dquery = memory_density(q, memory, assignment, beta=30)
                    methods = [("density6", dtrain, dquery), ("kernel300", htrain, hquery)]
                    if refined:
                        refined_source = Path(
                            "results/zero_shot/pipeline_search/dev_n2997/refined_mix_confirmation_v1"
                        )
                        verify_files(refined_source)
                        with np.load(refined_source / "states/full.npz") as state:
                            assignment = state["assignments"][ref]
                        memory = x[ref]
                        dtrain = memory_density(x[ix], memory, assignment, beta=30)
                        dquery = memory_density(q, memory, assignment, beta=30)
                        methods = [("refined_density6", dtrain, dquery)]
                        pseudo_ids[f"{task}_{seed}"] = [tr["ids"][i] for i in ref]
                    y = binary_labels(tr["labels"][ix]) if task == "2way" else tr["labels"][ix]
                    target = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                    balance = choice[task]["balance"]
                    weight = 1 / np.bincount(y)[y] if balance else None
                    oldprior, _ = fit_prompt_prior(
                        tr["v"][ix], tr["t"][ix], y, c, 30, *aa, sample_weight=weight
                    )
                    keybase = f"{task}_balanced{balance}_C{c}_seed{seed}"
                    zbase = base_scores[keybase]
                    arrays[f"baseline_{task}_{seed}"] = zbase
                    rows.append(
                        dict(
                            key=f"baseline_{task}_{seed}",
                            task=task,
                            seed=seed,
                            method="baseline",
                            metrics=(binary_metrics if task == "2way" else metrics)(target, zbase.argmax(1)),
                        )
                    )
                    with np.load(source / "heads" / f"{keybase}.npz") as basehead:
                        covariance_weight = basehead["weight"] - 0.9 * oldprior["weight"]
                        covariance_bias = basehead["bias"] - 0.9 * oldprior["bias"]
                    covariance_residual = qraw @ covariance_weight.T + covariance_bias
                    np.testing.assert_allclose(
                        covariance_residual, zbase - 0.9 * predict_affine(oldprior, qraw), atol=1e-10
                    )
                    scaling = support_scaling(tr["v"][ix], tr["t"][ix], "block_rms_relation_half")
                    raw_train = (xraw[ix] - scaling["mean"]) / scaling["scale"]
                    raw_query = (qraw - scaling["mean"]) / scaling["scale"]
                    prior_raw = np.concatenate(
                        [0.75 * aa[0], 0.25 * aa[1], np.zeros((len(aa[0]), 2 * tr["v"].shape[1] + 1))], axis=1
                    )
                    prior_raw -= prior_raw.mean(0, keepdims=True)
                    for method, ht, hq in methods:
                        mean = ht.mean(0)
                        scale = max(float(np.sqrt(np.sum(ht.var(0)))), 1e-12)
                        for strength in [0.5, 1, 2]:
                            started = time.perf_counter()
                            xx = np.concatenate([raw_train, strength * (ht - mean) / scale], axis=1)
                            qq = np.concatenate([raw_query, strength * (hq - mean) / scale], axis=1)
                            prior = np.concatenate(
                                [(30 * prior_raw * scaling["scale"]).T, np.zeros((ht.shape[1], len(aa[0])))],
                                axis=0,
                            )
                            result = minimize(
                                prior_objective,
                                np.zeros((xx.shape[1] + 1) * len(aa[0])),
                                args=(xx, y, prior, 1 / (c * len(y)), weight),
                                jac=True,
                                method="L-BFGS-B",
                                options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7, maxcor=20),
                            )
                            if not result.success:
                                raise ValueError(result.message)
                            ww = prior + result.x[: prior.size].reshape(prior.shape)
                            bias = result.x[prior.size :]
                            z = 0.9 * (qq @ ww + bias) + covariance_residual
                            key = f"{task}_{method}_s{strength}_seed{seed}"
                            arrays[key] = z
                            np.savez_compressed(
                                out / "heads" / f"{key}.npz",
                                weight=ww,
                                bias=bias,
                                reference=memory,
                                feature_mean=mean,
                                feature_scale=scale,
                                strength=strength,
                                raw_mean=scaling["mean"],
                                raw_scale=scaling["scale"],
                                covariance_weight=covariance_weight,
                                covariance_bias=covariance_bias,
                                assignments=assignment,
                            )
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    seed=seed,
                                    method=method,
                                    strength=strength,
                                    fit_seconds=time.perf_counter() - started,
                                    metrics=(binary_metrics if task == "2way" else metrics)(
                                        target, z.argmax(1)
                                    ),
                                )
                            )
                    print(task, seed, "done", flush=True)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        write_json(out / "pseudo_ids.json", pseudo_ids)
        write_json(out / "runs.json", rows)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        for method in ["baseline", "refined_density6"] if refined else ["baseline", "density6", "kernel300"]:
            for strength in [None] if method == "baseline" else [0.5, 1, 2]:
                rr = [
                    r
                    for r in rows
                    if r["task"] == task and r["method"] == method and r.get("strength") == strength
                ]
                vv = [r["metrics"]["macro_f1"] for r in rr]
                print(
                    task,
                    method,
                    strength,
                    "mean/std",
                    100 * np.mean(vv),
                    100 * np.std(vv, ddof=1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.output, args.refined)
