"""Inductive pseudo-density refinement and support-only transfer of zero-label proxies."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def density(kernel, assignments, *, leave_self_out=False):
    result = []
    p = assignments
    for c in range(p.shape[1]):
        logs = np.log(np.maximum(p[:, c], 1e-100))
        mass = p[:, c].sum() - p[:, c] if leave_self_out else p[:, c].sum()
        result.append((logsumexp(kernel + logs[None, :], axis=1) - np.log(np.maximum(mass, 1e-100))) / 30)
    return np.stack(result, axis=1)


def run(output):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    labels = tr.pop("labels")
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    plan = read_json(source / "plan.json")
    support = plan["support"]
    lookup = {k: i for i, k in enumerate(tr["ids"])}
    assert read_json(source / "truth.json")["ids"] == dv["ids"]
    selected = read_json(source / "selection.json")["selected"]
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    rows, arrays = [], {}
    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="zero-refinement-bridge-v1",
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                zero_fit_labels=0,
                fewshot_support=support,
                fewshot_choices=selected,
                beta=30,
                temperatures=[0.01, 0.03],
                iterations=[1, 3],
                damping=0.5,
                reference_density_leave_self_out=True,
                test_opened=False,
                scope="Exploratory reused validate; few-shot proxy prior changes only, no extra support labels.",
            ),
        )

        def record(key, task, z, regime, seed=None):
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            m = (binary_metrics if task == "2way" else metrics)(y, z.argmax(1))
            np.testing.assert_allclose(m["macro_f1"], f1_score(y, z.argmax(1), average="macro"), atol=1e-12)
            rows.append(dict(key=key, task=task, regime=regime, seed=seed, metrics=m))
            arrays[key] = z

        for task in ["2way", "6way"]:
            aa = [group_anchors(a) for a in [ai, at]] if task == "2way" else [ai, at]
            x, a = paired_space(tr["v"], tr["t"], *aa)
            q, _ = paired_space(dv["v"], dv["t"], *aa)
            x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
            rt = x @ a.T
            qt = q @ a.T
            kr = 30 * (x @ x.T)
            np.fill_diagonal(kr, -np.inf)
            kq = 30 * (q @ x.T)
            for temp in [0.01, 0.03]:
                initial = softmax(rt / temp, axis=1)
                assignment = initial.copy()
                for iteration in range(1, 4):
                    dr = density(kr, assignment, leave_self_out=True)
                    assignment = 0.5 * initial + 0.5 * softmax((0.5 * dr + 0.5 * rt) / temp, axis=1)
                    if iteration not in [1, 3]:
                        continue
                    dq = density(kq, assignment)
                    np.savez_compressed(
                        out / "states" / f"{task}_temp{temp}_iter{iteration}.npz",
                        assignments=assignment,
                        teacher_anchors=a,
                    )
                    for weight in [0.25, 0.75]:
                        z = (1 - weight) * qt + weight * dq
                        record(
                            f"{task}_refine_temp{temp}_iter{iteration}_w{weight}",
                            task,
                            z,
                            "inductive_unlabeled_reference",
                        )
                print(task, temp, "density done", flush=True)
            # Change only semantic prior, reuse exactly the same supervised support and head C.
            zs = Path("results/zero_shot/pipeline_search/dev_n2997/diverse_memory_transfer_v1/states")
            with np.load(zs / f"{task}_proxy.npz") as saved:
                adapted = np.asarray(saved["anchors"])
            dim = tr["v"].shape[1]
            adapted_modalities = [unit(adapted[:, :dim]), unit(adapted[:, dim:])]
            choice = selected[task]
            for ratio in [0.5, 1]:
                anchors = [
                    unit((1 - ratio) * old + ratio * new)
                    for old, new in zip(aa, adapted_modalities, strict=True)
                ]
                for seed in [11, 23, 37, 53, 71]:
                    ix = [lookup[k] for k in support[str(seed)]]
                    y = binary_labels(labels[ix]) if task == "2way" else labels[ix]
                    model = fit_stage(
                        tr["v"][ix], tr["t"][ix], y, choice["C"], *anchors, balance=choice["balance"]
                    )
                    key = f"few_{task}_proxyprior{ratio}_seed{seed}"
                    np.savez_compressed(out / "states" / f"{key}.npz", **model)
                    record(
                        key,
                        task,
                        predict_affine(model, probe_features(dv["v"], dv["t"], "vtr_raw")),
                        "fewshot_with_unlabeled_proxy_prior",
                        seed,
                    )
                print(task, ratio, "few prior done", flush=True)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        write_json(out / "reference_ids.json", tr["ids"])
        write_json(out / "runs.json", rows)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        rr = [r for r in rows if r["task"] == task and r["seed"] is None]
        print(
            task,
            "ZS",
            [
                (r["key"], round(r["metrics"]["macro_f1"] * 100, 3))
                for r in sorted(rr, key=lambda r: -r["metrics"]["macro_f1"])[:4]
            ],
            flush=True,
        )
        for ratio in [0.5, 1]:
            rr = [
                r["metrics"]["macro_f1"]
                for r in rows
                if r["key"].startswith(f"few_{task}_proxyprior{ratio}_")
            ]
            print(task, ratio, "few mean/std", np.mean(rr), np.std(rr, ddof=1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.output)
