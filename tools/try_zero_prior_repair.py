"""Fit score-marginal biases on leave-self-out unlabeled reference predictions only."""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_score_prior
from fakeddit_v3.zeroshot import load_prototypes


def density(kernel, p, loo=False):
    out = []
    for c in range(p.shape[1]):
        mass = p[:, c].sum() - p[:, c] if loo else p[:, c].sum()
        out.append((logsumexp(kernel + np.log(np.maximum(p[:, c], 1e-100)), axis=1) - np.log(mass)) / 30)
    return np.stack(out, axis=1)


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    old = root / "zero_memory_confirmation_v1"
    verify_files(old)
    verify_files(root / "refined_mix_confirmation_v1")
    ids = read_json(old / "reference_ids.json")["full"]["pseudo_ids"]
    with np.load(old / "states/full.npz") as st:
        a = st["teacher_anchors"]
        proxy = st["anchors"]
        memory = st["memory"]
    shape = memory.shape
    sim = 30 * (x @ memory.reshape(-1, shape[-1]).T).reshape(len(x), 6, 50)
    denominator = np.full((len(x), 6), 50.0)
    index = {k: i for i, k in enumerate(tr["ids"])}
    for c, row in enumerate(ids):
        for j, k in enumerate(row):
            sim[index[k], c, j] = -np.inf
            denominator[index[k], c] -= 1
    mem = (logsumexp(sim, axis=-1) - np.log(denominator)) / 30
    pp = softmax(x @ proxy.T / 0.04, axis=1)
    old_train = 0.75 * pp + 0.25 * softmax(100 * (0.5 * mem + 0.5 * (x @ a.T)), axis=1)
    kr = 30 * (x @ x.T)
    np.fill_diagonal(kr, -np.inf)
    with np.load(root / "refined_mix_confirmation_v1/states/full.npz") as st:
        assignment = st["assignments"]
    train = 0.75 * old_train + 0.25 * softmax(
        100 * (0.25 * (x @ a.T) + 0.75 * density(kr, assignment, True)), axis=1
    )
    with np.load(root / "refined_mix_confirmation_v1/scores.npz") as saved:
        query = saved["full"]
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [group_anchors(unit(p[k].mean(1))) for k in ["image", "title"]]
    ztrain = 0.75 * (tr["v"] @ ai.T) + 0.25 * (tr["t"] @ at.T)
    zquery = 0.75 * (dv["v"] @ ai.T) + 0.25 * (dv["t"] @ at.T)
    families = [
        (
            "6way",
            "refined",
            np.log(np.maximum(train, 1e-100)),
            np.log(np.maximum(query, 1e-100)),
            np.ones(6) / 6,
        ),
        ("2way", "declared_cohort_prior", 100 * ztrain, 100 * zquery, np.array([1 / 6, 5 / 6])),
        ("2way", "flat_decision_mass", 100 * ztrain, 100 * zquery, np.ones(2) / 2),
    ]
    rows, arrays = [], {}
    with exclusive_output(root / "prior_repair_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                code_sha256=file_hash(__file__),
                fit_real_labels=0,
                reference_leave_self_out=True,
                temperatures=[0.5, 1, 2],
                strengths=[0.25, 0.5, 1],
                test_opened=False,
                prior_scope="Six-way uniform and binary1:5 are declared cohort-design assumptions; binary flat2 is a decision-mass control, not an estimated natural prior.",
                warning="Repeated dev exploration; this is decision-prior adjustment, not confidence calibration.",
            ),
        )
        for task, name, rt, qt, prior in families:
            for temp in [0.5, 1, 2]:
                state = fit_score_prior(rt, prior, temp)
                np.savez_compressed(out / "states" / f"{task}_{name}_temp{temp}.npz", **state)
                for strength in [0.25, 0.5, 1]:
                    key = f"{task}_{name}_temp{temp}_strength{strength}"
                    z = qt / temp + strength * state["bias"]
                    y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                    rows.append(
                        dict(
                            key=key,
                            task=task,
                            metrics=(binary_metrics if task == "2way" else metrics)(y, z.argmax(1)),
                        )
                    )
                    arrays[key] = z
            print(task, name, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays, reference6=train)
        seal_files(out)
    for task in ["2way", "6way"]:
        print(
            task,
            [
                (r["key"], 100 * r["metrics"]["macro_f1"])
                for r in sorted(
                    [r for r in rows if r["task"] == task], key=lambda r: -r["metrics"]["macro_f1"]
                )[:5]
            ],
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
