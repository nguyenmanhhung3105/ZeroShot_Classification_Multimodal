"""Reference-pool confirmation of proxy + multi-pseudo-memory; true labels never enter fit."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_proxy
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    s = Path(ref["study"])
    tr = feature_block(ref["dataset"], s / "train_cache", "train")
    dv = feature_block(ref["dataset"], s / "dev_cache", "dev")
    tr.pop("labels")
    p = load_prototypes(s / "prototypes", read_json(s / "bank.json"))
    a = [unit(p[k].mean(1)) for k in ["image", "title"]]
    x, anchors = paired_space(tr["v"], tr["t"], *a)
    q, _ = paired_space(dv["v"], dv["t"], *a)
    x, q, anchors = [np.asarray(z, dtype=float) for z in [x, q, anchors]]
    base = q @ anchors.T
    records = []
    arrays = {}
    ids = {}

    def memory_features(xx, reference_scores):
        selected = []
        for c in range(6):
            other = reference_scores.copy()
            other[:, c] = -np.inf
            selected.append(np.argsort(-(reference_scores[:, c] - other.max(1)), kind="stable")[:50])
        return np.array(selected)

    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="pseudo-memory-confirm-v1",
                code_sha256=file_hash(__file__),
                reference_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                true_labels_used_for_fit=False,
                K=50,
                beta=30,
                teacher_temperature=0.01,
                proxy_temperature=0.04,
                memory_softmax_scale=100,
                memory_weights=[0.25, 0.5],
                seeds=[11, 23, 37, 53, 71],
                test_opened=False,
                warning="Exploratory after dev screen; reference-subset robustness,not new held-out evaluation.",
            ),
        )

        def record(key, z, seed, weight):
            arrays[key] = z
            records.append(
                dict(key=key, seed=seed, memory_weight=weight, metrics=metrics(dv["labels"], z.argmax(1)))
            )
            print(key, round(records[-1]["metrics"]["macro_f1"] * 100, 3), flush=True)

        for seed in [None, 11, 23, 37, 53, 71]:
            ix = (
                np.arange(len(x))
                if seed is None
                else np.sort(np.random.default_rng(seed).permutation(len(x))[: int(0.9 * len(x))])
            )
            name = "full" if seed is None else str(seed)
            xx = x[ix]
            teacher = xx @ anchors.T
            model = fit_proxy(xx, anchors, softmax(teacher / 0.01, axis=1), steps=200)
            selected = memory_features(xx, teacher)
            mem = xx[selected]
            ids[name] = dict(
                reference_ids=[tr["ids"][i] for i in ix],
                pseudo_ids=[[tr["ids"][ix[i]] for i in row] for row in selected],
            )
            affinities = (q @ mem.reshape(-1, mem.shape[-1]).T).reshape(len(q), 6, 50)
            memory = (logsumexp(30 * affinities, axis=-1) - np.log(50)) / 30
            pm = softmax(100 * (0.5 * memory + 0.5 * base), axis=1)
            pp = softmax(q @ model["anchors"].T / 0.04, axis=1)
            np.savez_compressed(out / "states" / f"{name}.npz", **model, memory=mem, teacher_anchors=anchors)
            for w in [0.25, 0.5]:
                record(f"{name}_memory{w}", (1 - w) * pp + w * pm, seed, w)
        write_json(out / "runs.json", records)
        write_json(out / "reference_ids.json", ids)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays, baseline=base)
        seal_files(out)
    bm = metrics(dv["labels"], base.argmax(1))
    for w in [0.25, 0.5]:
        rr = [r for r in records if r["seed"] is not None and r["memory_weight"] == w]
        print(
            "weight",
            w,
            "meanstd",
            np.mean([r["metrics"]["macro_f1"] for r in rr]),
            np.std([r["metrics"]["macro_f1"] for r in rr], ddof=1),
            "minrecall",
            [(np.array(r["metrics"]["recall"]) - bm["recall"]).min() for r in rr],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
