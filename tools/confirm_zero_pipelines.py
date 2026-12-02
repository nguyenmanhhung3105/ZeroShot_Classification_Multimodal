"""Follow-up stability, iterations, pairing and mixtures after the zero-label screen."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_proxy
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    source = Path("results/zero_shot/pipeline_search/dev_n2997/zero_pipeline_search_v1")
    verify_files(source)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
    parent = read_json(source / "plan.json")
    if (
        tr["fingerprint"] != parent["train_fingerprint"]
        or dv["fingerprint"] != parent["dev_fingerprint"]
        or dv["ids"] != parent["dev_ids"]
    ):
        raise ValueError("Parent cache mismatch")
    tr.pop("labels")
    paths = {
        "main": study / "prototypes",
        "style": Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
    }
    rows = []
    arrays = {}
    subsets = {}
    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                source_sha256=file_hash(source / "checksums.json"),
                code_sha256=file_hash(__file__),
                followup="Exploratory after first-screen dev; stability checks not fresh validation.",
                reference_pool_fraction=0.9,
                seeds=[11, 23, 37, 53, 71],
                proxy_steps=[200, 2000],
                mixture_weights=[0.25, 0.5, 0.75],
                true_labels_in_fit=False,
                test_opened=False,
            ),
        )

        def record(task, key, z, kind, seed=None):
            y = (dv["labels"] > 0).astype(int) if task == "2way" else dv["labels"]
            fn = binary_metrics if task == "2way" else metrics
            arrays[key] = z
            rows.append(dict(key=key, task=task, kind=kind, seed=seed, metrics=fn(y, z.argmax(1))))
            print(key, round(rows[-1]["metrics"]["macro_f1"] * 100, 3), flush=True)

        with np.load(source / "scores.npz") as old:
            for task, bank in [("6way", "main"), ("2way", "style")]:
                path = paths[bank]
                p = load_prototypes(path, read_json(path / "metadata.json")["bank"])
                ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
                if task == "2way":
                    ai, at = group_anchors(ai), group_anchors(at)
                x, a = paired_space(tr["v"], tr["t"], ai, at)
                q, _ = paired_space(dv["v"], dv["t"], ai, at)
                x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
                pseudo = softmax(x @ a.T / 0.01, axis=1)
                for steps in [200, 2000]:
                    state = fit_proxy(x, a, pseudo, steps=steps)
                    key = f"{task}_{bank}_proxy_steps{steps}"
                    np.savez_compressed(out / "states" / (key + ".npz"), **state)
                    z = q @ state["anchors"].T
                    record(task, key, z, "iterations")
                    if steps == 200:
                        np.testing.assert_allclose(z, old[f"{task}_{bank}_proxy_raw"], atol=1e-10)
                for seed in [11, 23, 37, 53, 71]:
                    ix = np.sort(np.random.default_rng(seed).permutation(len(x))[: int(0.9 * len(x))])
                    subsets[str(seed)] = [tr["ids"][i] for i in ix]
                    state = fit_proxy(x[ix], a, pseudo[ix], steps=200)
                    key = f"{task}_{bank}_pool90_seed{seed}"
                    np.savez_compressed(out / "states" / (key + ".npz"), **state)
                    record(task, key, q @ state["anchors"].T, "reference_subsets", seed)
                # Input pairing stress is not scored as accuracy on a new valid dataset.
                permutation = derangement(dv["group_ids"], 433)
                qp, _ = paired_space(dv["v"], dv["t"][permutation], ai, at)
                with np.load(source / "states" / f"{task}_{bank}_proxy_raw.npz") as h:
                    record(
                        task,
                        f"{task}_{bank}_shuffled_query_stress",
                        qp @ h["anchors"].T,
                        "invalid_pair_stress",
                    )
                if task == "6way":
                    ps = softmax(old["6way_main_proxy_raw"] / 0.04, axis=1)
                    for graph_name in [
                        "6way_main_graph_raw",
                        "6way_main_graph_transport",
                        "6way_main_relation_graph",
                        "6way_ensemble_graph_transport",
                    ]:
                        g = old[graph_name]
                        gp = g / g.sum(1, keepdims=True)
                        for w in [0.25, 0.5, 0.75]:
                            record(task, graph_name + f"_proxy_mix{w}", (1 - w) * ps + w * gp, "mixture")
        write_json(out / "subsets.json", subsets)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
