"""Graph connectivity and multiple pseudo-support prototypes, with zero true-label fitting."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_score_prior
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    source = Path("results/zero_shot/pipeline_search/dev_n2997/zero_pipeline_search_v1")
    verify_files(source)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    s = Path(ref["study"])
    tr = feature_block(ref["dataset"], s / "train_cache", "train")
    dv = feature_block(ref["dataset"], s / "dev_cache", "dev")
    tr.pop("labels")
    pp = [
        load_prototypes(p, read_json(p / "metadata.json")["bank"])
        for p in [
            s / "prototypes",
            Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
            Path("artifacts/fakeddit_v3/diagnostics/observable_prompts_v1/prototypes"),
        ]
    ]
    records = []
    arrays = {}
    selected_ids = {}
    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="expanded-zero-search-v1",
                code_sha256=file_hash(__file__),
                source=str(source),
                train_ids=tr["ids"],
                dev_ids=dv["ids"],
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                graph_grid=dict(k=[5, 15], alpha=[0.3, 0.7, 0.9], gamma=[1.0, 5.0]),
                memory_grid=dict(K=[5, 20, 50], beta=[10, 30, 100]),
                label_use="True labels only for metric reporting; pseudo-support IDs selected by prompt margins,not actual class.",
                test_opened=False,
                scope="Exploratory follow-up on reused dev; no automatic best-dev promotion",
            ),
        )

        def record(task, key, z, kind):
            y = (dv["labels"] > 0).astype(int) if task == "2way" else dv["labels"]
            fn = binary_metrics if task == "2way" else metrics
            arrays[key] = z
            records.append(dict(key=key, task=task, kind=kind, metrics=fn(y, z.argmax(1))))

        with np.load(source / "scores.npz") as parent:
            for task in ["2way", "6way"]:
                a0 = [unit(pp[0][k].mean(1)) for k in ["image", "title"]]
                ae = [unit(np.concatenate([p[k] for p in pp], axis=1).mean(1)) for k in ["image", "title"]]
                if task == "2way":
                    a0, ae = [list(map(group_anchors, z)) for z in [a0, ae]]
                x, a = paired_space(tr["v"], tr["t"], *a0)
                q, _ = paired_space(dv["v"], dv["t"], *a0)
                _, ea = paired_space(tr["v"], tr["t"], *ae)
                x, q, a, ea = [np.asarray(z, dtype=float) for z in [x, q, a, ea]]
                prior = np.array([1 / 6, 5 / 6]) if task == "2way" else np.ones(6) / 6
                ps = parent[task + "_main_proxy_raw"]
                proxy = softmax(ps / 0.04, axis=1)
                main = parent[task + "_main_baseline"]
                for mode, anchors in [("main_raw", a), ("ensemble_transport", ea)]:
                    rs = x @ anchors.T
                    ds = q @ anchors.T
                    correction = fit_score_prior(rs, prior, 0.03)
                    fit_aff = rs if mode == "main_raw" else softmax(rs / 0.03 + correction["bias"], axis=1)
                    query_aff = ds if mode == "main_raw" else softmax(ds / 0.03 + correction["bias"], axis=1)
                    for k in [5, 15]:
                        for alpha in [0.3, 0.7, 0.9]:
                            for gamma in [1.0, 5.0]:
                                g = fit_graph(
                                    x, anchors, k=k, gamma=gamma, alpha=alpha, class_affinities=fit_aff
                                )
                                z = predict_graph(g, q, class_affinities=query_aff)
                                gp = z / z.sum(1, keepdims=True)
                                key = f"{task}_graph_{mode}_k{k}_a{alpha}_g{gamma}"
                                record(task, key, gp, "graph_grid")
                                if task == "6way":
                                    record(
                                        task, key + "_proxy75", 0.75 * proxy + 0.25 * gp, "graph_proxy_grid"
                                    )
                                np.savez_compressed(out / "states" / (key + ".npz"), **pack_graph(g))
                    print(task, mode, "graph grid finished", flush=True)
                # Multi-proxy memory with confident class-relative pseudo ranking.
                for teacher, logits in [
                    ("raw", x @ a.T),
                    ("transport", x @ a.T / 0.03 + fit_score_prior(x @ a.T, prior, 0.03)["bias"]),
                ]:
                    for count in [5, 20, 50]:
                        selected = []
                        for c in range(len(a)):
                            other = logits.copy()
                            other[:, c] = -np.inf
                            margin = logits[:, c] - other.max(1)
                            selected.append(np.argsort(-margin, kind="stable")[:count])
                        selected = np.array(selected)
                        ident = f"{task}_memory_{teacher}_K{count}"
                        selected_ids[ident] = [[tr["ids"][i] for i in row] for row in selected]
                        affinity = q @ x[selected.ravel()].T
                        affinity = affinity.reshape(len(q), len(a), count)
                        for beta in [10, 30, 100]:
                            z = (logsumexp(beta * affinity, axis=2) - np.log(count)) / beta
                            key = ident + f"_beta{beta}"
                            record(task, key, z, "pseudo_memory")
                            # Raw cosine-scale combination, fixed50/50; no labeled interpolation fit.
                            record(task, key + "_base50", 0.5 * z + 0.5 * main, "pseudo_memory_blend")
                    print(task, teacher, "pseudo-memory finished", flush=True)
        write_json(out / "runs.json", records)
        write_json(out / "pseudo_memory_ids.json", selected_ids)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print("Completed", len(records), "fixed readouts", flush=True)
    for task in ["2way", "6way"]:
        top = sorted([r for r in records if r["task"] == task], key=lambda r: -r["metrics"]["macro_f1"])[:5]
        print(task, [(r["key"], r["metrics"]["macro_f1"]) for r in top], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
