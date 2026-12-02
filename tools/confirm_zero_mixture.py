"""Confirm promising zero-label mixture on five unlabeled reference subsets; no label fitting."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_proxy, fit_score_prior
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    source = Path("results/zero_shot/pipeline_search/dev_n2997/zero_pipeline_search_v1")
    verify_files(source)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    s = Path(ref["study"])
    tr = feature_block(ref["dataset"], s / "train_cache", "train")
    dv = feature_block(ref["dataset"], s / "dev_cache", "dev")
    tr.pop("labels")
    paths = [
        s / "prototypes",
        Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
        Path("artifacts/fakeddit_v3/diagnostics/observable_prompts_v1/prototypes"),
    ]
    pp = [load_prototypes(p, read_json(p / "metadata.json")["bank"]) for p in paths]
    main = [unit(pp[0][k].mean(1)) for k in ["image", "title"]]
    ensemble = [unit(np.concatenate([p[k] for p in pp], axis=1).mean(1)) for k in ["image", "title"]]
    x, a = paired_space(tr["v"], tr["t"], *main)
    q, _ = paired_space(dv["v"], dv["t"], *main)
    _, ea = paired_space(tr["v"], tr["t"], *ensemble)
    xs = x @ ea.T
    qs = q @ ea.T
    records = []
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
                reference_ids=tr["ids"],
                reference_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                mixture="0.75 softmax(main raw-teacher proxy cosine/.04)+0.25 normalized ensemble transport-graph scores",
                class_prior=[1 / 6] * 6,
                true_labels_used_for_fit=False,
                test_opened=False,
                scope="Follow-up after exploratory dev, five90%reference pools; not independent unseen evaluation.",
            ),
        )

        def record(key, z, kind, seed=None):
            arrays[key] = z
            records.append(
                dict(key=key, kind=kind, seed=seed, task="6way", metrics=metrics(dv["labels"], z.argmax(1)))
            )
            print(key, round(records[-1]["metrics"]["macro_f1"] * 100, 3), flush=True)

        for seed in [11, 23, 37, 53, 71]:
            ix = np.sort(np.random.default_rng(seed).permutation(len(x))[: int(0.9 * len(x))])
            subsets[str(seed)] = [tr["ids"][i] for i in ix]
            prior = fit_score_prior(xs[ix], np.ones(6) / 6, 0.03)
            affinities = softmax(xs[ix] / 0.03 + prior["bias"], axis=1)
            g = fit_graph(x[ix], ea, k=5, gamma=5.0, alpha=0.3, class_affinities=affinities)
            proxy = fit_proxy(x[ix], a, softmax(x[ix] @ a.T / 0.01, axis=1), steps=200)
            gp = predict_graph(g, q, class_affinities=softmax(qs / 0.03 + prior["bias"], axis=1))
            gp /= gp.sum(1, keepdims=True)
            scores = 0.75 * softmax(q @ proxy["anchors"].T / 0.04, axis=1) + 0.25 * gp
            key = f"mixture_pool90_seed{seed}"
            record(key, scores, "reference_subset", seed)
            np.savez_compressed(out / "states" / f"proxy_{seed}.npz", **proxy)
            np.savez_compressed(out / "states" / f"graph_{seed}.npz", **pack_graph(g))
            np.savez_compressed(out / "states" / f"prior_{seed}.npz", **prior)
            order = np.random.default_rng(seed).permutation(len(q))
            replay = predict_graph(
                g, q[order], class_affinities=softmax(qs[order] / 0.03 + prior["bias"], axis=1)
            )
            replay /= replay.sum(1, keepdims=True)
            expected = 0.75 * softmax(q[order] @ proxy["anchors"].T / 0.04, axis=1) + 0.25 * replay
            np.testing.assert_allclose(scores[order], expected, atol=1e-10)
        with np.load(source / "scores.npz") as old:
            full = 0.75 * softmax(old["6way_main_proxy_raw"] / 0.04, axis=1) + 0.25 * (
                old["6way_ensemble_graph_transport"]
                / old["6way_ensemble_graph_transport"].sum(1, keepdims=True)
            )
            record("full_reference_mixture", full, "full_reference")
            baseline = old["6way_main_baseline"]
            arrays["baseline"] = baseline
            rows = [r for r in records if r["kind"] == "reference_subset"]
            base = metrics(dv["labels"], baseline.argmax(1))
            report = dict(
                mean=float(np.mean([r["metrics"]["macro_f1"] for r in rows])),
                std=float(np.std([r["metrics"]["macro_f1"] for r in rows], ddof=1)),
                full=metrics(dv["labels"], full.argmax(1)),
                baseline=base,
                pool_seed_wins=sum(r["metrics"]["macro_f1"] > base["macro_f1"] for r in rows),
                minimum_recall_deltas=[
                    float((np.array(r["metrics"]["recall"]) - base["recall"]).min()) for r in rows
                ],
            )
            # Binary probability mixtures are exploratory controls, not a selected main recipe.
            for w in [0.25, 0.5, 0.75]:
                g = old["2way_style_graph_raw"]
                g = g / g.sum(1, keepdims=True)
                z = (1 - w) * softmax(100 * old["2way_main_baseline"], axis=1) + w * g
                key = f"binary_style_graph_mix{w}"
                arrays[key] = z
                records.append(
                    dict(
                        key=key,
                        task="2way",
                        kind="binary_mixture_control",
                        metrics=binary_metrics((dv["labels"] > 0).astype(int), z.argmax(1)),
                    )
                )
        write_json(out / "summary.json", report)
        write_json(out / "runs.json", records)
        write_json(out / "subsets.json", subsets)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
