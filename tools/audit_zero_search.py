"""Independent replay and robustness audit for the new zero-label pipeline families."""

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.graph_reference import restore_graph
from fakeddit_v3.legacy_fusion import paired_space, stata
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_proxy_graph
from fakeddit_v3.zeroshot import load_prototypes


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    base = root / "zero_pipeline_search_v1"
    sources = [
        "zero_pipeline_search_v1",
        "zero_pipeline_followup_v1",
        "zero_geometry_v1",
        "zero_mixture_confirmation_v1",
        "zero_expanded_v1",
    ]
    metric_count = 0
    for name in sources:
        p = root / name
        verify_files(p)
        truth = read_json(p / "truth.json")
        with np.load(p / "scores.npz") as scores:
            for r in read_json(p / "runs.json"):
                y = np.array(truth["labels2" if r["task"] == "2way" else "labels6"])
                pred = scores[r["key"]].argmax(1)
                expected = r["metrics"]
                for k, v in dict(
                    macro_f1=f1_score(y, pred, average="macro"),
                    accuracy=accuracy_score(y, pred),
                    recall=recall_score(y, pred, average=None),
                    confusion=confusion_matrix(y, pred),
                ).items():
                    np.testing.assert_allclose(v, expected[k], atol=1e-12)
                metric_count += 1
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    pp = [
        load_prototypes(p, read_json(p / "metadata.json")["bank"])
        for p in [
            study / "prototypes",
            Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
            Path("artifacts/fakeddit_v3/diagnostics/observable_prompts_v1/prototypes"),
        ]
    ]
    aa = [unit(pp[0][k].mean(1)) for k in ["image", "title"]]
    x, anchors = paired_space(tr["v"], tr["t"], *aa)
    q, _ = paired_space(dv["v"], dv["t"], *aa)
    x, q, anchors = [np.asarray(a, dtype=float) for a in [x, q, anchors]]
    with np.load(base / "states/6way_ensemble_graph_transport.npz") as state:
        graph = restore_graph(state, x)
    with np.load(base / "states/6way_main_proxy_raw.npz") as state:
        proxy = dict(state)
    with np.load(base / "states/6way_ensemble_transport0.03.npz") as state:
        prior = dict(state)
    with np.load(root / "zero_mixture_confirmation_v1/scores.npz") as data:
        expected = data["full_reference_mixture"]
        baseline = data["baseline"]
    actual = predict_proxy_graph(dv["v"], dv["t"], proxy, graph, prior)["scores"]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    order = np.random.default_rng(11).permutation(len(q))
    np.testing.assert_allclose(
        predict_proxy_graph(dv["v"][order], dv["t"][order], proxy, graph, prior)["scores"],
        actual[order],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        predict_proxy_graph(dv["v"][:1], dv["t"][:1], proxy, graph, prior)["scores"], actual[:1], atol=1e-10
    )
    perm = derangement(dv["group_ids"], 433)
    swapped = predict_proxy_graph(dv["v"], dv["t"][perm], proxy, graph, prior)["scores"]
    n = 32
    v0, t0 = dv["v"][:n], dv["t"][:n]
    v1, t1 = dv["v"][perm[:n]], dv["t"][perm[:n]]

    def predict(v, t):
        return predict_proxy_graph(v, t, proxy, graph, prior)["scores"]

    delta = predict(v0, t0) - predict(v1, t0) - predict(v0, t1) + predict(v1, t1)
    delta -= delta.mean(1, keepdims=True)
    # One query batch of StatA independently recomputed from the stored grouping seed.
    batch = np.random.default_rng(11).permutation(len(q))[:75]
    p0, p1 = stata(q[batch], anchors, max_iter=10, neighbors=3)
    with np.load(base / "states/6way_main_stata_seed11.npz") as a:
        np.testing.assert_allclose(p0, a["prior"][batch], atol=1e-6)
        np.testing.assert_allclose(p1, a["posterior"][batch], atol=1e-6)
    y = dv["labels"]
    pred = actual.argmax(1)
    old = baseline.argmax(1)
    rng = np.random.default_rng(20261203)
    pools = [np.flatnonzero(y == c) for c in range(6)]

    def f1(yy, pp):
        c = np.bincount(yy * 6 + pp, minlength=36).reshape(6, 6)
        den = c.sum(0) + c.sum(1)
        return np.mean(np.divide(2 * np.diag(c), den, out=np.zeros(6), where=den > 0))

    deltas = []
    for _ in range(1000):
        ix = np.concatenate([rng.choice(a, len(a), replace=True) for a in pools])
        deltas.append(f1(y[ix], pred[ix]) - f1(y[ix], old[ix]))
    report = dict(
        metric_replays=metric_count,
        mixture_replayed=True,
        query_order_and_single_batch_invariant=True,
        stata_one_batch_replayed=True,
        source_graph_fingerprint_verified=True,
        paired_query_bootstrap=dict(
            ci95=np.quantile(deltas, [0.025, 0.975]).tolist(),
            replicates=1000,
            warning="Conditional on explored fixed model,not correction for repeated dev selection.",
        ),
        input_pair_stress=dict(
            original_f1=float(f1_score(y, pred, average="macro")),
            swapped_title_f1=float(f1_score(y, swapped.argmax(1), average="macro")),
            changed_prediction_fraction=float((pred != swapped.argmax(1)).mean()),
            class_discriminative_four_pair_norm_mean=float(np.linalg.norm(delta, axis=1).mean()),
            warning="Synthetic swapped pairs not relabeled; influence/interaction not proof of factual or semantic correctness.",
        ),
        corrected_ids=[k for k, a, b, c in zip(dv["ids"], old, pred, y, strict=True) if a != c and b == c],
        broken_ids=[k for k, a, b, c in zip(dv["ids"], old, pred, y, strict=True) if a == c and b != c],
        test_opened=False,
        main_demo_changed=False,
    )
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_pipeline_search_v1") as out:
        write_json(out / "report.json", report)
        seal_files(out)
    print("Passed", metric_count, "metric replays, mixture/order/batch/graph and StatA checks")
    print("query bootstrap", report["paired_query_bootstrap"], "pair stress", report["input_pair_stress"])


if __name__ == "__main__":
    run()
