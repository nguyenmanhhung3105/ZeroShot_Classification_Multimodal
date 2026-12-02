"""Replay relation trials, exact token-head coefficients, and paired dev comparisons."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.token_features import load_token_cache
from fakeddit_v3.token_heads import local_summary, token_contributions, token_design


def replay_metrics(source):
    verify_files(source)
    truth = read_json(source / "truth.json")
    records = read_json(source / "runs.json")
    with np.load(source / "scores.npz", allow_pickle=False) as scores:
        for row in records:
            task = row["task"]
            y = truth["labels_" + task]
            metric = metrics if task == "6way" else binary_metrics
            observed = metric(y, scores[row["key"]].argmax(1))
            if observed != row["metrics"]:
                raise ValueError("Stored metrics do not replay: " + row["key"])
    return records


def execute(config, token_source, output):
    cfg = read_json(config)
    token_source = Path(token_source)
    sources = [
        Path("results/few_shot/learned_relation/dev_n1497/relation_learning_v1"),
        Path("results/zero_shot/relation_graph/dev_n1497/relation_learning_v1"),
        token_source,
    ]
    records = [replay_metrics(p) for p in sources]
    cache = load_token_cache(cfg["cache"])
    n = len(read_json(token_source / "truth.json")["ids"])
    if cache["ids"][:n] != read_json(token_source / "truth.json")["ids"]:
        raise ValueError("Replay query order mismatch")
    summary = local_summary(cache["image_tokens"][:n], cache["text_tokens"][:n], cache["text_mask"][:n])
    model_replays = 0
    branch_error = 0.0
    with (
        np.load(token_source / "scores.npz", allow_pickle=False) as scores,
        np.load(token_source / "branch_contributions.npz", allow_pickle=False) as branches,
    ):
        for method in cfg["few_methods"]:
            x = token_design(cache["v"][:n], cache["t"][:n], summary, method)
            for row in records[-1]:
                if row["phase"] != "few" or row["method"] != method:
                    continue
                key = row["key"]
                with np.load(token_source / "heads" / (key + ".npz"), allow_pickle=False) as head:
                    z = predict_affine(head, x)
                    np.testing.assert_allclose(z, scores[key], atol=1e-10)
                    computed = token_contributions(head, x, cache["v"].shape[1])
                    np.testing.assert_allclose(computed, branches[key], atol=1e-10)
                branch_error = max(branch_error, float(np.abs(branches[key].sum(1) - z).max()))
                model_replays += 1
        zero_deltas = {}
        for task in cfg["tasks"]:
            zero_deltas[task] = int(
                np.sum(scores[f"zero_{task}_native"].argmax(1) != scores["legacy_zero_" + task].argmax(1))
            )
    comparisons = []
    for task in cfg["tasks"]:
        for method in cfg["few_methods"]:
            chosen = [
                r for r in records[-1] if r["phase"] == "few" and r["task"] == task and r["method"] == method
            ]
            base_method = "legacy_global" if method == "global" else "global"
            base = [
                r
                for r in records[-1]
                if r["phase"] == "few" and r["task"] == task and r["method"] == base_method
            ]
            a = {r["seed"]: r for r in chosen}
            b = {r["seed"]: r for r in base}
            delta = np.array(
                [a[s]["metrics"]["macro_f1"] - b[s]["metrics"]["macro_f1"] for s in cfg["seeds"]]
            )
            recall = np.mean(
                [np.asarray(a[s]["metrics"]["recall"]) - b[s]["metrics"]["recall"] for s in cfg["seeds"]],
                axis=0,
            )
            comparisons.append(
                dict(
                    task=task,
                    method=method,
                    baseline=base_method,
                    mean_gain=float(delta.mean()),
                    seed_gains=delta.tolist(),
                    seed_wins=int((delta > 0).sum()),
                    recall_delta=recall.tolist(),
                    passes_dev_screen=bool(
                        delta.mean() >= 0.01 and (delta > 0).all() and recall.min() >= -0.03
                    ),
                )
            )
    with exclusive_output(output) as out:
        write_json(
            out / "audit.json",
            dict(
                sources={str(p): len(r) for p, r in zip(sources, records, strict=True)},
                metrics_replayed=sum(map(len, records)),
                exact_token_heads_replayed=model_replays,
                branch_logit_sum_max_error=branch_error,
                zero_cache_rebuild_prediction_changes=zero_deltas,
                comparisons=comparisons,
                cache_fingerprint=cache["fingerprint"],
                reference_drift=cache["metadata"]["reference_drift"],
                test_opened=False,
                independent_validation=False,
                new_candidate_promoted=False,
                code_sha256=file_hash(Path(__file__)),
                limitations=[
                    "Dev has been repeatedly inspected; this is not independent test evidence.",
                    "Metrics replay and branch additivity do not validate semantic explanations.",
                    "Legacy cache discrepancy has not been attributed to a historical generation step.",
                ],
            ),
        )
        seal_files(out)
    print("Replayed", sum(map(len, records)), "metric records and", model_replays, "token heads", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/token_heads_v1.json")
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.tokens, args.output)
