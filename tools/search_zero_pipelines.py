"""Controlled zero-label pipeline search: prompt ensemble, score transport, proxies, graph, StatA."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph
from fakeddit_v3.legacy_fusion import apply_stata_delta, batch_stata, paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_proxy, fit_score_prior
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev")
    if (
        train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
        or len(dev["ids"]) != 2997
    ):
        raise ValueError("Frozen train/validate identity mismatch")
    # Remove training labels from the working structure before estimating any adaptation.
    train.pop("labels")
    sources = dict(
        main=study / "prototypes",
        style=Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
        observable=Path("artifacts/fakeddit_v3/diagnostics/observable_prompts_v1/prototypes"),
    )
    prompts = {}
    for name, path in sources.items():
        meta = read_json(path / "metadata.json")
        p = load_prototypes(path, meta["bank"])
        if name != "main":
            for k in [
                "checkpoint_sha256",
                "tokenizer_files",
                "model_config_sha256",
                "context_length",
                "dtype",
            ]:
                if (
                    p["metadata"]["identity"]["encoder"][k]
                    != prompts["main"]["metadata"]["identity"]["encoder"][k]
                ):
                    raise ValueError("Encoder contract mismatch")
        prompts[name] = p
    banks = {k: prompts[k] for k in ["main", "style"]}
    banks["ensemble"] = {
        k: np.concatenate([prompts[n][k] for n in ["main", "style", "observable"]], axis=1)
        for k in ["image", "title"]
    }
    records = []
    scores = {}
    states = {}
    graphs = {}
    groups = {}
    clocks = {}
    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="zero-pipeline-search-v1",
                code_sha256=file_hash(__file__),
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                train_ids=train["ids"],
                dev_ids=dev["ids"],
                bank_sources={
                    k: dict(path=str(v), sha256=file_hash(v / "prototypes.npz")) for k, v in sources.items()
                },
                no_train_labels_in_fit=True,
                test_opened=False,
                new_encodings=0,
                OT_temperatures=[0.01, 0.03, 0.1],
                proxy_steps=200,
                proxy_rate=10,
                proxy_temperature=0.04,
                proxy_hardening=0.6,
                graph=dict(k=5, gamma=5.0, alpha=0.3),
                stata=dict(batch_size=75, max_iter=10, neighbors=3, seeds=[11, 23, 37, 53, 71]),
                primary_comparisons="Fixed family configurations; no winning query labels/seed selection used for fitting.",
                regime_note="Separate reference-free baseline,inductive2999-unlabeled reference adaptation,and transductive unlabeled-query adaptation.",
                prior_note="Six-way uniform is a declared cohort-design prior,not estimated from dev labels. Binary1/6Real5/6Fake follows the same source-class assumption. Wrong-prior controls explicit.",
                method_note="Project adaptations of score transport/InMaP ideas and paired graph/StatA,not paper metric reproduction. No ground-truth support training.",
                screen=dict(minimum_macro_f1_gain=0.01, maximum_recall_drop=0.03),
            ),
        )

        def record(task, key, z, regime, family, seed=None):
            z = np.asarray(z)
            y = (dev["labels"] > 0).astype(int) if task == "2way" else dev["labels"]
            fn = binary_metrics if task == "2way" else metrics
            if z.shape != (len(y), 2 if task == "2way" else 6) or not np.isfinite(z).all():
                raise ValueError("Invalid output scores")
            scores[key] = z
            r = dict(key=key, task=task, regime=regime, family=family, seed=seed, metrics=fn(y, z.argmax(1)))
            records.append(r)
            print(key, round(r["metrics"]["macro_f1"] * 100, 3), flush=True)

        for task in ["2way", "6way"]:
            prior = np.array([1 / 6, 5 / 6]) if task == "2way" else np.ones(6) / 6
            for bank, p in banks.items():
                ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
                if task == "2way":
                    ai, at = group_anchors(ai), group_anchors(at)
                x, a = paired_space(train["v"], train["t"], ai, at)
                q, _ = paired_space(dev["v"], dev["t"], ai, at)
                x = np.asarray(x, dtype=float)
                q = np.asarray(q, dtype=float)
                a = np.asarray(a, dtype=float)
                sr = x @ a.T
                sd = q @ a.T
                prefix = f"{task}_{bank}"
                record(task, prefix + "_baseline", sd, "reference_free", "baseline")
                # Inductive fit of a marginal score correction on reference features only.
                for temp in [0.01, 0.03, 0.1]:
                    state = fit_score_prior(sr, prior, temp)
                    states[prefix + f"_transport{temp}"] = state
                    record(
                        task,
                        prefix + f"_transport{temp}",
                        sd / temp + state["bias"],
                        "inductive_unlabeled",
                        "transport",
                    )
                state = states[prefix + "_transport0.03"]
                pseudo = softmax(sr / 0.03 + state["bias"], axis=1)
                wrong_prior = np.ones(2) / 2 if task == "2way" else np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
                wrong = fit_score_prior(sr, wrong_prior, 0.03)
                states[prefix + "_wrongprior"] = wrong
                record(
                    task,
                    prefix + "_wrongprior_control",
                    sd / 0.03 + wrong["bias"],
                    "inductive_unlabeled",
                    "wrong_prior_control",
                )
                if bank == "main":
                    joint = fit_score_prior(sd, prior, 0.03)
                    states[prefix + "_query_transport"] = joint
                    record(
                        task,
                        prefix + "_query_transport",
                        sd / 0.03 + joint["bias"],
                        "transductive_unlabeled",
                        "query_transport",
                    )
                # Fit proxies using only teacher pseudo-labels; compare uncorrected teacher.
                for teacher, assignments in [("raw", softmax(sr / 0.01, axis=1)), ("transport", pseudo)]:
                    start = time.perf_counter()
                    proxy = fit_proxy(x, a, assignments, steps=200)
                    key = prefix + "_proxy_" + teacher
                    states[key] = proxy
                    clocks[key] = time.perf_counter() - start
                    ps = q @ proxy["anchors"].T
                    record(task, key, ps, "inductive_pseudo_label", "proxy")
                    record(task, key + "_blend", 0.5 * ps + 0.5 * sd, "inductive_pseudo_label", "proxy_blend")
                # Same prototype space; class affinities may be score-transport corrected.
                for edge in ["raw", "transport"]:
                    fit_aff = sr if edge == "raw" else pseudo
                    query_aff = sd if edge == "raw" else softmax(sd / 0.03 + state["bias"], axis=1)
                    start = time.perf_counter()
                    g = fit_graph(x, a, k=5, gamma=5.0, alpha=0.3, class_affinities=fit_aff)
                    key = prefix + "_graph_" + edge
                    graphs[key] = g
                    clocks[key] = time.perf_counter() - start
                    z = predict_graph(g, q, class_affinities=query_aff)
                    record(task, key, z, "inductive_unlabeled", "graph_" + edge)
                    np.savez_compressed(out / "states" / (key + ".npz"), **pack_graph(g))
                if bank == "main":
                    rx = unit(probe_features(train["v"], train["t"], "vtr_raw"))
                    rq = unit(probe_features(dev["v"], dev["t"], "vtr_raw"))
                    g = fit_graph(rx, a, k=5, gamma=5.0, alpha=0.3, class_affinities=pseudo)
                    z = predict_graph(g, rq, class_affinities=softmax(sd / 0.03 + state["bias"], axis=1))
                    record(task, prefix + "_relation_graph", z, "inductive_unlabeled", "relation_graph")
                    np.savez_compressed(out / "states" / (prefix + "_relation_graph.npz"), **pack_graph(g))
                # Legacy adaptation is explicitly query-batch dependent; every grouping seed retained.
                if bank in ["main", "ensemble"]:
                    base_graph = scores[prefix + "_graph_raw"]
                    log_graph = np.log(np.maximum(base_graph, 1e-30))
                    for seed in [11, 23, 37, 53, 71]:
                        start = time.perf_counter()
                        adapted = batch_stata(q, a, seed, batch_size=75, max_iter=10, neighbors=3)
                        key = prefix + f"_stata_seed{seed}"
                        groups[key] = adapted["groups"]
                        clocks[key] = time.perf_counter() - start
                        record(task, key, adapted["posterior"], "transductive_unlabeled", "stata", seed)
                        z = apply_stata_delta(log_graph, adapted["prior"], adapted["posterior"], 0.25)
                        record(
                            task,
                            prefix + f"_graph_stata_seed{seed}",
                            z,
                            "inductive_plus_transductive",
                            "graph_stata",
                            seed,
                        )
                        states[key] = dict(
                            prior=adapted["prior"],
                            posterior=adapted["posterior"],
                            fallback=np.asarray(adapted["fallback_rows"]),
                        )
        for k, v in states.items():
            np.savez_compressed(out / "states" / (k + ".npz"), **v)
        summaries = []
        for task in ["2way", "6way"]:
            baseline = next(r for r in records if r["key"] == task + "_main_baseline")["metrics"]
            for bank in banks:
                rows = [r for r in records if r["key"].startswith(task + "_" + bank + "_")]
                for family in sorted({r["family"] for r in rows}):
                    rr = [r for r in rows if r["family"] == family]
                    # Temperature/proxy variants are distinct configs,never averaged as seeds.
                    if family in ["stata", "graph_stata"]:
                        values = [r["metrics"]["macro_f1"] for r in rr]
                        rec = np.mean([r["metrics"]["recall"] for r in rr], axis=0)
                        summaries.append(
                            dict(
                                task=task,
                                bank=bank,
                                family=family,
                                mean=float(np.mean(values)),
                                std=float(np.std(values, ddof=1)),
                                recall=rec.tolist(),
                                keys=[r["key"] for r in rr],
                                passes_screen=bool(
                                    np.mean(values) - baseline["macro_f1"] >= 0.01
                                    and (rec - np.asarray(baseline["recall"])).min() >= -0.03
                                ),
                            )
                        )
                    else:
                        for r in rr:
                            rec = np.asarray(r["metrics"]["recall"])
                            summaries.append(
                                dict(
                                    task=task,
                                    bank=bank,
                                    family=family,
                                    key=r["key"],
                                    mean=r["metrics"]["macro_f1"],
                                    std=None,
                                    recall=rec.tolist(),
                                    passes_screen=bool(
                                        r["metrics"]["macro_f1"] - baseline["macro_f1"] >= 0.01
                                        and (rec - np.asarray(baseline["recall"])).min() >= -0.03
                                    ),
                                )
                            )
        write_json(out / "summary.json", summaries)
        write_json(out / "runs.json", records)
        write_json(out / "timings.json", clocks)
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels2=(dev["labels"] > 0).astype(int).tolist(),
                labels6=dev["labels"].tolist(),
            ),
        )
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "groups.npz", **groups)
        seal_files(out)
    print("Completed", len(records), "score records; no main promotion", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        execute(args.output)
