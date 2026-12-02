"""Bounded train-only graph reference on existing image/title feature caches."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import load_cache, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, predict_graph
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(config_path, output):
    cfg = read_json(config_path)
    cross = read_json(cfg["cross_config"])
    native = read_json(cross["reference_config"])
    ref = read_json(native["reference_config"])
    if cfg["test_enabled"] is not False or (cfg["k"], cfg["gamma"], cfg["alpha"]) != (5, 5.0, 0.3):
        raise ValueError("Fixed dev-only reference required")
    study = Path(ref["study"])
    encoded = Path(cross["encoded"])
    full = Path(cfg["full_train"])
    for path in [encoded, full]:
        verify_files(path)
    opened = load_cache(encoded / "cache", read_json(encoded / "runtime.json")["cache_fingerprint"])
    complete = load_cache(full, read_json(full / "metadata.json")["fingerprint"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    n = len(dev["ids"])
    if (
        complete["ids"] != train["ids"]
        or opened["ids"][:n] != dev["ids"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Graph train/query identity mismatch")
    sources = {
        "meta": (train["v"], train["t"], dev["v"], dev["t"], study),
        "openai": (complete["v"], complete["t"], opened["v"][:n], opened["t"][:n], encoded),
    }
    runs, scores = [], {}
    with exclusive_output(output) as out:
        (out / "graphs").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                train_ids=train["ids"],
                dev_ids=dev["ids"],
                cohort=train["cohort"],
                test_opened=False,
                train_labels_used=False,
                query_used_for_fit=False,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=(dev["labels"] > 0).astype(int).tolist(),
            ),
        )
        for name, (tv, tt, v, t, proto_source) in sources.items():
            p = load_prototypes(proto_source / "prototypes", read_json(proto_source / "bank.json"))
            anchor = [unit(p[k].mean(1)) for k in ["image", "title"]]
            for task in ["2way", "6way"]:
                anchors = list(map(group_anchors, anchor)) if task == "2way" else anchor
                metric = binary_metrics if task == "2way" else metrics
                y = (dev["labels"] > 0).astype(int) if task == "2way" else dev["labels"]
                for representation in cfg["representations"]:
                    if representation == "image":
                        x, q, a = tv, v, anchors[0]
                    else:
                        x = np.concatenate([np.sqrt(0.75) * tv, np.sqrt(0.25) * tt], 1)
                        q = np.concatenate([np.sqrt(0.75) * v, np.sqrt(0.25) * t], 1)
                        a = np.concatenate([np.sqrt(0.75) * anchors[0], np.sqrt(0.25) * anchors[1]], 1)
                    start = time.perf_counter()
                    model = fit_graph(x, a, k=cfg["k"], gamma=cfg["gamma"], alpha=cfg["alpha"])
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    z = predict_graph(model, q)
                    inference = time.perf_counter() - start
                    key = f"{name}_{task}_{representation}"
                    np.savez_compressed(out / "graphs" / (key + ".npz"), **model)
                    with np.load(out / "graphs" / (key + ".npz"), allow_pickle=False) as saved:
                        np.testing.assert_array_equal(predict_graph(saved, q), z)
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            backbone=name,
                            task=task,
                            representation=representation,
                            metrics=metric(y, z.argmax(1)),
                            fit_seconds=fit_seconds,
                            inference_seconds=inference,
                            residual=float(model["residual"]),
                            iterations=int(model["iterations"]),
                        )
                    )
                    print(key, "F1", runs[-1]["metrics"]["macro_f1"], flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", runs)
        seal_files(out)


def confirm(source, output):
    source = Path(source)
    verify_files(source)
    parent = read_json(source / "plan.json")
    cfg = parent["config"]
    cross = read_json(cfg["cross_config"])
    native = read_json(cross["reference_config"])
    ref = read_json(native["reference_config"])
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["ids"] != parent["train_ids"]
        or dev["ids"] != parent["dev_ids"]
        or parent["test_opened"] is not False
    ):
        raise ValueError("Confirmation source identities changed")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    anchors = np.concatenate([np.sqrt(0.75) * ai, np.sqrt(0.25) * at], 1)
    x = np.concatenate([np.sqrt(0.75) * train["v"], np.sqrt(0.25) * train["t"]], 1)
    q = np.concatenate([np.sqrt(0.75) * dev["v"], np.sqrt(0.25) * dev["t"]], 1)
    baseline = 0.75 * (dev["v"] @ ai.T) + 0.25 * (dev["t"] @ at.T)
    y = dev["labels"]
    runs = []
    scores = {"baseline": baseline}
    subsets = {}
    with exclusive_output(output) as out:
        for seed in ref["seeds"]:
            ix = np.sort(np.random.default_rng(seed).permutation(len(x))[: int(0.9 * len(x))])
            subsets[str(seed)] = [train["ids"][i] for i in ix]
            model = fit_graph(x[ix], anchors, k=cfg["k"], gamma=cfg["gamma"], alpha=cfg["alpha"])
            z = predict_graph(model, q)
            key = f"train_pool90_seed{seed}"
            scores[key] = z
            runs.append(dict(key=key, seed=seed, metrics=metrics(y, z.argmax(1))))
        permutation = derangement(train["group_ids"], 433)
        control = np.concatenate([np.sqrt(0.75) * train["v"], np.sqrt(0.25) * train["t"][permutation]], 1)
        model = fit_graph(control, anchors, k=cfg["k"], gamma=cfg["gamma"], alpha=cfg["alpha"])
        z = predict_graph(model, q)
        scores["shuffled_train_titles_control"] = z
        runs.append(dict(key="shuffled_train_titles_control", metrics=metrics(y, z.argmax(1))))
        with np.load(source / "scores.npz", allow_pickle=False) as full:
            scores["full_train_candidate"] = full["meta_6way_paired_vt"]
        full_metrics = metrics(y, scores["full_train_candidate"].argmax(1))
        base_metrics = metrics(y, baseline.argmax(1))
        with np.load(source / "graphs/meta_6way_paired_vt.npz", allow_pickle=False) as original:
            np.testing.assert_array_equal(predict_graph(original, q), scores["full_train_candidate"])
        gains = [r["metrics"]["macro_f1"] - base_metrics["macro_f1"] for r in runs[:-1]]
        write_json(
            out / "review.json",
            dict(
                source=str(source),
                full_train_metrics=full_metrics,
                baseline_metrics=base_metrics,
                stability_mean_macro_f1=float(np.mean([r["metrics"]["macro_f1"] for r in runs[:-1]])),
                stability_std_macro_f1=float(np.std([r["metrics"]["macro_f1"] for r in runs[:-1]], ddof=1)),
                pool_seed_gains=gains,
                all_pool_seeds_improve=all(g > 0 for g in gains),
                full_train_recall_delta=(
                    np.asarray(full_metrics["recall"]) - base_metrics["recall"]
                ).tolist(),
                shuffled_control_metrics=runs[-1]["metrics"],
                test_opened=False,
                train_labels_used=False,
                independent_validation=False,
                note="Post-screening stability audit on the same exposed dev IDs; five train-pool subsets are not five independent test sets. No Fakeddit labels assigned to shuffled pairs.",
            ),
        )
        write_json(
            out / "plan.json",
            dict(
                train_pool_fraction=0.9,
                seeds=ref["seeds"],
                subsets=subsets,
                train_title_permutation=permutation.tolist(),
                selected_candidate="meta_6way_paired_vt",
                source_plan_sha256=file_hash(source / "plan.json"),
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        write_json(out / "truth.json", dict(ids=dev["ids"], labels_6way=y.tolist()))
        write_json(out / "runs.json", runs)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
    print(
        "Graph stability pool gains",
        gains,
        "shuffled control F1",
        runs[-1]["metrics"]["macro_f1"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/graph_reference_v1.json")
    p.add_argument("--output", required=True)
    p.add_argument("--confirm-source")
    a = p.parse_args()
    with threadpool_limits(limits=4):
        if a.confirm_source:
            confirm(a.confirm_source, a.output)
        else:
            execute(a.config, a.output)
