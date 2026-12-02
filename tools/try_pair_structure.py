"""Test two new pair mechanisms with frozen features and separate two/six-way supports."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.ambiguity import ambiguity_report
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.pair_structure import fit_pair_head, predict_pair_head, subtype_scores
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes, predict


def execute(config_path, output):
    config = read_json(config_path)
    if config["test_enabled"] is not False or config["tasks"] != ["2way", "6way"]:
        raise ValueError("Independent two/six-way dev-only study required")
    reference = read_json(config["reference_config"])
    if config["seeds"] != reference["seeds"]:
        raise ValueError("Locked seeds required")
    study = Path(reference["study"])
    train = feature_block(reference["dataset"], study / "train_cache", "train")
    dev = feature_block(reference["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Dataset/cache/group identity mismatch")
    six, two = Path(config["six_source"]), Path(config["two_source"])
    for path in (six, two):
        verify_files(path)
    frozen = read_json(six / "frozen_candidate.json")
    identity = read_json(two / "identity.json")
    if (
        frozen["cohort"] != train["cohort"]
        or identity["cohort"] != train["cohort"]
        or identity["query_ids"] != dev["ids"]
        or read_json(six / "query_ids.json")["dev_model"] != dev["ids"]
        or identity["train_fingerprint"] != train["fingerprint"]
        or identity["dev_fingerprint"] != dev["fingerprint"]
    ):
        raise ValueError("Reference samples changed")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    anchors = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    supports = {"6way": frozen["support"], "2way": identity["task2_support"]}
    lookup = {key: i for i, key in enumerate(train["ids"])}
    old_two = read_json(two / "comparison.json")["task2"]["selected"]
    old_two_runs = {r["seed"]: r for r in read_json(two / "runs.json") if r["key"] in old_two["keys"]}
    records, zero, all_scores, comparison = [], {}, {}, {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=supports,
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_backbone_encodings=0,
                additional_classifier_labels=0,
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path(config_path),
                        Path("src/fakeddit_v3/pair_structure.py"),
                        Path("src/fakeddit_v3/block_heads.py"),
                    ]
                },
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=binary_labels(dev["labels"]).tolist(),
            ),
        )
        for task in config["tasks"]:
            metric = binary_metrics if task == "2way" else metrics
            truth = binary_labels(dev["labels"]) if task == "2way" else dev["labels"]
            image, title = [group_anchors(a) for a in anchors] if task == "2way" else anchors
            for method in config["zero_methods"]:
                z = subtype_scores(
                    dev["v"],
                    dev["t"],
                    proto["image"],
                    proto["title"],
                    method=method,
                    task=task,
                    beta=config["zero_beta"],
                    image_weight=config["zero_image_weight"],
                )
                key = f"zero_{task}_{method}"
                all_scores[key] = z
                zero[key] = metric(truth, z.argmax(1))
            if task == "6way":
                z = predict(dev["v"], dev["t"], proto, "weighted_vt")["scores"]
                all_scores["zero_6way_baseline"] = z
                zero["zero_6way_baseline"] = metric(truth, z.argmax(1))
            configurations = [("raw", old_two["C"] if task == "2way" else 100)]
            configurations += [(m, c) for m in config["feature_maps"] for c in config["C_by_task"][task]]
            baseline = {}
            for method, c in configurations:
                for seed in config["seeds"]:
                    ix = [lookup[k] for k in supports[task][str(seed)]]
                    y = binary_labels(train["labels"][ix]) if task == "2way" else train["labels"][ix]
                    start = time.perf_counter()
                    model = fit_pair_head(
                        train["v"][ix],
                        train["t"][ix],
                        y,
                        c,
                        image,
                        title,
                        method=method,
                        seed=config["rotation_seed"],
                    )
                    elapsed = time.perf_counter() - start
                    key = f"{task}_{method}_C{c}_seed{seed}"
                    z = predict_pair_head(model, dev["v"], dev["t"])["logits"]
                    np.savez_compressed(out / "heads" / (key + ".npz"), **model)
                    with np.load(out / "heads" / (key + ".npz"), allow_pickle=False) as loaded:
                        np.testing.assert_allclose(
                            predict_pair_head(loaded, dev["v"], dev["t"])["logits"], z, atol=1e-10
                        )
                    if method == "raw":
                        if task == "6way":
                            with np.load(six / "scores.npz", allow_pickle=False) as saved:
                                np.testing.assert_allclose(z, saved[f"dev_model_{seed}"], atol=5e-4)
                                np.testing.assert_array_equal(
                                    z.argmax(1), saved[f"dev_model_{seed}"].argmax(1)
                                )
                        else:
                            with np.load(two / "scores.npz", allow_pickle=False) as saved:
                                np.testing.assert_allclose(z, saved[old_two_runs[seed]["key"]], atol=1e-9)
                        baseline[seed] = metric(truth, z.argmax(1))
                    all_scores[key] = z
                    record = dict(
                        key=key,
                        task=task,
                        method=method,
                        C=c,
                        seed=seed,
                        metrics=metric(truth, z.argmax(1)),
                        fit_seconds=elapsed,
                        effective_parameters=int(model["weight"].size + model["bias"].size),
                        artifact_bytes=(out / "heads" / (key + ".npz")).stat().st_size,
                    )
                    if task == "6way":
                        record["ambiguity"] = ambiguity_report(z, truth)
                    records.append(record)
            summaries = []
            for method, c in configurations[1:]:
                group = [r for r in records if (r["task"], r["method"], r["C"]) == (task, method, c)]
                values = [r["metrics"]["macro_f1"] for r in group]
                delta = [r["metrics"]["macro_f1"] - baseline[r["seed"]]["macro_f1"] for r in group]
                drop = np.mean([baseline[r["seed"]]["recall"] for r in group], 0) - np.mean(
                    [r["metrics"]["recall"] for r in group], 0
                )
                passed = (
                    method != "unimodal_square_control"
                    and np.mean(delta) >= config["minimum_mean_gain"]
                    and sum(d > 0 for d in delta) >= config["required_seed_wins"]
                    and drop.max() <= config["maximum_recall_drop"]
                )
                summaries.append(
                    dict(
                        method=method,
                        C=c,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)),
                        seed_deltas=delta,
                        recall_drop=drop.tolist(),
                        keys=[r["key"] for r in group],
                        dev_screen_passed=bool(passed),
                    )
                )
            eligible = [r for r in summaries if r["dev_screen_passed"]]
            comparison[task] = dict(
                all_configurations=summaries,
                best_mean=max(summaries, key=lambda r: r["mean"]),
                admissible=max(eligible, key=lambda r: r["mean"]) if eligible else None,
            )
            print(task, "best", comparison[task]["best_mean"], "admissible", bool(eligible), flush=True)
        write_json(out / "runs.json", records)
        write_json(out / "zero_metrics.json", zero)
        write_json(
            out / "comparison.json", dict(tasks=comparison, test_opened=False, independent_superiority=False)
        )
        np.savez_compressed(out / "scores.npz", **all_scores)
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/pair_structure_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output)
