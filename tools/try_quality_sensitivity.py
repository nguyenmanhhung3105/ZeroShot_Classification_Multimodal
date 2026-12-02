"""Quality subset sensitivity and optional support-removal controls; no cohort mutation."""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes

SOURCE = Path("results/backbone_comparison/openai_clip_l14/dev_n1497/openai_clip_trial_v1")
REVIEW = Path("artifacts/fakeddit_v3/manual_audits/image_quality_expanded_review_v1")
GALLERY = Path("artifacts/fakeddit_v3/image_review/v2")


def subset_metrics(y, z, mask):
    y, z, mask = np.asarray(y), np.asarray(z), np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != (len(y),) or z.ndim != 2 or len(z) != len(y) or not mask.any():
        raise ValueError("Nonempty aligned boolean evaluation subset required")
    return (binary_metrics if z.shape[1] == 2 else metrics)(y[mask], z[mask].argmax(1))


def matched_removal(ids, y, bad, seed):
    """Remove known IDs or equal numbers per source class; never refill or replace."""
    y = np.asarray(y)
    if len(ids) != len(y) or len(set(ids)) != len(ids):
        raise ValueError("Unique aligned support required")
    selected = [i for i in ids if i in bad]
    lookup = dict(zip(ids, y, strict=True))
    counts = Counter(int(lookup[i]) for i in selected)
    control = []
    for cls, count in sorted(counts.items()):
        pool = [i for i in ids if lookup[i] == cls and i not in bad]
        if len(pool) < count:
            raise ValueError("Insufficient matched-size control; no fallback")
        control.extend(sorted(pool, key=lambda i: digest(["quality-size-control-v1", seed, i]))[:count])
    return selected, control


def summarize(rows):
    output = []
    identities = sorted({(r["backbone"], r["regime"], r["task"], r["training"], r["subset"]) for r in rows})
    for identity in identities:
        matched = [
            r for r in rows if (r["backbone"], r["regime"], r["task"], r["training"], r["subset"]) == identity
        ]
        item = dict(zip(["backbone", "regime", "task", "training", "subset"], identity, strict=True))
        item.update(n=matched[0]["n"], runs=len(matched), seeds=[r["seed"] for r in matched])
        for metric in ["macro_f1", "accuracy", "balanced_accuracy"]:
            values = [r["metrics"][metric] for r in matched]
            item[metric + "_mean"] = float(np.mean(values))
            item[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        item["recall_mean"] = np.mean([r["metrics"]["recall"] for r in matched], axis=0).tolist()
        output.append(item)
    return output


def execute(output, *, support_ablation=False):
    for source in [SOURCE, REVIEW, GALLERY]:
        verify_files(source)
    sourceplan = read_json(SOURCE / "plan.json")
    truth = read_json(SOURCE / "truth.json")
    spec = read_json(REVIEW / "subsets.json")
    gallery = read_json(GALLERY / "records.json")
    ids = sourceplan["dev_ids"]
    y6 = np.asarray(truth["dev_labels"])
    if (
        sourceplan["test_opened"] is not False
        or truth["ids"][: len(ids)] != ids
        or read_json(GALLERY / "plan.json")["cohort"] != sourceplan["cohort"]
        or not set(spec["strict_reviewed_ids"]) <= set(spec["broad_policy_sensitive_ids"])
        or not set(spec["broad_policy_sensitive_ids"]) <= {r["id"] for r in gallery}
    ):
        raise ValueError("Locked dev-only query order required")
    removals = dict(
        full=[],
        strict_reviewed=spec["strict_reviewed_ids"],
        broad_policy_control=spec["broad_policy_sensitive_ids"],
        all_machine_flags_control=[r["id"] for r in gallery if r["flags"]],
    )
    masks = {name: np.array([key not in removed for key in ids]) for name, removed in removals.items()}
    records, saved, training = [], {}, {}
    with exclusive_output(output) as out:
        (out / "models").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="image-quality-sensitivity-v1",
                cohort=sourceplan["cohort"],
                ids=ids,
                support=sourceplan["support"],
                seeds=sourceplan["config"]["seeds"],
                removals=removals,
                review_hash=file_hash(REVIEW / "checksums.json"),
                source_hash=file_hash(SOURCE / "checksums.json"),
                script_hash=file_hash(Path(__file__)),
                support_ablation=support_ablation,
                test_opened=False,
                dataset_changed=False,
                refill=False,
                new_encodings=0,
                interpretation="Subset F1 changes evaluation population, NOT accuracy on identical samples. Support ablations preserve source split, declare reduced counts and compare matched per-class size controls.",
            ),
        )
        write_json(
            out / "truth.json",
            dict(ids=ids, labels_6way=y6.tolist(), labels_2way=(y6 > 0).astype(int).tolist()),
        )
        write_json(
            out / "subset_identity.json",
            {
                name: dict(
                    n=int(mask.sum()),
                    removed_dev_ids=[key for key, keep in zip(ids, mask, strict=True) if not keep],
                    source_label_counts=np.bincount(y6[mask], minlength=6).tolist(),
                )
                for name, mask in masks.items()
            },
        )

        def record(z, backbone, regime, task, seed, method, key):
            y = y6 if task == "6way" else (y6 > 0).astype(int)
            saved[key] = z
            for name, mask in masks.items():
                records.append(
                    dict(
                        key=key,
                        backbone=backbone,
                        regime=regime,
                        task=task,
                        seed=seed,
                        training=method,
                        subset=name,
                        n=int(mask.sum()),
                        metrics=subset_metrics(y, z, mask),
                    )
                )

        with np.load(SOURCE / "scores.npz", allow_pickle=False) as old:
            for backbone in ["metaclip2", "openai_clip_l14"]:
                for task in ["2way", "6way"]:
                    c = 1 if task == "2way" else 100
                    key = f"{backbone}_zero_{task}_weighted_vt"
                    record(old[key], backbone, "zero_shot", task, None, "original", key)
                    for seed in sourceplan["config"]["seeds"]:
                        key = f"{backbone}_few_{task}_semantic_covariance_C{c}_seed{seed}"
                        record(old[key], backbone, "few_shot", task, seed, "original", key)
            if support_ablation:
                ref = read_json(sourceplan["config"]["reference_config"])
                study = Path(ref["study"])
                train = feature_block(ref["dataset"], study / "train_cache", "train")
                dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
                if (
                    dev["ids"] != ids
                    or train["fingerprint"] != sourceplan["train_fingerprint"]
                    or dev["fingerprint"] != sourceplan["dev_fingerprint"]
                    or set(train["group_ids"]) & set(dev["group_ids"])
                ):
                    raise ValueError("Frozen train/dev identity changed")
                proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
                if digest(proto["metadata"]["identity"]["encoder"]) != train["backbone"]:
                    raise ValueError("Prototype encoder mismatch")
                anchors = [unit(proto[k].mean(1)) for k in ["image", "title"]]
                lookup = {key: i for i, key in enumerate(train["ids"])}
                features = probe_features(dev["v"], dev["t"], "vtr_raw")
                for task in ["2way", "6way"]:
                    c = 1 if task == "2way" else 100
                    ai, at = anchors if task == "6way" else [group_anchors(x) for x in anchors]
                    for seed in sourceplan["config"]["seeds"]:
                        original_ids = sourceplan["support"][task][str(seed)]
                        baseline_key = f"metaclip2_few_{task}_semantic_covariance_C{c}_seed{seed}"
                        full_ix = [lookup[key] for key in original_ids]
                        # Match controls by six-way source class, even for binary, to preserve subtype composition.
                        removals_plan = {}
                        for policy in ["strict_reviewed", "broad_policy_control"]:
                            bad, control = matched_removal(
                                original_ids, train["labels"][full_ix], set(removals[policy]), seed
                            )
                            removals_plan[policy] = bad
                            removals_plan[policy + "_size_control"] = control
                        models = {}
                        for mode, removed in [("original_refit", [])] + list(removals_plan.items()):
                            kept = [key for key in original_ids if key not in removed]
                            key = f"fit_{task}_{seed}_{mode}"
                            signature = tuple(kept)
                            started = time.perf_counter()
                            if signature in models:
                                model, z = models[signature]
                                seconds = 0.0
                                reused = True
                            else:
                                ix = [lookup[k] for k in kept]
                                y = (
                                    train["labels"][ix]
                                    if task == "6way"
                                    else (train["labels"][ix] > 0).astype(int)
                                )
                                if len(np.unique(y)) != len(ai):
                                    raise ValueError("Ablation removed an entire class")
                                model = fit_semantic_covariance(train["v"][ix], train["t"][ix], y, c, ai, at)
                                z = predict_affine(model, features)
                                seconds = time.perf_counter() - started
                                reused = False
                                models[signature] = (model, z)
                            if mode == "original_refit":
                                np.testing.assert_array_equal(z.argmax(1), old[baseline_key].argmax(1))
                                np.testing.assert_allclose(z, old[baseline_key], atol=5e-4)
                            np.savez_compressed(out / "models" / (key + ".npz"), **model)
                            with np.load(out / "models" / (key + ".npz"), allow_pickle=False) as m:
                                np.testing.assert_array_equal(predict_affine(m, features), z)
                            training[key] = dict(
                                task=task,
                                seed=seed,
                                mode=mode,
                                support_ids=kept,
                                removed_ids=removed,
                                counts_by_source_class=np.bincount(
                                    train["labels"][[lookup[k] for k in kept]], minlength=6
                                ).tolist(),
                                fit_seconds=seconds,
                                reused_identical_support_fit=reused,
                            )
                            record(z, "metaclip2", "few_shot", task, seed, mode, key)
                        print("Quality support ablation completed", task, seed, flush=True)
        write_json(out / "runs.json", records)
        write_json(out / "summary.json", summarize(records))
        write_json(out / "training.json", training)
        np.savez_compressed(out / "scores.npz", **saved)
        np.savez_compressed(out / "masks.npz", **masks)
        with np.load(out / "scores.npz", allow_pickle=False) as z:
            for r in records:
                y = y6 if r["task"] == "6way" else (y6 > 0).astype(int)
                if subset_metrics(y, z[r["key"]], masks[r["subset"]]) != r["metrics"]:
                    raise ValueError("Metric replay failed")
        write_json(
            out / "verification.json",
            dict(
                metric_replays=len(records),
                head_records=len(training),
                actual_fits=sum(not x["reused_identical_support_fit"] for x in training.values()),
                test_opened=False,
                dataset_changed=False,
                method_promoted=False,
                artifact_bytes_before_checksums=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
            ),
        )
        seal_files(out)
    return dict(
        records=len(records), support_head_records=len(training), test_opened=False, dataset_changed=False
    )


def review(output):
    """Replay every subset/metric and fitted affine head without training."""
    output = Path(output)
    verify_files(output)
    verify_files(SOURCE)
    plan = read_json(output / "plan.json")
    if file_hash(SOURCE / "checksums.json") != plan["source_hash"] or plan["test_opened"] is not False:
        raise ValueError("Source identity or test contract changed")
    original = read_json(SOURCE / "plan.json")
    truth = read_json(output / "truth.json")
    if truth["ids"] != plan["ids"] or plan["ids"] != original["dev_ids"]:
        raise ValueError("Query order mismatch")
    masks = {
        name: np.array([key not in excluded for key in plan["ids"]])
        for name, excluded in plan["removals"].items()
    }
    runs = read_json(output / "runs.json")
    training = read_json(output / "training.json")
    dev = None
    if training:
        ref = read_json(original["config"]["reference_config"])
        dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
        if dev["ids"] != plan["ids"] or dev["fingerprint"] != original["dev_fingerprint"]:
            raise ValueError("Feature cache changed")
        np.testing.assert_array_equal(dev["labels"], truth["labels_6way"])
    with (
        np.load(output / "scores.npz", allow_pickle=False) as scores,
        np.load(output / "masks.npz", allow_pickle=False) as stored_masks,
    ):
        for name, mask in masks.items():
            np.testing.assert_array_equal(mask, stored_masks[name])
        for r in runs:
            y = np.asarray(truth["labels_" + r["task"]])
            if subset_metrics(y, scores[r["key"]], masks[r["subset"]]) != r["metrics"]:
                raise ValueError("Subset metric replay mismatch")
        for key, audit in training.items():
            support = original["support"][audit["task"]][str(audit["seed"])]
            if [i for i in support if i not in audit["removed_ids"]] != audit["support_ids"]:
                raise ValueError("Support removal or order mismatch")
            with np.load(output / "models" / (key + ".npz"), allow_pickle=False) as model:
                np.testing.assert_array_equal(
                    predict_affine(model, probe_features(dev["v"], dev["t"], "vtr_raw")), scores[key]
                )
    if summarize(runs) != read_json(output / "summary.json"):
        raise ValueError("Summary mismatch")
    return dict(
        status="passed", metric_replays=len(runs), head_replays=len(training), test_opened=False, new_fits=0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--support-ablation", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(
            review(args.output)
            if args.review
            else execute(args.output, support_ablation=args.support_ablation)
        )
