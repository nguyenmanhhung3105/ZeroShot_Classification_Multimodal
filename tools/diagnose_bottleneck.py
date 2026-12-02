"""Prediction-only paired diagnosis; no fitting, encoders or real test access."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    safe_path,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.evaluation import metrics


def paired_comparison(y, a, b, groups, repeats=200):
    """Resample source groups, preserving seed pairing; never pool seeds as new samples."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[1] != len(y)
        or len(groups) != len(y)
        or a.shape[2] not in {2, 6}
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or repeats < 1
    ):
        raise ValueError("Aligned finite seed x sample x class logits required")
    fn = binary_metrics if a.shape[2] == 2 else metrics
    pa, pb = a.argmax(2), b.argmax(2)
    ma = [fn(y, p) for p in pa]
    mb = [fn(y, p) for p in pb]
    gains = [v["macro_f1"] - u["macro_f1"] for u, v in zip(ma, mb, strict=True)]
    group_ix = [np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))]
    rng, boot = np.random.default_rng(20261202), []
    for _ in range(repeats):
        ix = np.concatenate([group_ix[i] for i in rng.integers(len(group_ix), size=len(group_ix))])
        boot.append(
            np.mean(
                [
                    fn(y[ix], q[ix])["macro_f1"] - fn(y[ix], p[ix])["macro_f1"]
                    for p, q in zip(pa, pb, strict=True)
                ]
            )
        )
    return dict(
        meta_macro_f1_mean=float(np.mean([m["macro_f1"] for m in ma])),
        openai_macro_f1_mean=float(np.mean([m["macro_f1"] for m in mb])),
        meta_std=float(np.std([m["macro_f1"] for m in ma], ddof=1)) if len(a) > 1 else None,
        openai_std=float(np.std([m["macro_f1"] for m in mb], ddof=1)) if len(a) > 1 else None,
        seed_gains=gains,
        mean_gain=float(np.mean(gains)),
        seed_wins=sum(x > 0 for x in gains),
        recall_delta=np.mean(
            [np.asarray(v["recall"]) - u["recall"] for u, v in zip(ma, mb, strict=True)], axis=0
        ).tolist(),
        paired_group_bootstrap_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        paired_error_counts=[
            dict(
                both_wrong=int(np.sum((p != y) & (q != y))),
                meta_wrong_openai_right=int(np.sum((p != y) & (q == y))),
                meta_right_openai_wrong=int(np.sum((p == y) & (q != y))),
                both_right=int(np.sum((p == y) & (q == y))),
            )
            for p, q in zip(pa, pb, strict=True)
        ],
    )


def error_partition(y, meta, openai, all_meta, all_openai):
    """Oracle head coverage is diagnostic only, not an attainable classifier score."""
    y = np.asarray(y)
    a, b = np.asarray(meta) == y, np.asarray(openai) == y
    x, z = np.asarray(all_meta) == y, np.asarray(all_openai) == y
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape[1] != len(y)
        or x.shape[1] != len(y)
        or z.shape[1] != len(y)
    ):
        raise ValueError("Aligned head x sample predictions required")
    masks = dict(
        primary_both_always_wrong=~a.any(0) & ~b.any(0),
        primary_meta_always_wrong_openai_sometimes_right=~a.any(0) & b.any(0),
        primary_openai_always_wrong_meta_sometimes_right=~b.any(0) & a.any(0),
        primary_both_always_correct=a.all(0) & b.all(0),
        all_fixed_heads_wrong=~x.any(0) & ~z.any(0),
        meta_primary_hard_recovered_by_other_meta_head=~a.any(0) & x.any(0),
        openai_primary_hard_recovered_by_other_openai_head=~b.any(0) & z.any(0),
    )
    return masks


def execute(source, group_source, prepared, output, repeats=200):
    source, group_source, prepared = map(Path, [source, group_source, prepared])
    for p in [source, group_source, prepared]:
        verify_files(p)
    plan, truth = read_json(source / "plan.json"), read_json(source / "truth.json")
    groups_plan = read_json(group_source / "plan.json")
    input_plan = read_json(prepared / "plan.json")
    ids, y = plan["dev_ids"], np.asarray(truth["dev_labels"])
    if (
        plan["test_opened"] is not False
        or groups_plan["test_opened"] is not False
        or input_plan["test_opened"] is not False
        or ids != groups_plan["dev_ids"]
        or ids != input_plan["dev_ids"]
        or plan["cohort"] != groups_plan["cohort"]
        or plan["cohort"] != input_plan["cohort"]
        or plan["dev_fingerprint"] != groups_plan["dev_fingerprint"]
        or len(y) != len(ids)
        or truth["ids"][: len(ids)] != ids
        or plan["support"] != input_plan["support"]
        or plan["support"] != groups_plan["support"]
    ):
        raise ValueError("Paired source IDs/support/cohort/split mismatch")
    rows = read_json(source / "runs.json")
    lookup = {r["key"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate score key")
    groups, seeds = groups_plan["dev_groups"], plan["config"]["seeds"]
    if seeds != [11, 23, 37, 53, 71] or len(set(ids)) != len(ids):
        raise ValueError("Locked five support seeds and unique IDs required")
    comparisons, partitions, sample_rows, primary = [], {}, {}, {}
    with np.load(source / "scores.npz", allow_pickle=False) as scores:
        for row in rows:
            task, key = row["task"], row["key"]
            labels = y if task == "6way" else (y > 0).astype(int)
            fn = metrics if task == "6way" else binary_metrics
            if fn(labels, scores[key].argmax(1)) != row["metrics"]:
                raise ValueError("Metric replay mismatch")
            if row["regime"] == "few_shot" and row["support_ids"] != plan["support"][task][str(row["seed"])]:
                raise ValueError("Support differs between heads")
        for task in ["2way", "6way"]:
            labels = y if task == "6way" else (y > 0).astype(int)
            c = 100 if task == "6way" else 1
            predictions = {name: [] for name in ["metaclip2", "openai_clip_l14"]}
            for regime, method in [
                ("zero_shot", "weighted_vt"),
                ("few_shot", "vt_raw"),
                ("few_shot", "vtr_raw"),
                ("few_shot", "semantic_covariance"),
            ]:
                matrices = []
                for name in predictions:
                    keys = (
                        [f"{name}_zero_{task}_{method}"]
                        if regime == "zero_shot"
                        else [f"{name}_few_{task}_{method}_C{c}_seed{s}" for s in seeds]
                    )
                    z = np.stack([scores[k] for k in keys])
                    matrices.append(z)
                    if regime == "few_shot":
                        predictions[name].extend(z.argmax(2))
                    if method == "semantic_covariance":
                        primary[task, name] = z.argmax(2)
                comparisons.append(
                    dict(
                        task=task,
                        regime=regime,
                        method=method,
                        C=None if regime == "zero_shot" else c,
                        **paired_comparison(labels, *matrices, groups, repeats),
                    )
                )
            masks = error_partition(
                labels,
                primary[task, "metaclip2"],
                primary[task, "openai_clip_l14"],
                predictions["metaclip2"],
                predictions["openai_clip_l14"],
            )
            partitions[task] = {
                k: dict(count=int(m.sum()), by_source_class=np.bincount(y[m], minlength=6).tolist())
                for k, m in masks.items()
            }
            for i, key in enumerate(ids):
                sample_rows.setdefault(key, dict(id=key, source_label=int(y[i]), tasks={}))["tasks"][task] = (
                    dict(
                        meta_primary=primary[task, "metaclip2"][:, i].tolist(),
                        openai_primary=primary[task, "openai_clip_l14"][:, i].tolist(),
                        groups=[k for k, m in masks.items() if m[i]],
                        meta_fixed_head_correct_count=int(
                            np.sum(np.asarray(predictions["metaclip2"])[:, i] == labels[i])
                        ),
                        openai_fixed_head_correct_count=int(
                            np.sum(np.asarray(predictions["openai_clip_l14"])[:, i] == labels[i])
                        ),
                    )
                )
    # Diagnostic sample, stratified by reference class and error pattern, not prevalence estimation.
    chosen, strata = [], {}
    for cls in range(6):
        candidates = [i for i in range(len(ids)) if y[i] == cls]
        hard = [
            i
            for i in candidates
            if "primary_both_always_wrong" in sample_rows[ids[i]]["tasks"]["6way"]["groups"]
        ]
        disagreement = [
            i
            for i in candidates
            if not np.array_equal(
                primary["6way", "metaclip2"][:, i], primary["6way", "openai_clip_l14"][:, i]
            )
        ]
        for pool, label in [(hard, "shared_primary_error"), (disagreement, "backbone_disagreement")]:
            eligible = [i for i in pool if i not in chosen]
            fallback = not eligible
            eligible = eligible or [i for i in candidates if i not in chosen]
            if not eligible:
                raise ValueError("Insufficient diagnostic review class quota")
            i = min(eligible, key=lambda j: digest(["bottleneck-blind-v1", ids[j], label]))
            chosen.append(i)
            strata[ids[i]] = dict(requested=label, fallback=fallback)
    chosen.sort(key=lambda i: digest(["blind-presentation-v1", ids[i]]))
    inputs = {r["id"]: r for r in read_json(prepared / "inputs.json") if r["id"] in {ids[i] for i in chosen}}
    packet, key = [], []
    for n, i in enumerate(chosen, 1):
        row = inputs[ids[i]]
        code = f"R{n:02d}"
        image = safe_path(row["image"])
        packet.append(dict(code=code, title=row["text"], image=str(image), image_sha256=row["image_sha256"]))
        key.append(dict(code=code, id=ids[i], source_label=int(y[i]), stratum=strata[ids[i]]))
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="paired-bottleneck-diagnosis-v1",
                source=str(source),
                group_source=str(group_source),
                prepared=str(prepared),
                cohort=plan["cohort"],
                ids=ids,
                groups=groups,
                support=plan["support"],
                test_opened=False,
                new_training=False,
                new_encoding=False,
                source_hashes={
                    str(p / "checksums.json"): file_hash(p / "checksums.json")
                    for p in [source, group_source, prepared]
                },
                code_sha256=file_hash(Path(__file__)),
                bootstrap_repeats=repeats,
                interpretation="Inspected dev; grouped-bootstrap conditional on five fixed support seeds; oracle head coverage is NOT a deployable metric.",
            ),
        )
        write_json(out / "comparison.json", comparisons)
        write_json(out / "error_partition.json", partitions)
        write_json(out / "per_sample.json", list(sample_rows.values()))
        write_json(
            out / "review_packet.json",
            dict(
                status="awaiting_blinded_assistant_review",
                samples=packet,
                instructions="Write observations/uncertainty before opening review_key. Not independent human ground truth; no automatic relabeling.",
            ),
        )
        write_json(out / "review_key.json", key)
        write_json(
            out / "verification.json",
            dict(metric_replays=len(rows), test_opened=False, review_labels_changed=False),
        )
        seal_files(out)
    return dict(metric_replays=len(rows), comparisons=len(comparisons), blinded_samples=len(packet))


def finish_review(diagnosis, observations, output):
    """Join immutable observations only after sealing the blinded review."""
    diagnosis, observations = Path(diagnosis), Path(observations)
    for path in [diagnosis, observations]:
        verify_files(path)
    notes = read_json(observations / "observations.json")
    if (
        notes["source_packet_sha256"] != file_hash(diagnosis / "review_packet.json")
        or notes["independent_human_ground_truth"] is not False
        or notes["classification_accuracy_not_claimed"] is not True
    ):
        raise ValueError("Blinded observation identity or interpretation mismatch")
    key = read_json(diagnosis / "review_key.json")
    indexed = {r["code"]: r for r in notes["notes"]}
    if len(indexed) != len(notes["notes"]) or set(indexed) != {r["code"] for r in key}:
        raise ValueError("Review codes incomplete or duplicated")
    sample = {r["id"]: r for r in read_json(diagnosis / "per_sample.json")}
    plan = read_json(diagnosis / "plan.json")
    source = Path(plan["source"])
    verify_files(source)
    if file_hash(source / "checksums.json") != plan["source_hashes"][str(source / "checksums.json")]:
        raise ValueError("Source predictions changed")
    seed_order = [11, 23, 37, 53, 71]
    hard_error_ranks = {}
    with np.load(source / "scores.npz", allow_pickle=False) as scores:
        truth = np.asarray([sample[i]["source_label"] for i in plan["ids"]])
        hard = np.array(
            ["primary_both_always_wrong" in sample[i]["tasks"]["6way"]["groups"] for i in plan["ids"]]
        )
        for backbone in ["metaclip2", "openai_clip_l14"]:
            logits = np.stack(
                [scores[f"{backbone}_few_6way_semantic_covariance_C100_seed{s}"] for s in seed_order]
            )
            # Rank, not a calibrated confidence; strict > gives optimistic rank for ties, disclosed.
            correct_score = np.take_along_axis(logits, truth[None, :, None].repeat(5, axis=0), axis=2)
            ranks = 1 + (logits > correct_score).sum(2)
            hard_error_ranks[backbone] = dict(
                samples=int(hard.sum()),
                sample_seed_observations=int(5 * hard.sum()),
                true_label_rank_histogram=np.bincount(ranks[:, hard].ravel(), minlength=7)[1:].tolist(),
                interpretation="Rank on reference labels, NOT confidence; seeds repeat IDs; strict-greater tie convention.",
            )
    joined = [
        dict(**r, observation=indexed[r["code"]], prediction_audit=sample[r["id"]]["tasks"]) for r in key
    ]
    with exclusive_output(output) as out:
        write_json(
            out / "review.json",
            dict(
                samples=joined,
                independent_human_ground_truth=False,
                source_diagnosis_checksums_sha256=file_hash(diagnosis / "checksums.json"),
                blinded_observations_checksums_sha256=file_hash(observations / "checksums.json"),
                label_changes=0,
                new_training=False,
                test_opened=False,
                classification_accuracy_not_claimed=True,
                hard_error_ranks=hard_error_ranks,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    return dict(joined_observations=len(joined), label_changes=0, test_opened=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default="results/backbone_comparison/openai_clip_l14/dev_n1497/openai_clip_trial_v1"
    )
    parser.add_argument(
        "--group-source", default="results/few_shot/adapter_cosine/dev_n1497_shot64/adapter_cosine_v1"
    )
    parser.add_argument("--prepared", default="artifacts/fakeddit_v3/prepared/openai_clip_trial_v1")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--finish-review", help="Existing diagnosis directory; joins sealed observations only"
    )
    parser.add_argument("--observations", default="artifacts/fakeddit_v3/result_audits/bottleneck_blind_v1")
    args = parser.parse_args()
    print(
        finish_review(args.finish_review, args.observations, args.output)
        if args.finish_review
        else execute(args.source, args.group_source, args.prepared, args.output)
    )
