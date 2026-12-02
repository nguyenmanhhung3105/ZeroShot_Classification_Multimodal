"""Real-image integration subsets, isolated from scientific cohort/pilot artifacts."""

import time

import numpy as np

from .common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    safe_path,
    seal_files,
    verify_files,
    write_json,
)
from .encoding import MetaCLIPEncoder, build_cache
from .models import METHODS, fit_head, save_head


def prepare_trial(downloads, output, *, quota=2):
    if downloads.get("purpose") != "integration_only_not_scientific_cohort" or not 1 <= quota <= 8:
        raise ValueError("Explicit small integration scope required")
    rows = [r for r in downloads["records"] if r["status"] == "downloaded"]
    if any(r["split"] not in ["train", "dev"] for r in rows):
        raise ValueError("No test images allowed")
    parents = list(range(len(rows)))
    seen = {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(rows):
        for kind, key in [("id", row["id"]), ("pixel", row["pixel_sha256"]), ("text", row["text_sha256"])]:
            previous = seen.get((kind, key))
            if previous is not None:
                a, b = find(i), find(previous)
                if a != b:
                    parents[max(a, b)] = min(a, b)
            else:
                seen[(kind, key)] = i
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    eligible = []
    quarantined = []
    duplicates = []
    for group in groups.values():
        if len({r["split"] for r in group}) > 1 or len({r["label"] for r in group}) > 1:
            quarantined.extend(r["id"] for r in group)
            continue
        ordered = sorted(group, key=lambda r: r["id"])
        eligible.append(ordered[0])
        duplicates.extend(r["id"] for r in ordered[1:])
    counts = {}
    selected = {}
    missing = {}
    for split in ["train", "dev"]:
        selected[split] = []
        for label in range(6):
            candidates = sorted(
                (r for r in eligible if r["split"] == split and r["label"] == label),
                key=lambda r: digest(["trial_selection_v1", split, label, r["id"]]),
            )
            if candidates:
                counts[f"{split}:{label}"] = len(candidates)
            if len(candidates) < quota:
                missing[f"{split}:{label}"] = quota - len(candidates)
            selected[split].extend(candidates[:quota])
    report = dict(
        version="fakeddit_url_trial_v1",
        purpose="integration_only_not_scientific_cohort",
        ready=not bool(missing),
        pilot_ready=False,
        required_per_class_per_split=quota,
        eligible_counts=counts,
        missing=missing,
        quarantined_ids=quarantined,
        duplicate_ids_dropped=duplicates,
        download_plan_fingerprint=downloads.get("plan_fingerprint"),
        source_scope="official train/validate URLs, metadata cross-split dedup plus available pixel hashes; not a full cohort",
        test_accessed=False,
    )
    with exclusive_output(output) as stage:
        if report["ready"]:
            for split, records in selected.items():
                samples = []
                labels = []
                for row in records:
                    if file_hash(row["image"]) != row["image_sha256"]:
                        raise ValueError("Downloaded image changed")
                    samples.append(
                        {
                            k: row[k]
                            for k in [
                                "id",
                                "text",
                                "image",
                                "image_sha256",
                                "pixel_sha256",
                                "source_file",
                                "source_row",
                            ]
                        }
                    )
                    labels.append({"id": row["id"], "label": row["label"]})
                write_json(stage / f"{split}.samples.json", samples)
                write_json(stage / f"{split}.labels.json", labels)
            report["selected_ids"] = {s: [r["id"] for r in rs] for s, rs in selected.items()}
        report["fingerprint"] = digest(report)
        write_json(stage / "trial_manifest.json", report)
        seal_files(stage)
    return report


def run_trial(dataset, runtime_lock, output):
    dataset = safe_path(dataset)
    verify_files(dataset)
    manifest = read_json(dataset / "trial_manifest.json")
    if (
        not manifest.get("ready")
        or manifest.get("purpose") != "integration_only_not_scientific_cohort"
        or manifest.get("pilot_ready")
    ):
        raise ValueError("A ready integration-only subset is required")
    quota = manifest["required_per_class_per_split"]
    if not 1 <= quota <= 8:
        raise ValueError("Trial budget exceeds small integration scope")
    started = time.perf_counter()
    encoder = MetaCLIPEncoder(read_json(runtime_lock))
    caches = {}
    labels = {}
    encode_times = {}
    with exclusive_output(output) as stage:
        for split in ["train", "dev"]:
            rows = read_json(dataset / f"{split}.samples.json")
            label_rows = read_json(dataset / f"{split}.labels.json")
            if [r["id"] for r in rows] != [r["id"] for r in label_rows] or len(rows) != 6 * quota:
                raise ValueError("Trial sample alignment mismatch")
            for row in rows:
                if file_hash(row["image"]) != row["image_sha256"]:
                    raise ValueError("Trial image changed")
            tick = time.perf_counter()
            caches[split] = build_cache(
                encoder,
                [{k: r[k] for k in ["id", "text", "image"]} for r in rows],
                manifest["fingerprint"],
                stage / f"{split}_cache",
                batch_size=1,
            )
            encode_times[split] = time.perf_counter() - tick
            labels[split] = np.asarray([r["label"] for r in label_rows], dtype=np.int64)
        heads = {}
        for method in METHODS:
            tick = time.perf_counter()
            head = fit_head(
                caches["train"]["v"],
                caches["train"]["t"],
                labels["train"],
                method,
                11,
                epochs=2,
                batch_size=12,
            )
            training_seconds = time.perf_counter() - tick
            pred = head.predict(caches["dev"]["v"], caches["dev"]["t"])
            if pred["logits"].shape != (6 * quota, 6) or not np.isfinite(pred["logits"]).all():
                raise ValueError("Invalid trial prediction")
            if pred["alpha"] is not None and not np.allclose(pred["alpha"].sum(1), 1, atol=1e-6):
                raise ValueError("Invalid gate weights")
            save_head(
                head,
                stage / method,
                {
                    "purpose": manifest["purpose"],
                    "epochs": 2,
                    "seed": 11,
                    "support_ids": caches["train"]["ids"],
                    "cohort": manifest["fingerprint"],
                },
            )
            np.savez_compressed(
                stage / method / "logits.npz", **{k: v for k, v in pred.items() if v is not None}
            )
            seal_files(stage / method)
            heads[method] = {
                "trained_on": "train_only",
                "support_count": 6 * quota,
                "dev_count": 6 * quota,
                "shape": list(pred["logits"].shape),
                "training_seconds": training_seconds,
                "finite": True,
            }
        report = dict(
            status="passed",
            real_backbone=encoder.metadata.get("execution_mode") == "live_inference",
            purpose=manifest["purpose"],
            trial_fingerprint=manifest["fingerprint"],
            head_epochs=2,
            seed=11,
            heads=heads,
            encoder_frozen=not encoder.model.training
            and all(not p.requires_grad for p in encoder.model.parameters()),
            train_ids=caches["train"]["ids"],
            dev_ids=caches["dev"]["ids"],
            encoding_seconds=encode_times,
            seconds_total=time.perf_counter() - started,
            scientific_evaluation=False,
            pilot_complete=False,
            test_evaluated=False,
        )
        write_json(stage / "report.json", report)
        seal_files(stage)
    return report
