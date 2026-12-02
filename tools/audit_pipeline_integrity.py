"""Read-only train/dev integrity audit; no source TSV, real test, encoder or fitting."""

import argparse
import importlib.metadata
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import select_binary_support
from fakeddit_v3.calibration import confidence_metrics
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import image_identity, normalize_title, read_split, word_count
from fakeddit_v3.encoding import load_cache, validate_training_runtime
from fakeddit_v3.evaluation import select_support
from fakeddit_v3.models import load_head
from fakeddit_v3.protocol import verify_lock
from fakeddit_v3.zeroshot import load_prototypes


def near_pairs(a, b, threshold=4):
    """Exhaustive cross-set 64-bit dHash screen; candidates are NOT verified duplicates."""
    a, b = np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64)
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    pairs = []
    for start in range(0, len(a), 64):
        xor = np.bitwise_xor(a[start : start + 64, None], b[None, :]).copy()
        distances = lut[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(-1)
        for i, j in zip(*np.where(distances <= threshold), strict=True):
            pairs.append((start + int(i), int(j), int(distances[i, j])))
    return pairs


def independent_metric_check(labels, scores, expected):
    y, z = np.asarray(labels), np.asarray(scores)
    if z.ndim != 2 or z.shape[1] not in {2, 6} or len(y) != len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    pred, classes = z.argmax(1), np.arange(z.shape[1])
    actual = dict(
        macro_f1=f1_score(y, pred, labels=classes, average="macro", zero_division=0),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        recall=recall_score(y, pred, labels=classes, average=None, zero_division=0),
        confusion=confusion_matrix(y, pred, labels=classes),
    )
    for k, v in actual.items():
        np.testing.assert_allclose(v, expected[k], atol=1e-12, rtol=0, err_msg=k)
    return True


def decision_for_record(row, scores):
    z = scores[row["key"]]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite stored score")
    pred = z.argmax(1)
    if row.get("routing") == "hard":
        root = scores[row["root_prediction"]].argmax(1)
        pred = np.where(root == 0, 0, z[:, 1:].argmax(1) + 1)
    if row.get("task") == "2way" and z.shape[1] == 6:
        pred = (pred > 0).astype(int)
    return pred


def evaluation_mask(row, ids, subsets):
    """Use the sealed evaluation population rather than silently replaying full dev."""
    if "subset" not in row:
        return np.ones(len(ids), dtype=bool)
    spec = subsets[row["subset"]]
    removed = spec["removed_dev_ids"]
    if len(set(ids)) != len(ids) or not set(removed) <= set(ids):
        raise ValueError("Invalid subset identity")
    mask = np.array([k not in set(removed) for k in ids])
    if int(mask.sum()) != spec["n"] or int(mask.sum()) != row["n"] or not mask.any():
        raise ValueError("Subset count mismatch")
    return mask


def image_quality_review(source_audit, manual_reviews, output):
    """Extra read-only screen justified by observed blank images; no cohort filtering."""
    verify_files(source_audit)
    candidates = read_json(Path(source_audit) / "near_duplicate_candidates.json")
    reviews = read_json(manual_reviews)
    if len(reviews) != len(candidates) or [r["pair"] for r in reviews] != list(range(1, len(candidates) + 1)):
        raise ValueError("Complete ordered manual pair review required")
    support = read_json("artifacts/fakeddit_v3/prepared/openai_clip_trial_v1/plan.json")["support"]
    for row, note in zip(candidates, reviews, strict=True):
        row["visual_review"] = note
        row["support_exposure"] = {
            task: [int(seed) for seed, ids in support[task].items() if row["train_id"] in ids]
            for task in ["2way", "6way"]
        }
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    roles = read_json(Path(cfg["dataset"]) / "validate_roles.json")
    low, signatures, text_candidates = [], {}, []
    for split in ["train", "dev"]:
        rows, labels, _ = read_split(cfg["dataset"], split)
        for n, (row, label) in enumerate(zip(rows, labels, strict=True)):
            with Image.open(row["image"]) as im:
                grey = np.asarray(ImageOps.exif_transpose(im).convert("L"))
                std = float(grey.std())
                white = float((grey >= 250).mean())
                black = float((grey <= 5).mean())
                if std < 2 or max(white, black) >= 0.98:
                    low.append(
                        dict(
                            id=row["id"],
                            split=split,
                            role=roles.get(row["id"]),
                            label=label["label"],
                            image=row["image"],
                            title=row["text"],
                            std=std,
                            white_fraction=white,
                            black_fraction=black,
                            interpretation="Low-information candidate, not automatically invalid or mislabeled.",
                        )
                    )
            signature = tuple(re.findall(r"\w+", row["text"].casefold()))
            for prior in signatures.get(signature, []):
                if prior["split"] != split:
                    text_candidates.append(
                        dict(
                            train_id=prior["id"],
                            dev_id=row["id"],
                            role=roles.get(row["id"]),
                            signature=list(signature),
                            interpretation="Same word sequence ignoring punctuation/case; not semantic identity proof.",
                        )
                    )
            signatures.setdefault(signature, []).append(dict(id=row["id"], split=split))
            if (n + 1) % 1000 == 0:
                print("quality screen", split, n + 1, flush=True)
    with exclusive_output(output) as out:
        write_json(out / "visual_pair_review.json", candidates)
        write_json(out / "low_information_candidates.json", low)
        write_json(out / "cross_split_title_candidates.json", text_candidates)
        write_json(
            out / "report.json",
            dict(
                source_checksums_sha256=file_hash(Path(source_audit) / "checksums.json"),
                source_sha256=file_hash(Path(__file__)),
                pairs_reviewed=len(candidates),
                classifications=dict(Counter(r["classification"] for r in reviews)),
                low_information_candidates=len(low),
                same_word_sequence_cross_split=len(text_candidates),
                thresholds=dict(std_less_than=2, white_or_black_fraction_at_least=0.98),
                labels_changed=0,
                samples_removed=0,
                new_fits=0,
                test_opened=False,
            ),
        )
        seal_files(out)
    return dict(reviewed=len(candidates), low_information=len(low), title_candidates=len(text_candidates))


def audit(output, replay_only=False):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    root, study = Path(cfg["dataset"]), Path(cfg["study"])
    state, report = {}, {}
    with exclusive_output(output) as out:

        def phase(name, fn):
            try:
                value = fn()
                report[name] = dict(status="passed", details=value)
            except Exception as exc:
                report[name] = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(out / "progress.json", report)
            print(name, report[name]["status"], flush=True)

        def data():
            manifest = read_json(root / "manifest.json")
            if manifest["test_opened"] is not False or set(manifest["split_files"]) != {"train", "dev"}:
                raise ValueError("Expected train/dev-only quality cohort")
            roles = read_json(root / "validate_roles.json")
            if file_hash(root / "validate_roles.json") != manifest["validate_roles"]["sha256"]:
                raise ValueError("Role fingerprint mismatch")
            seen = {k: {} for k in ["id", "text", "pixel", "group"]}
            issues, counts, formats, dhashes = [], {}, Counter(), {}
            for split in ["train", "dev"]:
                rows, labels, _ = read_split(root, split)
                state[split] = dict(rows=rows, labels=np.asarray([r["label"] for r in labels]))
                counts[split] = dict(Counter(str(r["label"]) for r in labels))
                hashes = []
                for n, (r, y) in enumerate(zip(rows, labels, strict=True)):
                    try:
                        if (
                            r["split"] != split
                            or y["split"] != split
                            or y["label"] not in range(6)
                            or {"label", "labels", "truth", "6_way_label", "2_way_label"} & r.keys()
                            or normalize_title(r["raw_title"]) != r["text"]
                            or digest(r["text"]) != r["text_sha256"]
                            or word_count(r["text"], manifest["word_rule"]) != r["word_count"]
                            or r["word_count"] < 5
                        ):
                            raise ValueError("Text/label/split contract mismatch")
                        for k, value in [
                            ("id", r["id"]),
                            ("text", r["text"].casefold()),
                            ("pixel", r["pixel_sha256"]),
                            ("group", r["group_id"]),
                        ]:
                            if value in seen[k]:
                                issues.append(dict(id=r["id"], kind="duplicate_" + k, other=seen[k][value]))
                            seen[k][value] = dict(id=r["id"], split=split)
                        identity = image_identity(r["image"])
                        if any(r[k] != v for k, v in identity.items()):
                            raise ValueError("Image byte/pixel/size/EXIF identity mismatch")
                        with Image.open(r["image"]) as im:
                            formats[im.format] += 1
                            p = np.asarray(
                                ImageOps.exif_transpose(im).convert("L").resize((9, 8)), dtype=np.int16
                            )
                            bits = (p[:, 1:] > p[:, :-1]).ravel()
                            hashes.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
                    except Exception as exc:
                        issues.append(dict(id=r["id"], kind="invalid_sample", error=str(exc)))
                        hashes.append(0)
                    if (n + 1) % 1000 == 0:
                        print("images checked", split, n + 1, flush=True)
                dhashes[split] = hashes
            state["roles"] = roles
            if set(roles) != {r["id"] for r in state["dev"]["rows"]}:
                raise ValueError("Dev role membership mismatch")
            state["dhashes"] = dhashes
            write_json(out / "sample_issues.json", issues)
            role_counts = dict(Counter(roles.values()))
            if role_counts != {"dev_model": 1497, "cal_fit": 600, "cal_eval": 450, "dev_review": 450}:
                raise ValueError("Frozen role quota changed")
            if issues:
                raise ValueError(f"{len(issues)} sample issues; see sample_issues.json")
            return dict(
                samples=sum(len(v["rows"]) for k, v in state.items() if k in ["train", "dev"]),
                counts=counts,
                roles=role_counts,
                image_formats=dict(formats),
                all_encoder_input_frames_decoded=True,
                all_animation_frames_checked=False,
                raw_TSV_revalidated=False,
                test_opened=False,
            )

        if replay_only:
            # Recheck split and cache identities; do not repeat image decoding or dHash screen.
            for split in ["train", "dev"]:
                rows, labels, _ = read_split(root, split)
                meta = read_json(study / (split + "_cache") / "metadata.json")
                state[split] = dict(
                    rows=rows,
                    labels=np.asarray([r["label"] for r in labels]),
                    cache=load_cache(study / (split + "_cache"), meta["fingerprint"]),
                )
            state["roles"] = read_json(root / "validate_roles.json")
        else:
            phase("dataset_images_splits", data)

        def duplicates():
            pairs = near_pairs(state["dhashes"]["train"], state["dhashes"]["dev"])
            rows = []
            for i, j, d in pairs:
                a, b = state["train"]["rows"][i], state["dev"]["rows"][j]
                rows.append(
                    dict(
                        train_id=a["id"],
                        dev_id=b["id"],
                        distance=d,
                        train_label=int(state["train"]["labels"][i]),
                        dev_label=int(state["dev"]["labels"][j]),
                        role=state["roles"][b["id"]],
                        train_image=a["image"],
                        dev_image=b["image"],
                        low_information_hash=min(
                            int(state["dhashes"]["train"][i]).bit_count(),
                            64 - int(state["dhashes"]["train"][i]).bit_count(),
                        )
                        < 5,
                    )
                )
            write_json(out / "near_duplicate_candidates.json", sorted(rows, key=lambda r: r["distance"]))
            return dict(
                exhaustive_pairs=len(state["train"]["rows"]) * len(state["dev"]["rows"]),
                candidates=len(rows),
                threshold_bits=4,
                verified_duplicates=0,
                manual_review_required=bool(rows),
                caveat="dHash collisions and shared templates are possible; not a semantic duplicate label.",
            )

        if not replay_only:
            phase("near_duplicate_screen", duplicates)

        def caches():
            for split in ["train", "dev"]:
                folder = study / (split + "_cache")
                meta = read_json(folder / "metadata.json")
                c = load_cache(folder, meta["fingerprint"])
                rows = state[split]["rows"]
                if (
                    c["ids"] != [r["id"] for r in rows]
                    or c["metadata"]["cohort"] != read_json(root / "manifest.json")["cohort"]
                    or c["metadata"]["ordered_inputs"]
                    != [dict(id=r["id"], text=r["text"], image_sha256=r["image_sha256"]) for r in rows]
                ):
                    raise ValueError("Feature cache input/order identity mismatch")
                state[split]["cache"] = c
            a, b = [state[k]["cache"]["metadata"]["encoder"] for k in ["train", "dev"]]
            proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
            if a != b or a != proto["metadata"]["identity"]["encoder"]:
                raise ValueError("Train/dev/prompt encoder mismatch")
            return dict(
                train=len(state["train"]["rows"]),
                dev=len(state["dev"]["rows"]),
                dimension=state["train"]["cache"]["v"].shape[1],
                finite_unit_vectors=True,
                label_free_identity=True,
                train_dev_prompt_same_encoder=True,
                dependencies=a["dependencies"],
                checkpoint_sha256=a["checkpoint_sha256"],
            )

        if not replay_only:
            phase("feature_cache", caches)

        def supports():
            plan = read_json("artifacts/fakeddit_v3/prepared/openai_clip_trial_v1/plan.json")
            rows = [
                dict(**r, label=int(y))
                for r, y in zip(state["train"]["rows"], state["train"]["labels"], strict=True)
            ]
            lookup = {r["id"]: r for r in rows}
            for task in ["2way", "6way"]:
                for seed in cfg["seeds"]:
                    chosen = (select_support if task == "6way" else select_binary_support)(rows, 64, seed)
                    if chosen != plan["support"][task][str(seed)] or len(
                        {lookup[i]["group_id"] for i in chosen}
                    ) != len(chosen):
                        raise ValueError("Support identity/quota/group changed")
            return dict(
                tasks=["2way", "6way"],
                seeds=cfg["seeds"],
                support_reselection_matches=True,
                support_counts=dict(binary=128, six=384),
                no_dev_support=True,
            )

        if not replay_only:
            phase("support_identity", supports)

        def tokenizer():
            from open_clip.tokenizer import HFTokenizer

            lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
            tok = HFTokenizer(lock["tokenizer_path"], context_length=77, local_files_only=True)
            maximum = 0
            for split in ["train", "dev"]:
                rows = state[split]["rows"]
                for start in range(0, len(rows), 128):
                    batch = rows[start : start + 128]
                    ids = tok.tokenizer([r["text"] for r in batch], truncation=False, padding=False)[
                        "input_ids"
                    ]
                    for r, t in zip(batch, ids, strict=True):
                        if len(t) > 77 or len(t) != r["context_token_count"] or t.count(2) != 1:
                            raise ValueError("Context/EOS count mismatch: " + r["id"])
                        maximum = max(maximum, len(t))
            return dict(
                texts_checked=sum(len(state[k]["rows"]) for k in ["train", "dev"]),
                max_tokens=maximum,
                context=77,
                truncation=False,
                eos_id=2,
                weights_loaded=False,
            )

        if not replay_only:
            phase("tokenizer_context", tokenizer)

        def native_heads():
            folder = Path("artifacts/fakeddit_v3/classifiers/semantic_covariance_v1")
            verify_files(folder)
            dev = state["dev"]["cache"]
            ids = dev["ids"]
            roles = state["roles"]
            lookup = {key: i for i, key in enumerate(ids)}
            checked = 0
            with np.load(folder / "scores.npz", allow_pickle=False) as scores:
                for seed in cfg["seeds"]:
                    path = folder / f"seed_{seed}"
                    model = load_head(path / "head")
                    cal = read_json(path / "calibration.json")
                    for role in ["dev_model", "cal_fit", "cal_eval", "dev_review"]:
                        keys = [k for k in ids if roles[k] == role]
                        ix = [lookup[k] for k in keys]
                        z = model.predict(dev["v"][ix], dev["t"][ix])
                        np.testing.assert_allclose(z["logits"], scores[f"{role}_{seed}"], atol=1e-4)
                        np.testing.assert_allclose(
                            (z["alpha"][:, :, None] * z["branches"]).sum(1), z["logits"], atol=1e-4
                        )
                        checked += 1
                    fit_ids = [k for k in ids if roles[k] == "cal_fit"]
                    eval_ids = [k for k in ids if roles[k] == "cal_eval"]
                    if cal["fitted_ids"] != fit_ids or cal["evaluation_ids"] != eval_ids:
                        raise ValueError("Calibration role identity mismatch")
                    ix = [lookup[k] for k in eval_ids]
                    m = confidence_metrics(
                        scores[f"cal_eval_{seed}"], state["dev"]["labels"][ix], cal["temperature"]
                    )
                    for k in ["nll", "brier", "ece"]:
                        np.testing.assert_allclose(m[k], cal["heldout_metrics"][k], atol=1e-10)
                    ident = cal["classifier_identity"]
                    if ident["weights_sha256"] != file_hash(path / "head/weights.npz") or ident[
                        "model_sha256"
                    ] != file_hash(path / "head/model.json"):
                        raise ValueError("Classifier calibration identity mismatch")
            bundle = Path("artifacts/fakeddit_v3/demo/semantic_covariance_v1")
            verify_files(bundle)
            verify_lock(read_json(bundle / "protocol.json"))
            return dict(
                native_head_role_replays=checked,
                calibration_metric_replays=5,
                protocol_seal_valid=True,
                real_encoder_loaded=False,
                binary_demo_supported=False,
            )

        phase("native_head_calibration_bundle", native_heads)

        def runtime():
            training = state["train"]["cache"]["metadata"]["encoder"]["dependencies"]
            current = {
                k: importlib.metadata.version(k)
                for k in ["Pillow", "torch", "open_clip_torch", "transformers"]
            }
            try:
                validate_training_runtime(training, current)
                parity = True
                reason = None
            except ValueError as exc:
                parity = False
                reason = str(exc)
            return dict(
                training=training,
                current=current,
                serving_runtime_compatible=parity,
                guard_reason=reason,
                interpretation="Metadata/guard check only; no fresh encoder numerical parity.",
            )

        phase("runtime_contract", runtime)

        def metric_replays():
            checked, skipped, sources, failures = 0, [], {}, []
            for path in sorted(Path("results").rglob("runs.json")):
                if (
                    "dev_n1497" not in str(path)
                    or not (path.parent / "scores.npz").exists()
                    or not (path.parent / "truth.json").exists()
                ):
                    continue
                try:
                    verify_files(path.parent)
                    truth = read_json(path.parent / "truth.json")
                    labels = next(
                        (truth[k] for k in ["labels_6way", "dev_labels", "labels"] if k in truth), None
                    )
                    if labels is None or len(labels) != 1497:
                        skipped.append(
                            dict(source=str(path.parent), reason="unsupported_truth_schema_or_scope")
                        )
                        continue
                    rows = read_json(path)
                    n = 0
                    with np.load(path.parent / "scores.npz", allow_pickle=False) as scores:
                        for row in rows:
                            key = row.get("key")
                            if key not in scores or "metrics" not in row:
                                continue
                            z = scores[key]
                            if z.ndim != 2 or z.shape[0] != 1497 or z.shape[1] not in {2, 6}:
                                continue
                            y = np.asarray(labels)
                            classes = 2 if row.get("task") == "2way" or z.shape[1] == 2 else 6
                            if classes == 2:
                                y = (y > 0).astype(int)
                            pred = decision_for_record(row, scores)
                            if (path.parent / "predictions.npz").exists():
                                with np.load(path.parent / "predictions.npz", allow_pickle=False) as saved:
                                    if key in saved:
                                        np.testing.assert_array_equal(pred, saved[key])
                            subsets = (
                                read_json(path.parent / "subset_identity.json") if "subset" in row else {}
                            )
                            mask = (
                                evaluation_mask(row, truth.get("ids", []), subsets)
                                if "subset" in row
                                else np.ones(len(y), dtype=bool)
                            )
                            independent_metric_check(y[mask], np.eye(classes)[pred[mask]], row["metrics"])
                            n += 1
                    sources[str(path.parent)] = n
                    checked += n
                except Exception as exc:
                    failures.append(dict(source=str(path), error=f"{type(exc).__name__}: {exc}"))
            write_json(
                out / "metric_sources.json", dict(verified=sources, skipped=skipped, failures=failures)
            )
            if failures:
                raise ValueError(f"{len(failures)} source replay failures; see metric_sources.json")
            return dict(
                independent_sklearn_metric_replays=checked,
                sources=len(sources),
                skipped=skipped,
                caveat="Only score records with supported1497-dev truth schemas; replay is not a new fit or semantic-label validation.",
            )

        phase("independent_metric_replays", metric_replays)
        write_json(
            out / "report.json",
            dict(
                version="pipeline-integrity-audit-v1",
                checks=report,
                all_checked_sections_passed=all(r["status"] == "passed" for r in report.values()),
                test_opened=False,
                raw_source_access=False,
                weights_loaded=False,
                new_fits=0,
                unresolved=[
                    "Source TSV correspondence not freshly revalidated under access boundary.",
                    "Semantic labels require source evidence and independent reviewers.",
                    "Near-duplicate hashes only screen candidates, not confirmed leakage.",
                    "No new encoder numerical parity or complete multilingual benchmark.",
                    "No claim of test generalization after repeated dev selection.",
                ],
                source_sha256=file_hash(Path(__file__)),
                replay_only=replay_only,
            ),
        )
        seal_files(out)
    return {k: v["status"] for k, v in report.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--image-review", help="Existing data audit directory")
    parser.add_argument("--manual-reviews", help="Ordered29-pair visual observations JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        result = (
            image_quality_review(args.image_review, args.manual_reviews, args.output)
            if args.image_review
            else audit(args.output, replay_only=args.replay_only)
        )
        print(result)
        if not args.image_review and any(status == "failed" for status in result.values()):
            raise SystemExit(1)
