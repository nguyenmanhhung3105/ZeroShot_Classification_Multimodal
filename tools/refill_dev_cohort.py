"""Bounded dev-only refill from a frozen, tokenizer-audited official-source plan.

prepare -> acquire -> visually review new images -> publish. Never reads raw/test files.
"""

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from fakeddit_v3.acquisition import fetch_image
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import image_identity, normalize_title, read_split, word_audit
from fakeddit_v3.evaluation import partition_validate


def prepare(config, output):
    parent = Path(config["parent"])
    rows, labels, manifest = read_split(parent, "dev")
    train, _, _ = read_split(parent, "train")
    if manifest["cohort_fingerprint"] != config["parent_fingerprint"]:
        raise ValueError("Parent fingerprint mismatch")
    source = Path(config["candidate_source"])
    plan = read_json(source / "plan.json")
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Candidate plan fingerprint mismatch")
    if plan["fingerprint"] != config["candidate_plan_fingerprint"]:
        raise ValueError("Unexpected candidate plan")
    blocked = {r["id"] for r in read_json(parent / "audit.json")["rejections"]}
    pixels = {r["pixel_sha256"] for r in [*rows, *train]}
    hashes = {r["image_sha256"] for r in [*rows, *train]}
    # Registry is existing acquisition provenance, not a test split/image reader.
    with (source / "receipts.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["status"] in ["rejected", "quarantined"]:
                blocked.add(r["id"])
            if r.get("pixel_sha256"):
                pixels.add(r["pixel_sha256"])
            if r.get("image_sha256"):
                hashes.add(r["image_sha256"])
    known = {r["id"] for r in [*rows, *train]} | blocked
    counts = Counter(y["label"] for y in labels)
    if any(counts[c] > 500 for c in range(6)):
        raise ValueError("Refill cannot remove or resize existing classes")
    missing = {c: 500 - counts[c] for c in range(6) if counts[c] < 500}
    if sum(missing.values()) != 3 or set(missing) != {0, 2, 5}:
        raise ValueError("Expected exactly three missing samples in source classes0/2/5")
    candidates = []
    for c in sorted(missing):
        n = 0
        for row in plan["buckets"][f"dev:{c}"]:
            if row["id"] in known:
                continue
            if row["split"] != "dev" or row["label"] != c or row["source_file"] != "multimodal_validate.tsv":
                raise ValueError("Candidate source split/label mismatch")
            if row["source_sha256"] != plan["sources"]["dev"]["sha256"]:
                raise ValueError("Candidate source provenance mismatch")
            audit = word_audit(row["text"], "english_words_v2")
            if audit["count"] < 5:
                continue
            if normalize_title(row["raw_title"]) != row["text"]:
                raise ValueError("Candidate normalization mismatch")
            if type(row.get("context_token_count")) is not int or not 2 <= row["context_token_count"] <= 77:
                raise ValueError("Missing exact tokenizer context audit")
            candidates.append({**row, "word_count": audit["count"], "word_rule": "english_words_v2"})
            n += 1
            if n >= config["max_attempts_per_class"]:
                break
    result = dict(
        version="dev_refill_v34",
        config=config,
        missing=missing,
        candidates=candidates,
        forbidden_pixels=sorted(pixels),
        forbidden_hashes=sorted(hashes),
        forbidden_texts=sorted({r["text"].casefold() for r in [*rows, *train]}),
        context_audit=plan["context_audit"],
        test_opened=False,
        selection="Retain2997; next eligible frozen SHA256-ranked whole sample in same official dev class; no model scores",
        denied_prior_ids=sorted(blocked),
        parent_dev_ids=[r["id"] for r in rows],
    )
    result["fingerprint"] = digest(result)
    with exclusive_output(output) as stage:
        write_json(stage / "plan.json", result)
        seal_files(stage)
    print("PREPARED", {c: sum(r["label"] == c for r in candidates) for c in missing}, flush=True)


def acquire(prepared, output, fetch=fetch_image):
    plan = read_json(Path(prepared) / "plan.json")
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Refill plan changed")
    with exclusive_output(output) as stage:
        (stage / "images").mkdir()
        chosen = []
        attempts = []
        pixels = set(plan["forbidden_pixels"])
        hashes = set(plan["forbidden_hashes"])
        texts = set(plan["forbidden_texts"])
        for c in [0, 2, 5]:
            for row in [r for r in plan["candidates"] if r["label"] == c]:
                path = stage / "images" / f"{row['id']}.jpg"
                try:
                    receipt = fetch(row["url"], path)
                    identity = image_identity(path)
                    if (
                        identity["image_sha256"] in hashes
                        or identity["pixel_sha256"] in pixels
                        or row["text"].casefold() in texts
                    ):
                        raise ValueError("DUPLICATE_IMAGE_OR_TEXT")
                    if min(identity["oriented_size"]) < 32:
                        raise ValueError("IMAGE_TOO_SMALL")
                    chosen.append(
                        {
                            **row,
                            **identity,
                            "receipt": receipt,
                            "image_relative": str(path.relative_to(stage)),
                        }
                    )
                    pixels.add(identity["pixel_sha256"])
                    hashes.add(identity["image_sha256"])
                    texts.add(row["text"].casefold())
                    attempts.append(dict(id=row["id"], label=c, status="accepted", receipt=receipt))
                    print("ACCEPTED", c, row["id"], identity["image_size"], flush=True)
                    break
                except PermissionError:
                    raise
                except (OSError, ValueError) as e:
                    # Network/environment failures must not silently exhaust all candidate URLs.
                    if "nodename nor servname" in str(e) or "Name or service not known" in str(e):
                        raise
                    path.unlink(missing_ok=True)
                    attempts.append(dict(id=row["id"], label=c, status="rejected", reason=str(e)))
                    print("REJECTED", c, row["id"], str(e), flush=True)
            else:
                raise ValueError(f"Candidate budget exhausted for class{c}; no partial cohort published")
        write_json(
            stage / "selection.json",
            dict(
                plan_fingerprint=plan["fingerprint"],
                selected=chosen,
                attempts=attempts,
                test_opened=False,
                visual_review="pending",
            ),
        )
        seal_files(stage)


def publish(prepared, acquired, review, output):
    verify_files(prepared)
    verify_files(acquired)
    plan = read_json(Path(prepared) / "plan.json")
    cfg = plan["config"]
    acquired = Path(acquired)
    selection = read_json(acquired / "selection.json")
    review = read_json(review)
    if selection["plan_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Selection belongs to another plan")
    selected = selection["selected"]
    if len(selected) != 3 or sorted(r["label"] for r in selected) != [0, 2, 5]:
        raise ValueError("Exactly one new sample per missing class required")
    if review["accepted"] != {r["id"]: r["image_sha256"] for r in selected} or not review.get("reviewer"):
        raise ValueError("Explicit visual review of every selected sample required")
    parent = Path(cfg["parent"])
    old = read_json(parent / "manifest.json")
    if old["cohort_fingerprint"] != cfg["parent_fingerprint"]:
        raise ValueError("Parent changed")
    if shutil.disk_usage(parent).free < cfg["reserve_bytes"]:
        raise ValueError("Disk reserve insufficient")
    with exclusive_output(output) as stage:
        split_files = {}
        for split in ["train", "dev"]:
            rows, labels, _ = read_split(parent, split)
            if split == "dev":
                if [r["id"] for r in rows] != plan["parent_dev_ids"]:
                    raise ValueError("Parent order changed")
                for row in selected:
                    image = acquired / row["image_relative"]
                    identity = image_identity(image)
                    if identity != {k: row[k] for k in identity}:
                        raise ValueError("Selected image changed after review")
                    rows.append(
                        {
                            **{k: v for k, v in row.items() if k not in ["reuse", "url", "label", "receipt"]},
                            "image": str(image),
                            "group_id": digest([row["text"].casefold(), row["pixel_sha256"]]),
                            "text_sha256": digest(row["text"]),
                            "status": "accepted",
                        }
                    )
                    labels.append(dict(id=row["id"], split="dev", label=row["label"]))
            (stage / split).mkdir()
            with (
                (stage / split / "samples.jsonl").open("w") as sf,
                (stage / split / "labels.jsonl").open("w") as lf,
            ):
                for row, label in zip(rows, labels, strict=True):
                    if file_hash(row["image"]) != row["image_sha256"]:
                        raise ValueError(f"Parent image checksum mismatch: {row['id']}")
                    relative = Path("images") / row["id"][:2] / f"{row['id']}.jpg"
                    dest = stage / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.link(row["image"], dest)  # Immutable image bytes shared; no second dataset-sized copy.
                    row = {
                        **row,
                        "image": str(Path(output).resolve() / relative),
                        "image_relative": str(relative),
                    }
                    sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    lf.write(json.dumps(label) + "\n")
            split_files[split] = {
                name: file_hash(stage / split / name) for name in ["samples.jsonl", "labels.jsonl"]
            }
        roles = partition_validate([{**r, "label": y["label"]} for r, y in zip(rows, labels, strict=True)])
        role_counts = {
            role: dict(
                Counter(str(y["label"]) for r, y in zip(rows, labels, strict=True) if roles[r["id"]] == role)
            )
            for role in ["dev_model", "cal_fit", "cal_eval", "dev_review"]
        }
        write_json(stage / "validate_roles.json", roles)
        manifest = dict(
            version="fakeddit_dev_refill_v34",
            cohort=cfg["cohort"],
            synthetic=False,
            parent_cohort_fingerprint=old["cohort_fingerprint"],
            split_files=split_files,
            word_rule="english_words_v2",
            text_field="clean_title",
            min_words=5,
            selection=dict(policy=plan["selection"], plan_fingerprint=plan["fingerprint"]),
            validate_roles=dict(file="validate_roles.json", sha256=file_hash(stage / "validate_roles.json")),
            context_audit=plan["context_audit"],
            role_counts=role_counts,
            test_opened=False,
            study_ready=False,
            note="Only dev quota refilled. Train unchanged2999. Old caches/results stay tied to old cohort. Shared immutable hardlinked images.",
        )
        manifest["cohort_fingerprint"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        write_json(
            stage / "audit.json",
            dict(
                dev_count=3000,
                class_counts={str(c): 500 for c in range(6)},
                added=[dict(id=r["id"], label=r["label"], source_row=r["source_row"]) for r in selected],
                retained_parent_dev=2997,
                train_unchanged=True,
                review=review,
                acquisition=selection,
                test_opened=False,
                new_encodings=0,
            ),
        )
        seal_files(stage)
    print("PUBLISHED", output, manifest["cohort_fingerprint"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "acquire", "publish"])
    parser.add_argument("--config")
    parser.add_argument("--prepared")
    parser.add_argument("--acquired")
    parser.add_argument("--review")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(read_json(args.config), args.output)
    elif args.mode == "acquire":
        acquire(args.prepared, args.output)
    else:
        publish(args.prepared, args.acquired, args.review, args.output)
