"""Local image-quality review and exclusion proposals; never edits a source cohort."""

import json
import os
from collections import Counter
from importlib.resources import files
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageStat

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
from .dataset import read_split, word_count

RULES = dict(
    version="rgb-quality-screen-v1",
    near_solid_max_channel_std=2,
    near_white_or_black_fraction=0.98,
    short_side=64,
    min_words=5,
    automatic_exclusion=False,
)
DECISIONS = {"keep", "exclude", "needs_review"}
REASONS = {
    "SOLID_IMAGE",
    "NEAR_SOLID_IMAGE",
    "NEAR_BLANK_IMAGE",
    "DECODE_FAILED",
    "TOO_SMALL",
    "PLACEHOLDER_PAGE",
    "WRONG_IMAGE",
    "DUPLICATE_FAMILY",
    "OTHER",
}


def inspect_image(path):
    result = dict(image_sha256=file_hash(path), flags=[])
    try:
        with Image.open(safe_path(path)) as original:
            original.load()
            im = ImageOps.exif_transpose(original).convert("RGB")
            std = ImageStat.Stat(im).stddev
            pixels = np.asarray(im)
            white = float(np.all(pixels >= 250, axis=-1).mean())
            black = float(np.all(pixels <= 5, axis=-1).mean())
            flags = []
            if max(std) == 0:
                flags.append("SOLID_IMAGE")
            elif max(std) < RULES["near_solid_max_channel_std"]:
                flags.append("NEAR_SOLID_IMAGE")
            if max(white, black) >= RULES["near_white_or_black_fraction"] and not flags:
                flags.append("NEAR_BLANK_IMAGE")
            if min(im.size) < RULES["short_side"]:
                flags.append("TOO_SMALL")
            result.update(
                width=im.width,
                height=im.height,
                rgb_std=std,
                white_fraction=white,
                black_fraction=black,
                flags=flags,
            )
    except (OSError, ValueError) as exc:
        result.update(flags=["DECODE_FAILED"], error=str(exc))
    return result


def _render(plan, records, folder, target):
    public = [{k: v for k, v in r.items() if k != "label"} for r in records]
    priority = {
        "DECODE_FAILED": 0,
        "SOLID_IMAGE": 1,
        "NEAR_SOLID_IMAGE": 2,
        "NEAR_BLANK_IMAGE": 3,
        "TOO_SMALL": 4,
    }
    public.sort(key=lambda r: (min((priority[f] for f in r["flags"]), default=5), r["id"]))
    for row in public:
        row["image_url"] = Path(os.path.relpath(row["image"], safe_path(target))).as_posix()
    payload = json.dumps(
        dict(cohort=plan["cohort"], packet_fingerprint=plan["packet_fingerprint"], items=public),
        ensure_ascii=False,
    ).replace("<", chr(92) + "u003c")
    template = files("fakeddit_v3").joinpath("web/image_review.html").read_text()
    (folder / "index.html").write_text(template.replace("__PACKET__", payload), encoding="utf-8")


def refresh_gallery(packet, output):
    """New rendering from a sealed scan; preserve packet identity and all decisions."""
    packet = safe_path(packet)
    verify_files(packet)
    plan = read_json(packet / "plan.json")
    records = read_json(packet / "records.json")
    with exclusive_output(output) as out:
        write_json(out / "plan.json", plan)
        write_json(out / "records.json", records)
        write_json(out / "scan_report.json", read_json(packet / "scan_report.json"))
        write_json(
            out / "render_source.json",
            dict(packet=str(packet), checksums_sha256=file_hash(packet / "checksums.json")),
        )
        _render(plan, records, out, output)
        seal_files(out)
    return dict(packet_fingerprint=plan["packet_fingerprint"], images_rescanned=0, dataset_changed=False)


def scan(dataset, output, *, support_plan=None):
    dataset = safe_path(dataset)
    manifest = read_json(dataset / "manifest.json")
    roles = {}
    if manifest.get("validate_roles"):
        spec = manifest["validate_roles"]
        path = safe_path(dataset / spec["file"])
        if not path.is_relative_to(dataset) or file_hash(path) != spec["sha256"]:
            raise ValueError("Frozen role identity mismatch")
        roles = read_json(path)
    support = {}
    if support_plan:
        frozen = read_json(support_plan)
        if frozen["cohort"] != manifest["cohort_fingerprint"]:
            raise ValueError("Support plan cohort mismatch")
        for task, seeds in frozen["support"].items():
            for seed, ids in seeds.items():
                for key in ids:
                    support.setdefault(key, {}).setdefault(task, []).append(int(seed))
    records = []
    # Only these two explicit readers exist; never follow test or original TSV paths.
    with exclusive_output(output) as out:
        for split in ["train", "dev"]:
            rows, labels, _ = read_split(dataset, split)
            for n, (row, label) in enumerate(zip(rows, labels, strict=True)):
                if type(label["label"]) is not int or label["label"] not in range(6):
                    raise ValueError("Invalid source label")
                stats = inspect_image(row["image"])
                if stats["image_sha256"] != row["image_sha256"]:
                    raise ValueError("Cohort image bytes changed: " + row["id"])
                count = word_count(row["text"], manifest.get("word_rule", "english_words_v2"))
                if count < 5:
                    raise ValueError("Parent cohort violates minimum5 words: " + row["id"])
                records.append(
                    dict(
                        id=row["id"],
                        split=split,
                        role=roles.get(row["id"], split),
                        title=row["text"],
                        word_count=count,
                        image=str(safe_path(row["image"])),
                        label=label["label"],
                        support_use=support.get(row["id"], {}),
                        **stats,
                    )
                )
                if (n + 1) % 1000 == 0:
                    print("Image review scan", split, n + 1, flush=True)
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("Duplicate sample ID")
        identity = dict(
            cohort=manifest["cohort_fingerprint"],
            rules=RULES,
            ordered_images=[dict(id=r["id"], sha256=r["image_sha256"], flags=r["flags"]) for r in records],
        )
        fingerprint = digest(identity)
        plan = dict(
            version="image-quality-review-v1",
            dataset=str(dataset),
            cohort=manifest["cohort_fingerprint"],
            packet_fingerprint=fingerprint,
            identity=identity,
            test_opened=False,
            automatic_exclusion=False,
            support_plan=str(safe_path(support_plan)) if support_plan else None,
        )
        write_json(out / "plan.json", plan)
        write_json(out / "records.json", records)
        _render(plan, records, out, output)
        report = dict(
            samples=len(records),
            flagged=sum(bool(r["flags"]) for r in records),
            flag_counts=dict(Counter(f for r in records for f in r["flags"])),
            labels_shown=False,
            predictions_shown=False,
            dataset_changed=False,
            test_opened=False,
        )
        write_json(out / "scan_report.json", report)
        seal_files(out)
    return report


def proposal(packet, decisions_file, output):
    """Validate reviewed IDs/hashes; emit counts and affected support, without applying."""
    packet = safe_path(packet)
    verify_files(packet)
    plan = read_json(packet / "plan.json")
    choices = read_json(decisions_file)
    if (
        choices.get("version") != "image-quality-decisions-v1"
        or not isinstance(choices.get("reviewer"), str)
        or not choices["reviewer"].strip()
        or choices.get("packet_fingerprint") != plan["packet_fingerprint"]
        or choices.get("cohort") != plan["cohort"]
        or not isinstance(choices.get("decisions"), list)
    ):
        raise ValueError("Reviewer and matching packet/cohort required")
    if read_json(Path(plan["dataset"]) / "manifest.json")["cohort_fingerprint"] != plan["cohort"]:
        raise ValueError("Source cohort changed")
    for split in ["train", "dev"]:
        read_split(plan["dataset"], split)  # Verify current manifest and both sidecar checksums.
    rows = read_json(packet / "records.json")
    lookup = {r["id"]: r for r in rows}
    seen = set()
    reviewed = []
    for choice in choices.get("decisions", []):
        key = choice.get("id")
        if key not in lookup or key in seen or choice.get("decision") not in DECISIONS:
            raise ValueError("Unknown/duplicate ID or decision")
        row = lookup[key]
        seen.add(key)
        if (
            choice.get("image_sha256") != row["image_sha256"]
            or file_hash(row["image"]) != row["image_sha256"]
        ):
            raise ValueError("Review image identity mismatch")
        if choice["decision"] == "exclude" and choice.get("reason") not in REASONS:
            raise ValueError("Exclusion requires an explicit permitted reason")
        reviewed.append({**choice, "reviewer": choices["reviewer"].strip()})
    excluded = {r["id"] for r in reviewed if r["decision"] == "exclude"}
    counts = {
        split: dict(
            before={str(c): sum(r["split"] == split and r["label"] == c for r in rows) for c in range(6)},
            after={
                str(c): sum(r["split"] == split and r["label"] == c and r["id"] not in excluded for r in rows)
                for c in range(6)
            },
        )
        for split in ["train", "dev"]
    }
    report = dict(
        version="image-quality-exclusion-proposal-v1",
        cohort=plan["cohort"],
        dry_run=True,
        reviewed=len(reviewed),
        excluded=len(excluded),
        unreviewed=len(rows) - len(seen),
        needs_review=sum(r["decision"] == "needs_review" for r in reviewed),
        counts=counts,
        support_impacts=[
            dict(id=r["id"], support_use=r["support_use"])
            for r in rows
            if r["id"] in excluded and r["support_use"]
        ],
        keep_ids=[r["id"] for r in rows if r["id"] not in excluded],
        exclude_ids=sorted(excluded),
        samples_replaced=0,
        dataset_changed=False,
        test_opened=False,
        current_artifacts_unchanged=True,
        new_cohort_and_features_required_if_applied=bool(excluded),
        ready_to_apply=False,
        note="Proposal only. Unreviewed IDs retained provisionally; no silent quota refill, role change or reuse of old protocol.",
    )
    with exclusive_output(output) as out:
        write_json(out / "proposal.json", report)
        write_json(out / "reviewed_decisions.json", reviewed)
        seal_files(out)
    return report
