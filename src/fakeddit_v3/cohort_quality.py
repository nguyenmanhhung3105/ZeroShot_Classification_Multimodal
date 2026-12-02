"""Versioned train/dev quality revision; never reads test or silently refills quotas."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from .common import digest, exclusive_output, file_hash, read_json, safe_path, seal_files, write_json
from .dataset import SPACED_LETTERS, WORD_PATTERN, image_identity, read_split, word_audit
from .evaluation import partition_validate


def revise_quality(config, output):
    if config.get("version") != "fakeddit_quality_v1" or config.get("word_rule") != "english_words_v2":
        raise ValueError("Explicit quality revision and word rule required")
    if config.get("splits") != ["train", "dev"] or config.get("min_words") != 5:
        raise ValueError("Only train/dev with minimum five words allowed; test stays closed")
    if config.get("replacement_policy") != "no_refill":
        raise ValueError("No silent replacements or quota changes")
    source = safe_path(config["source"])
    parent = read_json(source / "manifest.json")
    if parent["cohort_fingerprint"] != config["parent_cohort_fingerprint"]:
        raise ValueError("Parent cohort fingerprint mismatch")
    exclusions = {}
    for item in config.get("image_exclusions", []):
        if item["id"] in exclusions or item["reason"] != "NON_CONTENT_AD_IMAGE":
            raise ValueError("Invalid or duplicate reviewed exclusion")
        if file_hash(item["evidence_file"]) != item["evidence_sha256"]:
            raise ValueError("Reviewed exclusion evidence changed")
        exclusions[item["id"]] = item
    found_exclusions = set()
    changes, rejects, counts = [], [], {}
    split_files = {}
    original_roles = None
    with exclusive_output(output) as stage:
        for split in config["splits"]:
            rows, labels, _ = read_split(source, split)
            if split == "dev":
                original_roles = partition_validate(
                    [{**r, "label": y["label"]} for r, y in zip(rows, labels, strict=True)]
                )
            before, after = Counter(), Counter()
            folder = stage / split
            folder.mkdir()
            with (folder / "samples.jsonl").open("w") as sf, (folder / "labels.jsonl").open("w") as lf:
                for row, label in zip(rows, labels, strict=True):
                    before[label["label"]] += 1
                    audit = word_audit(row["text"])
                    reasons = []
                    if audit["count"] < 5:
                        reasons.append("TITLE_LT_5_WORDS_V2")
                    if row["id"] in exclusions:
                        reasons.append(exclusions[row["id"]]["reason"])
                        found_exclusions.add(row["id"])
                    image = safe_path(row["image"])
                    try:
                        identity = image_identity(image)
                    except (OSError, ValueError) as error:
                        raise ValueError(f"Parent image cannot be verified: {row['id']}") from error
                    if any(row[k] != v for k, v in identity.items()):
                        raise ValueError(f"Parent image changed: {row['id']}")
                    record = dict(id=row["id"], split=split, label=label["label"], word_audit=audit)
                    if audit["raw_count"] != audit["count"]:
                        changes.append(record)
                    if reasons:
                        rejects.append({**record, "reasons": reasons, "source_row": row["source_row"]})
                        continue
                    relative = Path("images") / row["id"][:2] / (row["id"] + ".jpg")
                    destination = stage / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if shutil.disk_usage(stage).free < image.stat().st_size + config.get(
                        "reserve_bytes", 5 * 1024**3
                    ):
                        raise ValueError("Disk reserve insufficient; no partial cohort published")
                    shutil.copy2(image, destination)
                    row.update(
                        word_count=audit["count"],
                        word_rule=config["word_rule"],
                        image=str(safe_path(output) / relative),
                        image_relative=str(relative),
                    )
                    sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    lf.write(json.dumps(label) + "\n")
                    after[label["label"]] += 1
            counts[split] = dict(
                before=dict(before), after=dict(after), removed=sum(before.values()) - sum(after.values())
            )
            split_files[split] = {
                name: file_hash(folder / name) for name in ["samples.jsonl", "labels.jsonl"]
            }
        if found_exclusions != set(exclusions):
            raise ValueError("Reviewed exclusion ID missing from authorized train/dev")
        rejected_ids = {r["id"] for r in rejects if r["split"] == "dev"}
        roles = {k: v for k, v in original_roles.items() if k not in rejected_ids}
        write_json(stage / "validate_roles.json", roles)
        report = dict(
            counts=counts,
            changed_word_counts=changes,
            rejections=rejects,
            test_opened=False,
            replacements=0,
            quota_refilled=False,
            roles_preserved_from_parent=True,
            data_content_rewritten=False,
        )
        write_json(stage / "audit.json", report)
        with (stage / "rejections.jsonl").open("w") as f:
            for item in rejects:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest = dict(
            version=config["version"],
            cohort=config["cohort"],
            config=config,
            synthetic=parent["synthetic"],
            word_pattern=WORD_PATTERN,
            word_rule=config["word_rule"],
            spaced_letter_pattern=SPACED_LETTERS,
            normalization="inherited unchanged",
            dedup="parent groups preserved; no added rows",
            split_files=split_files,
            selection=dict(replacement="no_refill", splits=["train", "dev"]),
            validate_roles=dict(file="validate_roles.json", sha256=file_hash(stage / "validate_roles.json")),
            parent_cohort_fingerprint=parent["cohort_fingerprint"],
            test_opened=False,
            study_ready=False,
            note="Counts changed explicitly; old caches refused. Test revision pending.",
        )
        manifest["cohort_fingerprint"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        seal_files(stage)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = revise_quality(read_json(args.config), args.output)
    print(json.dumps(result["counts"], indent=2))
