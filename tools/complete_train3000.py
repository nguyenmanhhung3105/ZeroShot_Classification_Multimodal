"""Append one source-verified Satire pair; preserve dev and old artifacts."""

import json
import os
import shutil
from collections import Counter
from pathlib import Path

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import image_identity, read_split, word_count

parent = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v34_dev3000")
output = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v35_train_dev3000")
plan = read_json("data/sources/fakeddit_v3/balanced500_ctx77_v32/plan.json")
row = next(r for r in plan["buckets"]["train:1"] if r["id"] == "di2c9c")
image = Path(row["reuse"]["path"])
identity = image_identity(image)
assert identity["image_sha256"] == row["reuse"]["image_sha256"]
assert word_count(row["text"], "english_words_v2") >= 5 and row["context_token_count"] <= 77
allrows = []
for split in ["train", "dev"]:
    allrows.extend(read_split(parent, split)[0])
for key, value in [
    ("id", row["id"]),
    ("text_sha256", digest(row["text"])),
    *[(k, identity[k]) for k in ["pixel_sha256", "image_sha256"]],
]:
    assert value not in {r[key] for r in allrows}, key
with exclusive_output(output) as stage:
    manifest = read_json(parent / "manifest.json")
    split_files = {}
    for split in ["train", "dev"]:
        rows, labels, _ = read_split(parent, split)
        if split == "train":
            rows.append(
                {
                    **{k: v for k, v in row.items() if k not in ["reuse", "label", "url"]},
                    **identity,
                    "image": str(image),
                    "group_id": digest([row["text"].casefold(), identity["pixel_sha256"]]),
                    "text_sha256": digest(row["text"]),
                    "word_rule": "english_words_v2",
                    "status": "accepted",
                }
            )
            labels.append(dict(id=row["id"], split="train", label=1))
        assert Counter(y["label"] for y in labels) == Counter({c: 500 for c in range(6)})
        (stage / split).mkdir()
        with (
            (stage / split / "samples.jsonl").open("w") as sf,
            (stage / split / "labels.jsonl").open("w") as lf,
        ):
            for r, y in zip(rows, labels, strict=True):
                rel = Path("images") / r["id"][:2] / (r["id"] + ".jpg")
                dest = stage / rel
                dest.parent.mkdir(exist_ok=True, parents=True)
                os.link(r["image"], dest)
                sf.write(
                    json.dumps(
                        {**r, "image": str(output.resolve() / rel), "image_relative": str(rel)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.write(json.dumps(y) + "\n")
        split_files[split] = {n: file_hash(stage / split / n) for n in ["samples.jsonl", "labels.jsonl"]}
    shutil.copy2(parent / "validate_roles.json", stage / "validate_roles.json")
    manifest.update(
        version="fakeddit_train_dev_refill_v35",
        cohort="fakeddit_quality_train_dev3000_v3.5",
        parent_cohort_fingerprint=manifest["cohort_fingerprint"],
        split_files=split_files,
        study_ready=False,
    )
    manifest.pop("cohort_fingerprint")
    manifest["cohort_fingerprint"] = digest(manifest)
    write_json(stage / "manifest.json", manifest)
    write_json(
        stage / "audit.json",
        dict(
            train=3000,
            dev=3000,
            added_train=row,
            visual_review="Codex viewed full image: illustrated title artwork, no provider placeholder; source label retained",
            test_opened=False,
            new_encodings=0,
        ),
    )
    seal_files(stage)
print(output, manifest["cohort_fingerprint"])
