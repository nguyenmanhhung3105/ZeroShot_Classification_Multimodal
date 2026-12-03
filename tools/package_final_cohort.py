"""Package 3000/3000/3000 with two quality-only source test replacements."""

import json
import os
import shutil
from collections import Counter
from pathlib import Path

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import image_identity, word_count

parent = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v35_train_dev3000")
oldtest = Path("data/sources/fakeddit_v3/balanced500_ctx77_v32")
out = Path("data/sources/fakeddit_v3/balanced_ctx77_quality_v36_final9000")
added = read_json("artifacts/fakeddit_v3/acquisition/test_refill_images/receipts.json")
removed = {"72wq1p", "dorrk4u"}
seen = {}
counts = {}
with exclusive_output(out) as stage:
    manifest = read_json(parent / "manifest.json")
    split_files = {}
    for split in ["train", "dev", "test"]:
        source = oldtest if split == "test" else parent
        labels = [json.loads(line) for line in (source / split / "labels.jsonl").open()]
        rows = [json.loads(line) for line in (source / split / "samples.jsonl").open()]
        pairs = [
            (r, y, source / r["image_relative"])
            for r, y in zip(rows, labels, strict=True)
            if split != "test" or r["id"] not in removed
        ]
        if split == "test":
            for r in added:
                identity = image_identity(r["local_image"])
                row = {
                    **{
                        k: v
                        for k, v in r.items()
                        if k not in ["reuse", "label", "url", "receipt", "local_image"]
                    },
                    "group_id": digest([r["text"].casefold(), r["pixel_sha256"]]),
                    "text_sha256": digest(r["text"]),
                    "word_count": word_count(r["text"], "english_words_v2"),
                    "word_rule": "english_words_v2",
                    "status": "accepted",
                }
                pairs.append((row, dict(id=r["id"], split="test", label=r["label"]), Path(r["local_image"])))
        assert Counter(y["label"] for r, y, p in pairs) == Counter({i: 500 for i in range(6)})
        (stage / split).mkdir()
        counts[split] = len(pairs)
        with (
            (stage / split / "samples.jsonl").open("w") as sf,
            (stage / split / "labels.jsonl").open("w") as lf,
        ):
            for r, y, p in pairs:
                assert word_count(r["text"], "english_words_v2") >= 5 and r["context_token_count"] <= 77
                for kind, value in [
                    ("id", r["id"]),
                    ("text", r["text"].casefold()),
                    ("pixels", r["pixel_sha256"]),
                ]:
                    assert (kind, value) not in seen, (kind, r["id"])
                    seen[(kind, value)] = r["id"]
                assert file_hash(p) == r["image_sha256"]
                rel = Path("images") / r["id"][:2] / (r["id"] + ".jpg")
                dest = stage / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(p, dest)
                sf.write(
                    json.dumps(
                        {**r, "image": str(out.resolve() / rel), "image_relative": str(rel)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.write(json.dumps(y) + "\n")
        split_files[split] = {n: file_hash(stage / split / n) for n in ["samples.jsonl", "labels.jsonl"]}
    shutil.copy2(parent / "validate_roles.json", stage / "validate_roles.json")
    manifest.update(
        version="fakeddit_final_quality_v36",
        cohort="fakeddit_quality_final9000_v3.6",
        split_files=split_files,
        parent_cohort_fingerprint=manifest["cohort_fingerprint"],
        study_ready=False,
        note="3000 per official split. Test input quality audited; no predictions. New caches and locked final runner required.",
    )
    manifest.pop("cohort_fingerprint")
    manifest["cohort_fingerprint"] = digest(manifest)
    write_json(stage / "manifest.json", manifest)
    write_json(
        stage / "audit.json",
        dict(
            counts=counts,
            test_removed=sorted(removed),
            test_added=[r["id"] for r in added],
            all_classes_per_split=500,
            duplicates=0,
            visual_review="Codex viewed both replacement images; no provider placeholder; labels unchanged",
            test_predictions_executed=False,
        ),
    )
    seal_files(stage)
print("FINAL", counts, manifest["cohort_fingerprint"])
