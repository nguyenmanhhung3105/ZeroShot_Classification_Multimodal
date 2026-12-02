"""Audit bounded source/image provenance and prepare support; never run test predictions."""

import argparse
import csv
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from jsonschema import Draft202012Validator

from fakeddit_v3.common import (
    SEEDS,
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.dataset import SOURCES, image_identity, normalize_title, word_count
from fakeddit_v3.evaluation import partition_validate, select_support


def audit(dataset, output, context_audit):
    dataset = Path(dataset).resolve()
    verify_files(dataset)
    manifest = read_json(dataset / "manifest.json")
    schemas = Path(__file__).resolve().parents[1] / "src/fakeddit_v3/schemas"
    Draft202012Validator(read_json(schemas / "balanced.json")).validate(manifest)
    assert manifest["cohort_fingerprint"] == digest(
        {k: v for k, v in manifest.items() if k != "cohort_fingerprint"}
    )
    basic = read_json(schemas / "dataset.json")["$defs"]
    sample_validator = Draft202012Validator(basic["sample"])
    label_validator = Draft202012Validator(basic["label"])
    context = manifest["context_audit"]
    assert isinstance(context, dict) and context["context_length"] == 77
    assert file_hash(context_audit) == context["audit_sha256"]
    token_audit = read_json(context_audit)
    assert token_audit["tokenizer_files"] == context["tokenizer_files"]
    assert token_audit["plan_fingerprint"] == manifest["selection"]["parent_plan_fingerprint"]
    seen_ids = set()
    seen_text = set()
    seen_pixels = set()
    counts = Counter()
    all_rows = {}
    sources = {}
    quota = manifest["selection"]["quota_per_class_per_split"]
    for split in SOURCES:
        rows = []
        with (
            (dataset / split / "samples.jsonl").open(encoding="utf-8") as samples,
            (dataset / split / "labels.jsonl").open(encoding="utf-8") as labels,
        ):
            for a, b in zip_longest(samples, labels):
                assert a is not None and b is not None, "Sidecar length mismatch"
                r, y = json.loads(a), json.loads(b)
                sample_validator.validate(r)
                label_validator.validate(y)
                assert r["id"] == y["id"] and r["split"] == y["split"] == split
                assert not {"label", "source_label", "6_way_label", "truth"} & r.keys()
                assert r["text"] == normalize_title(r["raw_title"])
                assert (
                    r["word_count"]
                    == word_count(r["text"], manifest["selection"].get("word_rule", "english_words_v1"))
                    >= 5
                )
                assert r["text_sha256"] == digest(r["text"])
                assert r["context_token_count"] <= 77
                assert token_audit["counts"][r["id"]] == r["context_token_count"]
                assert r["id"] not in seen_ids and r["text"].casefold() not in seen_text
                seen_ids.add(r["id"])
                seen_text.add(r["text"].casefold())
                path = (dataset / r["image_relative"]).resolve()
                assert path.is_relative_to(dataset) and path == Path(r["image"]).resolve()
                identity = image_identity(path)
                for k, v in identity.items():
                    assert r[k] == v, (r["id"], k)
                assert r["pixel_sha256"] not in seen_pixels
                seen_pixels.add(r["pixel_sha256"])
                counts[f"{split}:{y['label']}"] += 1
                rows.append({**r, "label": y["label"]})
        assert all(counts[f"{split}:{y}"] == quota for y in range(6))
        all_rows[split] = rows
        source = manifest["selection"]["sources"][split]
        assert Path(source["path"]).name == SOURCES[split]
        assert file_hash(source["path"]) == source["sha256"]
        expected = {r["source_row"]: r for r in rows}
        found = set()
        with Path(source["path"]).open(encoding="utf-8-sig", newline="") as stream:
            for number, raw in enumerate(csv.DictReader(stream, delimiter="\t"), 2):
                r = expected.get(number)
                if r is None:
                    continue
                assert r["id"] == raw["id"] and r["label"] == int(raw["6_way_label"])
                assert r["raw_title"] == raw["clean_title"] and r["source_sha256"] == source["sha256"]
                found.add(r["id"])
                if len(found) == len(rows):
                    break
        assert found == {r["id"] for r in rows}
        sources[split] = dict(verified=len(found), sha256=source["sha256"])
        print(split, len(rows), "source/image/context/sidecar checks passed", flush=True)
    support = {str(s): select_support(all_rows["train"], 64, s) for s in SEEDS}
    roles = partition_validate(all_rows["dev"])
    report = dict(
        status="passed",
        cohort=manifest["cohort"],
        cohort_fingerprint=manifest["cohort_fingerprint"],
        samples=len(seen_ids),
        counts=dict(counts),
        sources=sources,
        unique_pixels=len(seen_pixels),
        unique_titles=len(seen_text),
        context_limit=77,
        sidecar_schema="passed",
        images_fully_decoded=True,
        support_per_seed=384,
        seeds=SEEDS,
        support_union=len(set(i for ids in support.values() for i in ids)),
        dev_role_counts=dict(Counter(roles.values())),
        metadata_preparation_only=True,
        model_loaded=False,
        test_evaluated=False,
        scientific_metrics=None,
        study_ready=False,
        note="Data/support preparation complete; zero-shot prompt bank/method and final protocol still need locking.",
    )
    with exclusive_output(output) as stage:
        write_json(stage / "report.json", report)
        write_json(stage / "support.json", support)
        write_json(stage / "validate_roles.json", roles)
        seal_files(stage)
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run this audit without Python -O; verification assertions must be enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context-audit", required=True)
    args = parser.parse_args()
    audit(args.dataset, args.output, args.context_audit)
