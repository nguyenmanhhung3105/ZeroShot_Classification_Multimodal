"""Prepare 30 unlabelled relation-review items; no model or image decoding."""

import argparse
from pathlib import Path

from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import read_split


def prepare(dataset, output):
    rows, labels, manifest = read_split(dataset, "dev")
    spec = manifest["validate_roles"]
    roles_path = Path(dataset) / spec["file"]
    if file_hash(roles_path) != spec["sha256"]:
        raise ValueError("Frozen role mismatch")
    roles = read_json(roles_path)
    selected = []
    for label in range(6):
        candidates = [
            r
            for r, y in zip(rows, labels, strict=True)
            if y["label"] == label and roles[r["id"]] == "dev_model"
        ]
        if len(candidates) < 3:
            raise ValueError("Insufficient review quota; no silent replacement")
        selected.extend(sorted(candidates, key=lambda r: digest(["evidence-pilot-v1", r["id"]]))[:3])
    selected.sort(key=lambda r: digest(["relation-review-v1", r["id"]]))
    if len({r["group_id"] for r in selected}) != 18:
        raise ValueError("Review groups overlap; inspect selection instead of replacing samples")
    pairs = [(r, r, "original") for r in selected]
    groups = []
    for i in range(0, 12, 2):
        a, b = selected[i : i + 2]
        pairs.extend([(a, b, "crossed"), (b, a, "crossed")])
        groups.append([a["id"], b["id"]])
    packet, mapping = [], []
    for image, title, origin in pairs:
        item_id = digest(["relation-review-v1", image["id"], title["id"]])[:16]
        if file_hash(image["image"]) != image["image_sha256"]:
            raise ValueError("Image hash mismatch")
        packet.append(
            dict(
                item_id=item_id,
                image_relative=str(Path(image["image"]).relative_to(Path(dataset).resolve())),
                original_title=title["text"],
                visible_claim_support=None,
                figurative_connection=None,
                external_context_required=None,
                visible_observation_summary=None,
                reviewer=None,
                review_status="not_started",
            )
        )
        mapping.append(dict(item_id=item_id, image_id=image["id"], title_id=title["id"], origin=origin))
    packet.sort(key=lambda r: digest(["blind-order-v1", r["item_id"]]))
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                version="relation-review-packet-v1",
                cohort=manifest["cohort_fingerprint"],
                source_dataset=str(Path(dataset).resolve()),
                role="dev_model",
                review_items=30,
                unique_images=18,
                original_pairs=18,
                crossed_pairs=12,
                complete_quadruple_groups=groups,
                stratification="three original source samples per six-way class, labels hidden from review packet",
                models_loaded=False,
                images_decoded=0,
                metadata_and_image_hashes_accessed=True,
                model_predictions_shown=False,
                fakeddit_labels_shown=False,
                annotations_completed=False,
                used_for_training=False,
                test_opened=False,
            ),
        )
        write_json(stage / "review_packet.json", packet)
        write_json(stage / "source_mapping_for_audit_only.json", mapping)
        write_json(
            stage / "annotation_guide.json",
            dict(
                visible_claim_support=["supported", "partially_supported", "not_supported", "uncertain"],
                figurative_connection=["present", "absent", "uncertain"],
                external_context_required=["yes", "no", "uncertain"],
                rules=[
                    "Judge only visually checkable claims; quantities/provenance may need external context.",
                    "A figurative connection may be meaningful even without literal support.",
                    "Do not assume original pairs match or crossed pairs are Fake.",
                    "Do not view source mapping, Fakeddit labels or model outputs before annotation.",
                    "Record uncertainty; do not invent object identity, image edits, dates or bot origin.",
                    "These relation attributes do not replace six-way labels.",
                ],
            ),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.output)
