"""Bounded real occlusion pilot: six hash-selected dev samples, no test access."""

import argparse
import hashlib
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image

from fakeddit_v3.common import digest, file_hash, read_json, safe_path, seal_files, write_json
from fakeddit_v3.dataset import read_split
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.evidence import explain
from fakeddit_v3.models import load_head

# Reviewed after deterministic ID selection; changes invalidate this pilot revision.
SPAN_REVIEW = {
    "8klg54": ("cutting euthanasia rates", []),
    "ax7nwq": ("everything bagel", ["caligula"]),
    "8b6lia": ("long forgotten", []),
    "3umnoi": ("on fb", ["fiona from shrek"]),
    "enlk6rj": (None, ["raiders of the lost beer"]),
    "bi8yig": ("such people", ["no", "ussr"]),
}


def offsets(text, phrase):
    matches = list(re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))
    if len(matches) != 1:
        raise ValueError("Reviewed phrase offset is ambiguous")
    return matches[0].span()


@contextmanager
def pilot_output(output):
    """Preserve completed sample records on failure; never label them complete."""
    stage = safe_path(output)
    stage.mkdir(parents=True, exist_ok=False)
    try:
        yield stage
    except BaseException as error:
        write_json(
            stage / "failure.json",
            dict(
                status="failed",
                error=type(error).__name__ + ": " + str(error),
                test_opened=False,
                complete=False,
            ),
        )
        seal_files(stage)
        raise


def execute(dataset, study, output, runtime):
    study = Path(study)
    rows, labels, manifest = read_split(dataset, "dev")
    spec = manifest["validate_roles"]
    roles_path = Path(dataset) / spec["file"]
    if file_hash(roles_path) != spec["sha256"]:
        raise ValueError("Validate roles mismatch")
    roles = read_json(roles_path)
    chosen = []
    for c in range(6):
        pool = [
            r for r, y in zip(rows, labels, strict=True) if y["label"] == c and roles[r["id"]] == "dev_model"
        ]
        chosen.append(min(pool, key=lambda r: digest(["evidence-pilot-v1", r["id"]])))
    if {r["id"] for r in chosen} != set(SPAN_REVIEW):
        raise ValueError("Cohort differs from reviewed pilot")
    comparison = read_json(study / "few_evaluation/comparison.json")
    if comparison["test_opened"] is not False:
        raise ValueError("Only test-closed study supported")
    original = next(r for r in comparison["methods"]["fixed"]["runs"] if r["seed"] == 11)
    head = load_head(study / "few_evaluation" / original["artifact"])
    lock = read_json(runtime)
    cache_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for field in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if lock[field] != cache_encoder[field]:
            raise ValueError("Encoder/checkpoint identity mismatch")
    plan = dict(
        version="occlusion-micro-pilot-v3",
        ids=[r["id"] for r in chosen],
        seed=11,
        sample_count=6,
        maximum_classifier_calls=6 * 81,
        previous_failed_attempts=[
            "evidence_micro_v1_grayscale_fill_error",
            "evidence_micro_v2_palette_blur_error",
        ],
        combined_attempt_budget_upper_bound=1458,
        test_opened=False,
        configs=[
            dict(grid_size=4, mask_mode="mean"),
            dict(grid_size=4, mask_mode="blur"),
            dict(grid_size=2, mask_mode="mean"),
        ],
        span_review=SPAN_REVIEW,
        classifier=original["artifact"],
        cohort=manifest["cohort_fingerprint"],
        checkpoint_sha256=lock["checkpoint_sha256"],
        source={p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/evidence.py")]},
        warning="Six-sample engineering audit; not statistically validated explanation quality.",
    )
    torch.set_num_threads(4)
    with pilot_output(output) as stage:
        write_json(stage / "plan.json", plan)
        print("Load frozen encoder for six-sample real pilot", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        records = []
        for row in chosen:
            phrase, protect = SPAN_REVIEW[row["id"]]
            spans = [offsets(row["text"], phrase)] if phrase else None
            protected = [offsets(row["text"], p) for p in protect]
            image_features, text_features = {}, {}
            classifier_calls = 0

            def predictor(image, text, *, image_features=image_features, text_features=text_features):
                nonlocal classifier_calls
                classifier_calls += 1
                key = digest([image.size, hashlib.sha256(image.tobytes()).hexdigest()])
                if key not in image_features:
                    image_features[key] = encoder.encode_images([image])
                if text not in text_features:
                    text_features[text] = encoder.encode_texts([text])
                result = head.predict(image_features[key], text_features[text])
                return {k: v[0] if v is not None else None for k, v in result.items()}

            start = time.perf_counter()
            results = []
            with Image.open(row["image"]) as image:
                for config in plan["configs"]:
                    result = explain(
                        predictor,
                        image,
                        row["text"],
                        "en",
                        spans=spans,
                        protected_spans=protected,
                        budget=49,
                        seconds=600,
                        seed=11,
                        rules=dict(
                            version="margin-pilot-v1",
                            score_kind="fixed_rival_margin",
                            min_delta=0.1,
                            audit_passed=False,
                            **config,
                        ),
                    )
                    results.append(result)
            if classifier_calls > 81:
                raise ValueError("Sample intervention budget exceeded")
            record = dict(
                id=row["id"],
                text=row["text"],
                image_sha256=row["image_sha256"],
                classifier_calls=classifier_calls,
                encoder_image_calls=len(image_features),
                encoder_text_calls=len(text_features),
                results=results,
                latency_seconds=time.perf_counter() - start,
            )
            records.append(record)
            write_json(stage / (row["id"] + ".json"), record)
            print(
                f"Pilot {row['id']} completed: {classifier_calls} classifier calls, {record['latency_seconds']:.1f}s",
                flush=True,
            )
        write_json(
            stage / "summary.json",
            dict(
                samples=6,
                classifier_calls=sum(r["classifier_calls"] for r in records),
                test_opened=False,
                evidence_audit_passed=False,
                reasons="Real perturbation pilot; thresholds and stability not validated",
            ),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runtime", default="artifacts/fakeddit_v3/assets/runtime-lock.json")
    args = parser.parse_args()
    execute(args.dataset, args.study, args.output, args.runtime)
