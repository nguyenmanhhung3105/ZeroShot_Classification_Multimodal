"""Legacy prompt reference on current dev/cache, without legacy cohort, cascade or StatA."""

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fakeddit_v3.common import digest, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.study import _publish
from fakeddit_v3.workflow import feature_block


def encode_bank(encoder, bank):
    if list(bank) != list("012345") or len({len(v) for v in bank.values()}) != 1 or not bank["0"]:
        raise ValueError("Six ordered classes with equal nonzero prompt counts required")
    texts = [t for group in bank.values() for t in group]
    vectors = np.concatenate([unit(encoder.encode_texts(texts[i : i + 4])) for i in range(0, len(texts), 4)])
    return vectors.reshape(6, len(bank["0"]), -1)


def score_variants(v, t, banks):
    def score(x, p):
        return np.einsum("nd,cpd->ncp", x, p).mean(-1)

    def soft(x):
        x = x - x.max(1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(1, keepdims=True)

    images = dict(
        v1=score(v, banks["v1_image"]),
        old4=score(v, banks["old_image"]),
        old3=score(v, banks["old_image"][:, :3]),
    )
    titles = dict(v1=score(t, banks["v1_title"]), old=score(t, banks["old_title"]))
    result = {
        "v1_image": images["v1"],
        "old_image4": images["old4"],
        "old_image3": images["old3"],
        "v1_title": titles["v1"],
        "old_title": titles["old"],
    }
    for key, image in images.items():
        title = titles["v1" if key == "v1" else "old"]
        result[key + "_raw50"] = 0.5 * image + 0.5 * title
        result[key + "_prob75"] = 0.75 * soft(100 * image) + 0.25 * soft(25 * title)
    return result


def run(output, *, dataset, cache, runtime_lock, legacy_profile, v1_bank):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile, current = read_json(legacy_profile), read_json(v1_bank)
    banks_text = dict(
        old_image=profile["image_prompts"]["6way"]["legacy"],
        old_title=profile["text_prompts"]["6way"],
        v1_image={str(c["label"]): [p["image"] for p in c["pairs"]] for c in current["classes"]},
        v1_title={str(c["label"]): [p["title"] for p in c["pairs"]] for c in current["classes"]},
    )
    plan = dict(
        purpose="legacy_prompt_reference_not_legacy_method_reproduction",
        banks=banks_text,
        legacy_source_sha256=file_hash(legacy_profile),
        v1_bank_sha256=file_hash(v1_bank),
        note="Legacy prompts previously selected on old dev; reference only. Same current query/features. Old image 4/class and first-3 matched-budget control; titles 3/class. No relation/cascade/StatA.",
        test_enabled=False,
        image_encoding=False,
        label_fitting=False,
        prompt_selection_after_metrics=False,
    )
    write_json(output / "plan.json", plan)
    write_json(output / "status.json", dict(status="running"))
    block = feature_block(dataset, cache, "dev", role="dev_model")
    encoder = MetaCLIPEncoder(read_json(runtime_lock), device="cpu")
    identity = read_json(Path(cache) / "metadata.json")["identity"]["encoder"]
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
        if encoder.metadata[key] != identity[key]:
            raise ValueError("Query/prompt backbone semantic identity mismatch: " + key)
    if len(block["ids"]) != 1500:
        raise ValueError("Expected same 1500-query dev role")
    print("Frozen CPU encoder: encode 78 prompt strings; reuse current GPU query cache", flush=True)
    banks = {name: encode_bank(encoder, bank) for name, bank in banks_text.items()}
    assert not encoder.model.training and all(not p.requires_grad for p in encoder.model.parameters())
    write_json(output / "encoder.json", encoder.metadata)
    del encoder
    np.savez_compressed(output / "prompts.npz", **banks)
    write_json(output / "ids.json", block["ids"])
    write_json(output / "labels.json", block["labels"].tolist())
    report = {}
    run_id = output.name
    for name, scores in score_variants(block["v"], block["t"], banks).items():
        assert scores.shape == (1500, 6) and np.isfinite(scores).all()
        m = metrics(block["labels"], scores.argmax(1))
        folder = output / name
        folder.mkdir()
        np.savez_compressed(folder / "scores.npz", scores=scores)
        write_json(folder / "metrics.json", m)
        write_json(folder / "predicted_counts.json", np.bincount(scores.argmax(1), minlength=6).tolist())
        with (folder / "predictions.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["id", "label", "prediction"])
            writer.writerows(
                zip(block["ids"], block["labels"].tolist(), scores.argmax(1).tolist(), strict=True)
            )
        seal_files(folder)
        _publish(
            folder,
            Path("results/zero_shot") / ("prompt_trial_" + name) / "dev_n1500" / run_id,
            {k: output / k for k in ["plan.json", "encoder.json", "ids.json", "labels.json"]},
            dict(
                method=name,
                n=1500,
                mean=m["macro_f1"],
                std=None,
                metrics=m,
                regime="posthoc_dev_prompt_reference",
                prompt_fingerprint=digest(banks_text),
            ),
        )
        report[name] = m
        print(name, m["macro_f1"], m["accuracy"], flush=True)
    write_json(
        output / "comparison.json",
        dict(
            methods=report,
            query_count=1500,
            test_evaluated=False,
            old_results_used=False,
            prompt_runtime="cpu",
            query_runtime="cuda",
            warning="Both v1 and old prompts re-encoded on CPU to control runtime differences; comparisons are exploratory dev, not held-out test.",
        ),
    )
    write_json(output / "status.json", dict(status="passed", run_id=run_id))
    seal_files(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="artifacts/fakeddit_v3/prompt_trials/legacy6way_"
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument("--dataset", default="data/sources/fakeddit_v3/balanced500_ctx77_v32")
    parser.add_argument("--cache", default="artifacts/fakeddit_v3/studies/20261129T194100Z_zs_v1/dev_cache")
    parser.add_argument("--runtime-lock", default="artifacts/fakeddit_v3/assets/runtime-lock.json")
    parser.add_argument(
        "--legacy-profile", default="archive/legacy_v2_20261129/configs/fakeddit_prompts.json"
    )
    parser.add_argument("--v1-bank", default="configs/fakeddit_v3/zeroshot_bank.json")
    args = parser.parse_args()
    run(
        args.output,
        dataset=args.dataset,
        cache=args.cache,
        runtime_lock=args.runtime_lock,
        legacy_profile=args.legacy_profile,
        v1_bank=args.v1_bank,
    )
