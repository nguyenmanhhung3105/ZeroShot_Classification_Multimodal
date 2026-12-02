"""Bounded native text encoding after paper review;12 old canaries +36 new prompts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.binary import group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import binary_metrics_from_six, metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import build_prototypes, load_prototypes, validate_bank


def score(v, t, p, task, kind):
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    if task == "2way":
        ai, at = group_anchors(ai), group_anchors(at)
    if kind == "unit_mean":
        return 0.75 * (v @ ai.T) + 0.25 * (t @ at.T)
    si, st = [np.einsum("nd,cpd->ncp", q, p[k]).mean(-1) for q, k in [(v, "image"), (t, "title")]]
    if task == "2way":
        si, st = [np.column_stack([a[:, 0], a[:, 1:].mean(1)]) for a in [si, st]]
    return 0.75 * si + 0.25 * st


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    bank_path = Path("configs/fakeddit_v3/zeroshot_bank_taxonomy_v4.json")
    bank = read_json(bank_path)
    validate_bank(bank)
    oldbank = read_json(study / "bank.json")
    old = load_prototypes(study / "prototypes", oldbank)
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    original = old["metadata"]["identity"]["encoder"]
    for k in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
        if lock[k] != original[k]:
            raise ValueError("Native text encoder contract mismatch")
    torch.set_num_threads(4)
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                bank=bank,
                bank_sha256=file_hash(bank_path),
                code_sha256=file_hash(__file__),
                task=["2way", "6way"],
                new_prompt_texts=36,
                old_canary_texts=12,
                new_image_encodings=0,
                labels_used_for_fit=False,
                test_opened=False,
                image_preprocessing_parity="Not established: oldcache Pillow13 vs current10.2; no new images encoded.",
                text_parity="Must pass12 original prompt numerical canaries before encoding36 new prompts.",
                selection="Fixed .75image/.25title,unitmean and mean-score controls; no train/dev-label hyperparameter selection.",
                history="Exploratory after reused dev audits, not independent test.",
            ),
        )
        print("Load existing native checkpoint locally, frozen eval;12 text canaries first", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        if encoder.model.training or any(p.requires_grad for p in encoder.model.parameters()):
            raise ValueError("Backbone not frozen")
        texts = [c["pairs"][0][kind] for c in oldbank["classes"] for kind in ["image", "title"]]
        actual = np.concatenate([encoder.encode_texts(texts[i : i + 4]) for i in range(0, len(texts), 4)])
        expected = np.stack([old[k][c, 0] for c in range(6) for k in ["image", "title"]])
        error = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        write_json(
            out / "text_parity.json",
            dict(
                canaries=12,
                max_abs_error=error,
                tolerance=1e-5,
                current_encoder=encoder.metadata,
                reference_encoder=original,
                scope="Numerical text-only canaries, not proof of image preprocessing or every possible text.",
            ),
        )
        print("Text canaries passed max error", error, "encode36 new prompts", flush=True)
        new = build_prototypes(encoder, bank, out / "prototypes", control_seeds=(), text_batch_size=4)
        del encoder
        # First access to evaluation examples is after new prompt embeddings are fixed.
        dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
        if len(dv["ids"]) != 2997 or dv["cohort"] != ref["cohort"]:
            raise ValueError("Expected locked full validate")
        arrays = {}
        rows = []
        changed = {}
        for task in ["2way", "6way"]:
            y = (dv["labels"] > 0).astype(int) if task == "2way" else dv["labels"]
            fn = binary_metrics_from_six if task == "2way" else metrics
            baseline = score(dv["v"], dv["t"], old, task, "unit_mean").argmax(1)
            for name, p in [("main", old), ("taxonomy", new)]:
                for kind in ["unit_mean", "mean_score"]:
                    z = score(dv["v"], dv["t"], p, task, kind)
                    key = f"{task}_{name}_{kind}"
                    arrays[key] = z
                    rows.append(
                        dict(key=key, task=task, bank=name, aggregation=kind, metrics=fn(y, z.argmax(1)))
                    )
                    if name == "taxonomy" and kind == "unit_mean":
                        pred = z.argmax(1)
                        changed[task] = dict(
                            corrected=[
                                k
                                for k, a, b, c in zip(dv["ids"], baseline, pred, y, strict=True)
                                if a != c and b == c
                            ],
                            broken=[
                                k
                                for k, a, b, c in zip(dv["ids"], baseline, pred, y, strict=True)
                                if a == c and b != c
                            ],
                        )
        write_json(out / "runs.json", rows)
        write_json(out / "changes.json", changed)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print([(r["key"], r["metrics"]["macro_f1"]) for r in rows], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.output)
