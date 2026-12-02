"""Equal-budget prompt rewrite and support-trained semantic weight priors, kept separate."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import fit_prompt_prior
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import (
    build_prototypes,
    load_prototypes,
    predict,
    predict_neutral,
    predict_representation,
    validate_bank,
)


def encode(config_path, output):
    import torch

    config = read_json(config_path)
    bank = read_json(config["bank"])
    count = 12 * validate_bank(bank) + 18
    if (
        config["test_enabled"] is not False
        or count > config["maximum_text_encodings"]
        or config["image_encodings"] != 0
    ):
        raise ValueError("Fixed text-only budget required")
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    base = read_json(config["source_config"])
    previous = read_json(Path(base["study"]) / "dev_cache/metadata.json")["identity"]["encoder"]
    for field in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if lock[field] != previous[field]:
            raise ValueError("Encoder mismatch")
    torch.set_num_threads(4)
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=config,
                text_encodings=count,
                image_encodings=0,
                labels_used=False,
                test_opened=False,
                bank_sha256=file_hash(config["bank"]),
                source=file_hash(Path(__file__)),
            ),
        )
        print("Encode", count, "fixed descriptor/name strings; no dataset image encoding", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        build_prototypes(encoder, bank, out / "prototypes", text_batch_size=8)
        write_json(out / "encoder.json", encoder.metadata)
        seal_files(out)


def evaluate(config_path, encoded, output):
    config = read_json(config_path)
    encoded = Path(encoded)
    verify_files(encoded)
    ep = read_json(encoded / "plan.json")
    if (
        ep["config"]["bank"] != config["bank"]
        or ep["bank_sha256"] != file_hash(config["bank"])
        or config["test_enabled"] is not False
    ):
        raise ValueError("Frozen prompt definition changed")
    source = Path(config["base_source"])
    verify_files(source)
    old = read_json(source / "plan.json")
    base = read_json(config["source_config"])
    selected = read_json(source / "comparison.json")["admissible"]
    train = feature_block(base["dataset"], Path(base["study"]) / "train_cache", "train")
    dev = feature_block(base["dataset"], Path(base["study"]) / "dev_cache", "dev", role="dev_model")
    if train["fingerprint"] != old["train_fingerprint"] or dev["fingerprint"] != old["dev_fingerprint"]:
        raise ValueError("Cache mismatch")
    proto = {
        "original": load_prototypes(
            Path(base["study"]) / "prototypes", read_json(Path(base["study"]) / "bank.json")
        ),
        "observable": load_prototypes(encoded / "prototypes", read_json(config["bank"])),
    }
    proto = {name: proto[name] for name in config["banks"]}
    old_encoder = read_json(Path(base["study"]) / "dev_cache/metadata.json")["identity"]["encoder"]
    for p in proto.values():
        for field in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
            if p["metadata"]["identity"]["encoder"][field] != old_encoder[field]:
                raise ValueError("Prompt/query checkpoint mismatch")
    support = old["support"]
    lookup = {k: i for i, k in enumerate(train["ids"])}
    if support != read_json(Path(base["study"]) / "few_evaluation/support.json"):
        raise ValueError("Support changed")
    source_runs = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in selected["keys"]}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    zero_metrics, zero_scores, runs, scores = {}, {}, [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                encoded=str(encoded),
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/block_heads.py", config_path]
                },
            ),
        )
        for bank, p in proto.items():
            for method in [
                "prototype_image",
                "prototype_title",
                "prototype_vt",
                "weighted_vt",
                "image",
                "fixed_vt",
                "max_image",
                "max_vt",
                "neutral_vt",
            ]:
                if method.startswith("max_"):
                    z = predict_representation(dev["v"], dev["t"], p, method)["scores"]
                elif method == "neutral_vt":
                    z = predict_neutral(dev["v"], dev["t"], p)["scores"]
                else:
                    z = predict(dev["v"], dev["t"], p, method)["scores"]
                key = bank + "_" + method
                zero_scores[key] = z
                zero_metrics[key] = metrics(dev["labels"], z.argmax(1))
            image, title = [unit(p[name].mean(1)) for name in ["image", "title"]]
            for c, strength, iw in itertools.product(
                config["C"], config["prior_strength"], config.get("image_weights", [0.75])
            ):
                for seed in config["seeds"]:
                    ix = [lookup[k] for k in support[str(seed)]]
                    model, diagnostic = fit_prompt_prior(
                        train["v"][ix],
                        train["t"][ix],
                        train["labels"][ix],
                        c,
                        strength,
                        image,
                        title,
                        image_weight=iw,
                    )
                    z = predict_affine(model, q)
                    key = f"{bank}_C{c}_prior{strength}_iw{iw}_seed{seed}"
                    path = out / "heads" / (key + ".npz")
                    np.savez_compressed(path, **model)
                    with np.load(path, allow_pickle=False) as saved:
                        np.testing.assert_allclose(z, predict_affine(saved, q), atol=1e-10)
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            bank=bank,
                            C=c,
                            prior_strength=strength,
                            image_weight=iw,
                            seed=seed,
                            metrics=metrics(dev["labels"], z.argmax(1)),
                            diagnostic=diagnostic,
                        )
                    )
                print(
                    "PRIOR",
                    bank,
                    c,
                    strength,
                    iw,
                    float(np.mean([r["metrics"]["macro_f1"] for r in runs[-5:]])),
                    flush=True,
                )
        summaries = []
        for bank, c, strength, iw in itertools.product(
            config["banks"], config["C"], config["prior_strength"], config.get("image_weights", [0.75])
        ):
            group = [
                r
                for r in runs
                if (r["bank"], r["C"], r["prior_strength"], r["image_weight"]) == (bank, c, strength, iw)
            ]
            delta = [r["metrics"]["macro_f1"] - source_runs[r["seed"]]["metrics"]["macro_f1"] for r in group]
            drop = np.mean([source_runs[r["seed"]]["metrics"]["recall"] for r in group], 0) - np.mean(
                [r["metrics"]["recall"] for r in group], 0
            )
            summaries.append(
                dict(
                    bank=bank,
                    C=c,
                    prior_strength=strength,
                    image_weight=iw,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in group])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in group], ddof=1)),
                    keys=[r["key"] for r in group],
                    seed_deltas=delta,
                    recall_drop=drop.tolist(),
                    dev_screen_passed=bool(
                        np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                    ),
                )
            )
        write_json(out / "zero_metrics.json", zero_metrics)
        np.savez_compressed(out / "zero_scores.npz", **zero_scores)
        write_json(out / "runs.json", runs)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        eligible = [r for r in summaries if r["dev_screen_passed"]]
        write_json(
            out / "comparison.json",
            dict(
                all_configurations=summaries,
                best_mean=max(summaries, key=lambda r: r["mean"]),
                admissible=max(eligible, key=lambda r: r["mean"]) if eligible else None,
                test_opened=False,
                independent_superiority=False,
                zero_shot_and_few_shot_separate=True,
            ),
        )
        seal_files(out)


def support_cv(config_path, output):
    config = read_json(config_path)
    base = read_json(config["source_config"])
    source = Path(config["base_source"])
    verify_files(source)
    old = read_json(source / "plan.json")
    if config["test_enabled"] is not False or config["quota"] != 64 or config["seeds"] != base["seeds"]:
        raise ValueError("Fixed support-only CV protocol required")
    study = Path(base["study"])
    support = old["support"]
    train = feature_block(base["dataset"], study / "train_cache", "train")
    dev = feature_block(base["dataset"], study / "dev_cache", "dev", role="dev_model")
    if train["fingerprint"] != old["train_fingerprint"] or dev["fingerprint"] != old["dev_fingerprint"]:
        raise ValueError("Cache mismatch")
    lookup = {k: i for i, k in enumerate(train["ids"])}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    image, title = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    chosen = read_json(source / "comparison.json")["admissible"]
    baseline = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in chosen["keys"]}
    runs, scores = [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                test_opened=False,
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                selection_uses_dev_labels=False,
                classifier_labels_per_seed=384,
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/block_heads.py", config_path]
                },
            ),
        )
        for seed in config["seeds"]:
            ix = [lookup[k] for k in support[str(seed)]]
            v, t, y = train["v"][ix], train["t"][ix], train["labels"][ix]
            folds = np.arange(len(ix)) % config["folds"]
            cv = []
            for strength in config["strengths"]:
                oof = np.zeros((len(ix), 6))
                for fold in range(config["folds"]):
                    held = folds == fold
                    m, _ = fit_prompt_prior(v[~held], t[~held], y[~held], config["C"], strength, image, title)
                    oof[held] = predict_affine(m, probe_features(v[held], t[held], "vtr_raw"))
                cv.append(dict(strength=strength, metrics=metrics(y, oof.argmax(1))))
                scores[f"oof_seed{seed}_strength{strength}"] = oof
            selected = max(cv, key=lambda r: (r["metrics"]["macro_f1"], -r["strength"]))
            m, diagnostic = fit_prompt_prior(v, t, y, config["C"], selected["strength"], image, title)
            z = predict_affine(m, q)
            key = f"seed{seed}"
            scores[key] = z
            np.savez_compressed(out / "heads" / (key + ".npz"), **m)
            runs.append(
                dict(
                    seed=seed,
                    key=key,
                    selected_strength=selected["strength"],
                    support_cv=cv,
                    metrics=metrics(dev["labels"], z.argmax(1)),
                    diagnostic=diagnostic,
                )
            )
            print(
                "SUPPORT CV",
                seed,
                "strength",
                selected["strength"],
                "dev",
                runs[-1]["metrics"]["macro_f1"],
                flush=True,
            )
        delta = [r["metrics"]["macro_f1"] - baseline[r["seed"]]["metrics"]["macro_f1"] for r in runs]
        drop = np.mean([baseline[r["seed"]]["metrics"]["recall"] for r in runs], 0) - np.mean(
            [r["metrics"]["recall"] for r in runs], 0
        )
        write_json(out / "runs.json", runs)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        write_json(
            out / "comparison.json",
            dict(
                mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                seed_deltas=delta,
                recall_drop=drop.tolist(),
                dev_screen_passed=bool(
                    np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                ),
                test_opened=False,
                independent_superiority=False,
                selection_uses_dev_labels=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/prompt_prior_trials_v1.json")
    parser.add_argument("--phase", choices=["encode", "evaluate", "support_cv"], required=True)
    parser.add_argument("--encoded")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.phase == "encode":
            encode(args.config, args.output)
        elif args.phase == "support_cv":
            support_cv(args.config, args.output)
        else:
            if not args.encoded:
                parser.error("--encoded required")
            evaluate(args.config, args.encoded, args.output)
