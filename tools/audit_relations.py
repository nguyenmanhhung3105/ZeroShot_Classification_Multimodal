"""Pair dependence audit; never assigns Fake labels to swapped image/title pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.models import load_head
from fakeddit_v3.relations import derangement, interaction_audit, interaction_summary
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes, predict


def execute(study, dataset, output, config_path):
    study = Path(study)
    verify_files(study)
    config = read_json(config_path)
    if config["test_enabled"] is not False:
        raise ValueError("Test must remain closed")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    fit = Path("artifacts/fakeddit_v3/diagnostics/legacy_solver_controls_v1")
    verify_files(fit)
    probe_plan = read_json(fit / "plan.json")
    if probe_plan["cohort"] != dev["cohort"] or probe_plan["backbone"] != dev["backbone"]:
        raise ValueError("Classifier/cache mismatch")
    comparison = read_json(fit / "comparison.json")["methods"]
    classifiers = Path("artifacts/fakeddit_v3/classifiers/lbfgs_vtr_v1")
    verify_files(classifiers)
    torch.set_num_threads(2)
    with (
        exclusive_output(output) as stage,
        np.load(fit / "selected_weights.npz", allow_pickle=False) as weights,
    ):
        write_json(
            stage / "plan.json",
            dict(
                version="four-pair-audit-v2",
                cohort=dev["cohort"],
                cache=dev["fingerprint"],
                seeds=config["seeds"],
                test_opened=False,
                swapped_pair_labels=None,
                swapped_pairs_are_not_assumed_fake=True,
                raw_score_space_only=True,
                source={p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/relations.py")]},
                warning="Nonadditivity establishes statistical interaction, not semantic correctness or truth",
            ),
        )
        write_json(stage / "ids.json", dev["ids"])
        arrays = {}
        permutations = {seed: derangement(dev["group_ids"], seed) for seed in config["seeds"]}
        arrays.update({f"permutation_{seed}": ix for seed, ix in permutations.items()})
        models = {"zero_weighted_vt": lambda v, t: predict(v, t, proto, "weighted_vt")["scores"]}
        for seed in config["seeds"]:
            run = next(r for r in comparison["vt_unit"]["runs"] if r["seed"] == seed)
            key = run["score_key"]
            coef = weights[key + "_coef"].copy()
            bias = weights[key + "_bias"].copy()
            models[f"few_vt_seed{seed}"] = lambda v, t, coef=coef, bias=bias: (
                probe_features(v, t, "vt_unit") @ coef.T + bias
            )
            head = load_head(classifiers / f"seed_{seed}")
            models[f"few_vtr_seed{seed}"] = lambda v, t, head=head: head.predict(v, t)["logits"]
        report = {}
        for name, predictor in models.items():
            original = predictor(dev["v"], dev["t"])
            arrays[name + "_original"] = original
            rows = []
            head = None
            if name.startswith("few_vtr_"):
                seed = int(name.split("seed")[-1])
                head = load_head(classifiers / f"seed_{seed}")
                pred = head.predict(dev["v"], dev["t"])
                relational = (pred["branches"][:, 2] - head.rel.bias.detach().numpy()) / 3
                no_relation = original - relational
                arrays[name + "_zero_relation"] = no_relation
                rows_original = metrics(dev["labels"], original.argmax(1))
                expected = next(r["metrics"] for r in comparison["vtr_raw"]["runs"] if r["seed"] == seed)
                if rows_original != expected:
                    raise ValueError("Serving classifier replay mismatch")
            for permutation_seed, ix in permutations.items():
                result = interaction_audit(predictor, dev["v"], dev["t"], ix)
                row = dict(permutation_seed=permutation_seed, **interaction_summary(result))
                arrays[f"{name}_{permutation_seed}_cross_difference"] = result["interaction"]
                arrays[f"{name}_{permutation_seed}_title_swapped"] = result["title_swapped"]
                arrays[f"{name}_{permutation_seed}_image_swapped"] = result["image_swapped"]
                if head is not None:
                    shuffled = original - relational + relational[ix]
                    arrays[f"{name}_{permutation_seed}_relation_shuffled"] = shuffled
                    row["internal_relation_shuffle_macro_f1"] = metrics(dev["labels"], shuffled.argmax(1))[
                        "macro_f1"
                    ]
                rows.append(row)
            item = dict(original_metrics=metrics(dev["labels"], original.argmax(1)), interventions=rows)
            if head is not None:
                item.update(
                    zero_relation_macro_f1=metrics(dev["labels"], no_relation.argmax(1))["macro_f1"],
                    ablation_caveat="Internal feature interventions, no retraining; zero relation is out of distribution",
                )
            report[name] = item
            print(
                name, "interaction", np.mean([r["mean_absolute_cross_difference"] for r in rows]), flush=True
            )
        np.savez_compressed(stage / "interactions.npz", **arrays)
        write_json(
            stage / "report.json",
            dict(
                models=report,
                test_opened=False,
                semantic_accuracy=None,
                interpretation="No Macro-F1 is computed against original labels on swapped input pairs",
            ),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/fakeddit_v3/relation_pilot_v1.json")
    args = parser.parse_args()
    execute(args.study, args.dataset, args.output, args.config)
