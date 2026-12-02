"""Label-free two-view selection on cached paired inputs; explicit exploratory controls."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.zeroshot import load_prototypes


def fuse(z, affinity, method, beta):
    if method == "uniform":
        return z.mean(1)
    if method == "title_attention":
        return (softmax(beta * affinity, axis=1)[:, :, None] * z).sum(1)
    if method == "title_max":
        return z[np.arange(len(z)), affinity.argmax(1)]
    if method == "class_max_raw":
        return z.max(1)
    if method == "class_max_centered":
        return (z - z.mean(2, keepdims=True)).max(1)
    if method == "class_max_probability":
        return softmax(z, axis=2).max(1)
    raise ValueError("Unknown routing control")


def execute(config_path, output):
    cfg = read_json(config_path)
    source = Path(cfg["source"])
    verify_files(source)
    plan = read_json(source / "plan.json")
    if (
        cfg["test_enabled"] is not False
        or plan["test_opened"] is not False
        or plan["full_cohort_result"] is not True
    ):
        raise ValueError("Full dev_model, test-closed view source required")
    ref = read_json(cfg["reference_config"])
    study = Path(ref["study"])
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    truth = read_json(source / "truth.json")
    if truth["ids"] != plan["ids"]:
        raise ValueError("View ID order mismatch")
    with np.load(source / "features.npz", allow_pickle=False) as features:
        vc, vf, t = [features[k] for k in ["center", "full_frame", "title"]]
    affinity = np.stack([(vc * t).sum(1), (vf * t).sum(1)], 1)
    runs, scores = [], {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                ids=plan["ids"],
                source_feature_fingerprint=plan["dev_fingerprint"],
                test_opened=False,
                new_encodings=0,
            ),
        )
        write_json(out / "truth.json", truth)
        for task in ["2way", "6way"]:
            y = np.asarray(truth["labels_" + task])
            metric = binary_metrics if task == "2way" else metrics
            image, title = [unit(p[k].mean(1)) for k in ["image", "title"]]
            if task == "2way":
                image, title = group_anchors(image), group_anchors(title)
            zi = np.stack([vc @ image.T, vf @ image.T], 1)
            zt = t @ title.T
            for method in cfg["methods"]:
                # Pool image evidence then use the same unmodified title score.
                image_score = fuse(zi, affinity, method, cfg["title_attention_beta"])
                if method == "class_max_probability":
                    # Probability control has a different score space; combine like-for-like.
                    z = 0.75 * image_score + 0.25 * softmax(zt, axis=1)
                else:
                    z = 0.75 * image_score + 0.25 * zt
                key = f"zero_{task}_{method}"
                scores[key] = z
                runs.append(
                    dict(key=key, task=task, mode="zero_shot", method=method, metrics=metric(y, z.argmax(1)))
                )
            with np.load(source / "scores.npz", allow_pickle=False) as old:
                for seed in ref["seeds"]:
                    z = np.stack([old[f"few_{task}_center_{seed}"], old[f"few_{task}_full_frame_{seed}"]], 1)
                    for method in cfg["methods"]:
                        revised = fuse(z, affinity, method, cfg["title_attention_beta"])
                        key = f"few_{task}_{method}_{seed}"
                        scores[key] = revised
                        runs.append(
                            dict(
                                key=key,
                                task=task,
                                mode="few_shot",
                                method=method,
                                seed=seed,
                                metrics=metric(y, revised.argmax(1)),
                            )
                        )
        write_json(out / "runs.json", runs)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
        for task in ["2way", "6way"]:
            for mode in ["zero_shot", "few_shot"]:
                for method in cfg["methods"]:
                    r = [r for r in runs if (r["task"], r["mode"], r["method"]) == (task, mode, method)]
                    print(
                        task, mode, method, float(np.mean([a["metrics"]["macro_f1"] for a in r])), flush=True
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/view_routing_v1.json")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.config, a.output)
