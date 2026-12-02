"""Test relational evidence from title compatibility changing with image context."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block


def execute(config_path, output):
    cfg = read_json(config_path)
    source = Path(cfg["source"])
    verify_files(source)
    plan = read_json(source / "plan.json")
    truth = read_json(source / "truth.json")
    if (
        cfg["test_enabled"] is not False
        or plan["test_opened"] is not False
        or plan["full_cohort_result"] is not True
    ):
        raise ValueError("Test-closed full dev source required")
    ref = read_json(cfg["reference_config"])
    dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
    if dev["ids"] != truth["ids"] or dev["fingerprint"] != plan["dev_fingerprint"]:
        raise ValueError("Source IDs/fingerprint mismatch")
    with np.load(source / "features.npz", allow_pickle=False) as f:
        vc, vf, t = [f[k] for k in ["center", "full_frame", "title"]]
    with np.load(source / "scores.npz", allow_pickle=False) as f:
        base = f["zero_6way_center"].copy()
    delta = ((vc - vf) * t).sum(1)
    permutation = derangement(dev["group_ids"], cfg["permutation_seed"])
    control = ((vc - vf) * t[permutation]).sum(1)
    directions = np.asarray(cfg["relation_class_direction"])
    y = dev["labels"]
    runs = []
    scores = {"baseline": base}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                ids=dev["ids"],
                permutation=permutation.tolist(),
                test_opened=False,
                new_encodings=0,
                note="Adaptive dev hypothesis, not independently validated semantic reasoning",
            ),
        )
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=y.tolist()))
        for mode in cfg["modes"]:
            value = delta if mode == "paired" else -delta if mode == "reversed_control" else control
            for strength in cfg["strength"]:
                z = base + strength * value[:, None] * directions[None, :]
                key = f"{mode}_{strength}"
                scores[key] = z
                runs.append(
                    dict(
                        key=key,
                        mode=mode,
                        strength=strength,
                        metrics=metrics(y, z.argmax(1)),
                        corrected=int(np.sum((base.argmax(1) != y) & (z.argmax(1) == y))),
                        broken=int(np.sum((base.argmax(1) == y) & (z.argmax(1) != y))),
                    )
                )
        np.savez_compressed(out / "scores.npz", **scores, paired_delta=delta, shuffled_delta=control)
        write_json(out / "runs.json", runs)
        seal_files(out)
        print([(r["key"], r["metrics"]["macro_f1"], r["corrected"], r["broken"]) for r in runs])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/context_shift_v1.json")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.config, a.output)
