"""Unlabeled covariance/centering controls for prompt/query geometry; no classifier labels."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    s = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], s / "train_cache", "train")
    dv = feature_block(cfg["dataset"], s / "dev_cache", "dev")
    tr.pop("labels")
    if tr["cohort"] != dv["cohort"] or set(tr["group_ids"]) & set(dv["group_ids"]):
        raise ValueError("Split mismatch")
    p = load_prototypes(s / "prototypes", read_json(s / "bank.json"))
    maps = {}
    arrays = {}
    records = []
    with exclusive_output(output) as out:
        (out / "maps").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="unlabeled-zero-geometry-v1",
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                reference_ids=tr["ids"],
                labels_used_for_fit=False,
                test_opened=False,
                shrinkage=[0.1, 0.5, 0.9],
                note="Project covariance/dual-centering hypothesis,not W-CLIP/CLIDE reproduction; no known-real-only reference assumption.",
            ),
        )
        for name in ["v", "t"]:
            x = np.asarray(tr[name], dtype=float)
            mean = x.mean(0)
            center = x - mean
            cov = center.T @ center / len(x)
            eigen, u = np.linalg.eigh(cov)
            tau = np.trace(cov) / cov.shape[0]
            transforms = {
                "identity": np.eye(cov.shape[0]),
                "diagonal": np.diag(1 / np.sqrt(np.maximum(np.diag(cov), 1e-8))),
            }
            for shrink in [0.1, 0.5, 0.9]:
                transforms[f"zca{shrink}"] = (
                    u @ np.diag(1 / np.sqrt(np.maximum((1 - shrink) * eigen + shrink * tau, 1e-10))) @ u.T
                )
            maps[name] = (mean, transforms)
            np.savez_compressed(out / "maps" / f"{name}.npz", mean=mean, **transforms)
        for task in ["2way", "6way"]:
            y = (dv["labels"] > 0).astype(int) if task == "2way" else dv["labels"]
            fn = binary_metrics if task == "2way" else metrics
            ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
            if task == "2way":
                ai, at = group_anchors(ai), group_anchors(at)
            for transform in ["identity", "diagonal", "zca0.1", "zca0.5", "zca0.9"]:
                for centering in ["shared", "dual"]:
                    branches = []
                    for name, a in [("v", ai), ("t", at)]:
                        mean, maps_ = maps[name]
                        w = maps_[transform]
                        q = unit((dv[name] - mean) @ w)
                        anchors = unit((a - (mean if centering == "shared" else a.mean(0))) @ w)
                        branches.append(q @ anchors.T)
                    z = 0.75 * branches[0] + 0.25 * branches[1]
                    key = f"{task}_{transform}_{centering}"
                    arrays[key] = z
                    records.append(dict(key=key, task=task, metrics=fn(y, z.argmax(1))))
                    print(key, round(records[-1]["metrics"]["macro_f1"] * 100, 3), flush=True)
        write_json(out / "runs.json", records)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
