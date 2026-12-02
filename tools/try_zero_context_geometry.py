"""Fixed query-batch sizes and relation geometries with repaired label-free priors."""

import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.block_heads import support_scaling
from fakeddit_v3.common import exclusive_output, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import batch_stata, paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    index = {k: i for i, k in enumerate(tr["ids"])}
    memory_ids = read_json(root / "teacher_repair_confirmation_v1/pseudo_ids.json")["full"]
    with np.load(root / "teacher_repair_confirmation_v1/scores.npz") as saved:
        base6 = saved["repaired_full"]
    style = Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes")
    p = load_prototypes(style, read_json(style / "metadata.json")["bank"])
    ai, at = [group_anchors(unit(p[k].mean(1))) for k in ["image", "title"]]
    _, a2 = paired_space(tr["v"], tr["t"], ai, at)
    base2 = softmax(100 * (q @ a2.T), axis=1)
    rt = x @ a2.T
    chosen2 = [np.argsort(-(rt[:, c] - rt[:, 1 - c]), kind="stable")[:200] for c in range(2)]
    chosen6 = [[index[k] for k in row] for row in memory_ids]
    raw_train = probe_features(tr["v"], tr["t"], "vtr_raw")
    raw_query = probe_features(dv["v"], dv["t"], "vtr_raw")
    scaling = support_scaling(tr["v"], tr["t"], "block_rms_relation_half")
    scaled = (raw_train - scaling["mean"]) / scaling["scale"]
    scaledq = (raw_query - scaling["mean"]) / scaling["scale"]
    dim = tr["v"].shape[1]
    geometries = {
        "paired": (x, q),
        "vtr_unit": (unit(raw_train), unit(raw_query)),
        "vtr_block": (unit(scaled), unit(scaledq)),
        "relation_block": (unit(scaled[:, 2 * dim :]), unit(scaledq[:, 2 * dim :])),
    }
    rows, arrays = [], {}
    with exclusive_output(root / "context_geometry_v1") as out:
        (out / "states").mkdir()
        np.savez_compressed(out / "geometry_scaling.npz", **scaling)
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                seeds=[11, 23, 37, 53, 71],
                geometry_cases=["vtr_unit", "vtr_block", "relation_block"],
                paired_batch_cases=[[150, 3], [300, 3], [150, 10], [300, 10]],
                fit_real_labels=0,
                scaling_fit="unlabeled train only",
                test_opened=False,
                regime="transductive_query_batch",
                warning="Exploratory reused-dev screen; no best seed selection. Binary paired batch cases retain style prompt prototypes; relation prototypes are pseudo-reference centroids.",
            ),
        )
        for task, base, selected in [("2way", base2, chosen2), ("6way", base6, chosen6)]:
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            for geom, (xx, qq) in geometries.items():
                cases = [(150, 3), (300, 3), (150, 10), (300, 10)] if geom == "paired" else [(75, 3)]
                anchors = (
                    a2
                    if task == "2way" and geom == "paired"
                    else unit(np.stack([xx[ix].mean(0) for ix in selected]))
                )
                for size, neighbors in cases:
                    for seed in [11, 23, 37, 53, 71]:
                        started = time.perf_counter()
                        result = batch_stata(
                            qq, anchors, seed, batch_size=size, neighbors=neighbors, class_prior=base
                        )
                        keybase = f"{task}_{geom}_batch{size}_k{neighbors}_seed{seed}"
                        np.savez_compressed(
                            out / "states" / f"{keybase}.npz",
                            prior=result["prior"],
                            posterior=result["posterior"],
                            groups=result["groups"],
                            anchors=anchors,
                        )
                        elapsed = time.perf_counter() - started
                        for method, z in [
                            ("posterior", result["posterior"]),
                            ("blend25", 0.75 * base + 0.25 * result["posterior"]),
                        ]:
                            key = f"{keybase}_{method}"
                            arrays[key] = z
                            rows.append(
                                dict(
                                    key=key,
                                    task=task,
                                    geometry=geom,
                                    batch_size=size,
                                    neighbors=neighbors,
                                    seed=seed,
                                    method=method,
                                    adapt_seconds=elapsed,
                                    metrics=(binary_metrics if task == "2way" else metrics)(y, z.argmax(1)),
                                )
                            )
                    print(task, geom, size, neighbors, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        summary = []
        for key in sorted(
            {(r["geometry"], r["batch_size"], r["neighbors"], r["method"]) for r in rows if r["task"] == task}
        ):
            rr = [
                r["metrics"]["macro_f1"]
                for r in rows
                if r["task"] == task and (r["geometry"], r["batch_size"], r["neighbors"], r["method"]) == key
            ]
            summary.append((key, 100 * np.mean(rr), 100 * np.std(rr, ddof=1)))
        print(task, sorted(summary, key=lambda x: -x[1])[:8], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
