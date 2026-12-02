"""Fixed margin-based refined teacher memory across five unlabeled reference subsets."""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    ref = root / "refined_mix_confirmation_v1"
    old = root / "zero_memory_confirmation_v1"
    verify_files(ref)
    verify_files(old)
    rows, arrays, ids = [], {}, {}
    with exclusive_output(root / "teacher_repair_confirmation_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                K=200,
                selection="top margin of log refined assignments vs best competing class",
                beta=30,
                cosine_blend=0.5,
                memory_weight=0.5,
                conservative_v2_blend=0.5,
                true_labels_fit=0,
                test_opened=False,
                seeds=[11, 23, 37, 53, 71],
                warning="Reference-subset sensitivity after adaptive dev screening; not independent validation.",
            ),
        )
        for name in ["full", "11", "23", "37", "53", "71"]:
            with np.load(ref / "states" / f"{name}.npz") as state:
                xx = x[state["reference_indices"]]
                source_indices = state["reference_indices"]
                teacher = np.log(np.maximum(state["assignments"], 1e-100))
                a = state["teacher_anchors"]
            selected = []
            for c in range(6):
                other = teacher.copy()
                other[:, c] = -np.inf
                selected.append(np.argsort(-(teacher[:, c] - other.max(1)), kind="stable")[:200])
            selected = np.array(selected)
            ids[name] = [[tr["ids"][i] for i in row] for row in source_indices[selected]]
            memory = xx[selected]
            similarity = (q @ memory.reshape(-1, memory.shape[-1]).T).reshape(len(q), 6, 200)
            density = (logsumexp(30 * similarity, axis=-1) - np.log(200)) / 30
            pm = softmax(100 * (0.5 * density + 0.5 * (q @ a.T)), axis=1)
            with np.load(old / "states" / f"{name}.npz") as state:
                proxy = state["anchors"]
            z = 0.5 * softmax(q @ proxy.T / 0.04, axis=1) + 0.5 * pm
            if name == "full":
                with np.load(root / "teacher_repair_v1/scores.npz") as saved:
                    np.testing.assert_allclose(z, saved["6way_refined_K200_w0.5"], atol=1e-10)
            np.savez_compressed(
                out / "states" / f"{name}.npz", anchors=proxy, teacher_anchors=a, memory=memory
            )
            with np.load(ref / "scores.npz") as saved:
                mixed = 0.5 * z + 0.5 * saved[name]
            for mode, score in [("repaired", z), ("half_v2", mixed)]:
                key = f"{mode}_{name}"
                arrays[key] = score
                rows.append(
                    dict(
                        key=key,
                        task="6way",
                        mode=mode,
                        seed=None if name == "full" else int(name),
                        metrics=metrics(dv["labels"], score.argmax(1)),
                    )
                )
            print(name, [(r["key"], 100 * r["metrics"]["macro_f1"]) for r in rows[-2:]], flush=True)
        write_json(out / "runs.json", rows)
        write_json(out / "pseudo_ids.json", ids)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels6=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for mode in ["repaired", "half_v2"]:
        rr = [r["metrics"]["macro_f1"] for r in rows if r["seed"] is not None and r["mode"] == mode]
        print(mode, "mean/std", 100 * np.mean(rr), 100 * np.std(rr, ddof=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
