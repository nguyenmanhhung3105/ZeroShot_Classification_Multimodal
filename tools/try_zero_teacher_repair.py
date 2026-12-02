"""Repair pseudo-memory selection using label-free multimodal teachers, not true-label filtering."""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    verify_files(root / "diverse_memory_transfer_v1")
    verify_files(root / "refinement_bridge_v1")
    rows, arrays, ids = [], {}, {}
    with exclusive_output(root / "teacher_repair_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                code_sha256=file_hash(__file__),
                true_train_labels_fit=0,
                teacher_methods=[
                    "original",
                    "title_only",
                    "title_majority",
                    "equal_modal",
                    "min_logprob",
                    "rank_consensus",
                    "refined",
                ],
                K=[50, 200],
                memory_weights=[0.25, 0.5, 0.75],
                query_image_weight=0.75,
                beta=30,
                memory_cosine_blend=0.5,
                test_opened=False,
                warning="Exploratory teacher selection after label-based diagnosis; true labels not used in pseudo-label fit, but design is not free of supervision history.",
            ),
        )
        for task in ["2way", "6way"]:
            aa = [group_anchors(a) for a in [ai, at]] if task == "2way" else [ai, at]
            x, a = paired_space(tr["v"], tr["t"], *aa)
            q, _ = paired_space(dv["v"], dv["t"], *aa)
            x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
            si, st = tr["v"] @ aa[0].T, tr["t"] @ aa[1].T
            pi = si / 0.01 - logsumexp(si / 0.01, axis=1, keepdims=True)
            pt = st / 0.01 - logsumexp(st / 0.01, axis=1, keepdims=True)
            teachers = dict(
                original=0.75 * si + 0.25 * st,
                title_only=st,
                title_majority=0.25 * si + 0.75 * st,
                equal_modal=0.5 * (si + st),
                min_logprob=np.minimum(pi, pt),
                rank_consensus=(rankdata(si, axis=0) + rankdata(st, axis=0)) / (2 * len(si)),
            )
            with np.load(root / "refinement_bridge_v1/states" / f"{task}_temp0.01_iter3.npz") as state:
                teachers["refined"] = np.log(np.maximum(state["assignments"], 1e-100))
            with np.load(root / "diverse_memory_transfer_v1/states" / f"{task}_proxy.npz") as state:
                proxy = softmax(q @ state["anchors"].T / 0.04, axis=1)
            base = q @ a.T
            for name, teacher in teachers.items():
                for k in [50, 200]:
                    selected = []
                    for c in range(len(a)):
                        other = teacher.copy()
                        other[:, c] = -np.inf
                        margin = teacher[:, c] - other.max(1)
                        selected.append(np.argsort(-margin, kind="stable")[:k])
                    selected = np.array(selected)
                    ids[f"{task}_{name}_K{k}"] = [[tr["ids"][i] for i in row] for row in selected]
                    similarity = (q @ x[selected.ravel()].T).reshape(len(q), len(a), k)
                    memory = (logsumexp(30 * similarity, axis=-1) - np.log(k)) / 30
                    pm = softmax(100 * (0.5 * memory + 0.5 * base), axis=1)
                    for w in [0.25, 0.5, 0.75]:
                        z = (1 - w) * proxy + w * pm
                        key = f"{task}_{name}_K{k}_w{w}"
                        y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                teacher=name,
                                K=k,
                                memory_weight=w,
                                metrics=(binary_metrics if task == "2way" else metrics)(y, z.argmax(1)),
                            )
                        )
                        arrays[key] = z
                print(task, name, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(out / "pseudo_ids.json", ids)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        rr = sorted([r for r in rows if r["task"] == task], key=lambda r: -r["metrics"]["macro_f1"])
        print(task, [(r["key"], 100 * r["metrics"]["macro_f1"]) for r in rr[:6]], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
