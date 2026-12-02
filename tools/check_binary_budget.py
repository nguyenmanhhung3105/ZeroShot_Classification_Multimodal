"""Fixed choices, equal six-source support: direct binary vs collapse vs two stages."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, group_anchors
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes

SOURCE = Path(
    "results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/full_validate_fixed_choices_v1"
)


def measure(y, pred, count):
    return dict(
        macro_f1=float(f1_score(y, pred, labels=range(count), average="macro", zero_division=0)),
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        recall=recall_score(y, pred, labels=range(count), average=None, zero_division=0).tolist(),
        confusion=confusion_matrix(y, pred, labels=range(count)).tolist(),
    )


def execute(output):
    verify_files(SOURCE)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
    old = read_json(SOURCE / "plan.json")
    if (
        old["test_opened"] is not False
        or old["query_ids"] != dv["ids"]
        or old["train_fingerprint"] != tr["fingerprint"]
        or len(dv["ids"]) != 2997
        or tr["cohort"] != dv["cohort"]
        or tr["backbone"] != dv["backbone"]
        or set(tr["group_ids"]) & set(dv["group_ids"])
    ):
        raise ValueError("Frozen train/dev identity mismatch")
    support = read_json(study / "few_evaluation/support.json")
    index = {k: i for i, k in enumerate(tr["ids"])}
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    bi, bt = group_anchors(ai), group_anchors(at)
    x = probe_features(dv["v"], dv["t"], "vtr_raw")
    y6 = dv["labels"]
    y2 = binary_labels(y6)
    records, arrays = [], {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="binary-equal-budget-v1",
                source=str(SOURCE),
                source_sha256=file_hash(SOURCE / "checksums.json"),
                code_sha256=file_hash(__file__),
                query_ids=dv["ids"],
                support=support,
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                test_opened=False,
                new_encodings=0,
                selection="No dev tuning; fixed C binary=1, six/subtype=100; exploratory historical choices.",
                budget="64 per six-source class =384 labels; binary128 retained as unmatched reference only.",
                calibration="not_computed",
            ),
        )
        (out / "heads").mkdir()
        with np.load(SOURCE / "scores.npz", allow_pickle=False) as saved:
            for seed in [11, 23, 37, 53, 71]:
                ids = support[str(seed)]
                ix = np.array([index[k] for k in ids])
                yt = tr["labels"][ix]
                if len(set(ids)) != 384 or not np.array_equal(np.bincount(yt, minlength=6), [64] * 6):
                    raise ValueError("Expected locked384 support")
                models = {}
                started = time.perf_counter()
                for name, si, labels, c, anchors in [
                    ("binary384", ix, binary_labels(yt), 1, (bi, bt)),
                    ("six384", ix, yt, 100, (ai, at)),
                    ("subtype320", ix[yt > 0], yt[yt > 0] - 1, 100, (ai[1:], at[1:])),
                ]:
                    models[name] = fit_semantic_covariance(tr["v"][si], tr["t"][si], labels, c, *anchors)
                    np.savez_compressed(out / "heads" / f"{name}_{seed}.npz", **models[name])
                b, six, sub = [predict_affine(models[k], x) for k in ["binary384", "six384", "subtype320"]]
                np.testing.assert_allclose(six, saved[f"few_6way_seed{seed}"], atol=5e-4)
                binary = b.argmax(1)
                hard = np.where(binary == 0, 0, sub.argmax(1) + 1)
                soft = np.column_stack(
                    [
                        log_softmax(b, axis=1)[:, 0],
                        log_softmax(b, axis=1)[:, 1, None] + log_softmax(sub, axis=1),
                    ]
                )
                methods = [
                    ("binary128_reference", saved[f"few_2way_seed{seed}"], None),
                    ("binary384", b, None),
                    ("six384_collapse", six, six.argmax(1)),
                    ("hierarchy384_hard", soft, hard),
                    ("hierarchy384_soft", soft, soft.argmax(1)),
                ]
                for name, logits, pred6 in methods:
                    key = f"{name}_{seed}"
                    arrays[key] = logits
                    pred2 = logits.argmax(1) if pred6 is None else (pred6 > 0).astype(int)
                    row = dict(method=name, seed=seed, metrics2=measure(y2, pred2, 2))
                    if pred6 is not None:
                        row["metrics6"] = measure(y6, pred6, 6)
                        arrays[key + "_pred6"] = pred6
                    records.append(row)
                print("seed", seed, "finished in", round(time.perf_counter() - started, 2), "s", flush=True)
        summary = []
        for name in sorted({r["method"] for r in records}):
            rows = [r for r in records if r["method"] == name]
            row = dict(method=name)
            for task in ["metrics2", "metrics6"]:
                if task not in rows[0]:
                    continue
                values = [r[task]["macro_f1"] for r in rows]
                row[task] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
            summary.append(row)
        write_json(out / "runs.json", records)
        write_json(out / "summary.json", summary)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels2=y2.tolist(), labels6=y6.tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.output)
