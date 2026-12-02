"""Label-free diversity/soft-density tests, then equal-support few-shot transfer controls."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.pseudo_memory import memory_density, select_diverse
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import fit_proxy
from fakeddit_v3.zeroshot import load_prototypes


def run(output):
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    # No ground-truth train labels enter zero-shot fitting.
    tr.pop("labels")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    records, arrays, pseudo_ids = [], {}, {}
    with exclusive_output(output) as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                version="diverse-zero-transfer-v1",
                code_sha256=file_hash(__file__),
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                fit_real_labels=0,
                query_ids=dv["ids"],
                test_opened=False,
                selection=["top50", "diverse0.2", "diverse0.5", "soft_density"],
                beta=[30, 100],
                memory_weights=[0.25, 0.5, 0.75],
                fewshot_weights=[0, 0.05, 0.1, 0.25],
                fewshot_protocol="same archived train-selected heads/support/seeds; exploratory fixed mixtures, no additional support labels",
                warning="Repeatedly reused validate; not independent method selection.",
            ),
        )

        def record(key, task, z, regime, seed=None):
            arrays[key] = z
            y = binary_labels(dv["labels"]) if task == "2way" else dv["labels"]
            m = (binary_metrics if task == "2way" else metrics)(y, z.argmax(1))
            np.testing.assert_allclose(m["macro_f1"], f1_score(y, z.argmax(1), average="macro"), atol=1e-12)
            records.append(dict(key=key, task=task, regime=regime, seed=seed, metrics=m))

        for task in ["2way", "6way"]:
            aa = [group_anchors(a) for a in [ai, at]] if task == "2way" else [ai, at]
            x, a = paired_space(tr["v"], tr["t"], *aa)
            q, _ = paired_space(dv["v"], dv["t"], *aa)
            x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
            teacher = x @ a.T
            proxy = fit_proxy(x, a, softmax(teacher / 0.01, axis=1), steps=200)
            pp = softmax(q @ proxy["anchors"].T / 0.04, axis=1)
            base = q @ a.T
            np.savez_compressed(out / "states" / f"{task}_proxy.npz", **proxy, teacher_anchors=a)
            record(f"{task}_baseline", task, base, "reference_free")
            for selection in ["top50", "diverse0.2", "diverse0.5", "soft_density"]:
                if selection == "soft_density":
                    assignments = softmax(teacher / 0.01, axis=1)
                else:
                    penalty = 0 if selection == "top50" else float(selection.removeprefix("diverse"))
                    ix = select_diverse(x, teacher, count=50, pool=min(500, len(x)), penalty=penalty)
                    pseudo_ids[f"{task}_{selection}"] = [[tr["ids"][i] for i in row] for row in ix]
                    assignments = np.zeros((len(x), len(a)))
                    for c, row in enumerate(ix):
                        assignments[row, c] = 1
                np.savez_compressed(out / "states" / f"{task}_{selection}.npz", assignments=assignments)
                for beta in [30, 100]:
                    density = memory_density(q, x, assignments, beta=beta)
                    pm = softmax(100 * (0.5 * density + 0.5 * base), axis=1)
                    for w in [0.25, 0.5, 0.75]:
                        record(
                            f"{task}_{selection}_beta{beta}_w{w}",
                            task,
                            (1 - w) * pp + w * pm,
                            "inductive_unlabeled_reference",
                        )
                print(task, selection, "done", flush=True)
        # Transfer fixed ZS additions to the strongest train-selected few-shot controls.
        # Do not select one ZS run by dev score and call that an independent improvement.
        source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
        verify_files(source)
        truth = read_json(source / "truth.json")
        assert truth["ids"] == dv["ids"]
        support = read_json(source / "plan.json")["support"]
        write_json(out / "support.json", support)
        fewrows = read_json(source / "runs.json")
        with np.load(source / "scores.npz") as old:
            for row in fewrows:
                if not row["selected"]:
                    continue
                task, seed = row["task"], row["seed"]
                prior = softmax(old[row["key"]], axis=1)
                for method in ["top50", "diverse0.2", "diverse0.5", "soft_density"]:
                    zs = arrays[f"{task}_{method}_beta30_w0.25"]
                    for weight in [0, 0.05, 0.1, 0.25]:
                        record(
                            f"few_{task}_{method}_w{weight}_seed{seed}",
                            task,
                            (1 - weight) * prior + weight * zs,
                            "fewshot_plus_unlabeled_reference",
                            seed,
                        )
        write_json(out / "runs.json", records)
        write_json(out / "pseudo_ids.json", pseudo_ids)
        write_json(
            out / "truth.json",
            dict(ids=dv["ids"], labels6=dv["labels"].tolist(), labels2=binary_labels(dv["labels"]).tolist()),
        )
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        rr = [r for r in records if r["task"] == task and r["seed"] is None]
        print(
            task,
            "top ZS",
            [
                (r["key"], round(100 * r["metrics"]["macro_f1"], 3))
                for r in sorted(rr, key=lambda r: -r["metrics"]["macro_f1"])[:5]
            ],
            flush=True,
        )
        for method in ["top50", "diverse0.2", "diverse0.5", "soft_density"]:
            for w in [0, 0.05, 0.1, 0.25]:
                rr = [r for r in records if r["key"].startswith(f"few_{task}_{method}_w{w}_")]
                v = [r["metrics"]["macro_f1"] for r in rr]
                print(
                    task,
                    method,
                    w,
                    "few mean/std",
                    round(100 * np.mean(v), 3),
                    round(100 * np.std(v, ddof=1), 3),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.output)
