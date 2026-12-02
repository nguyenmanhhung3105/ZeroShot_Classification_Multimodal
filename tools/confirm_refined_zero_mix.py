"""Fixed six-way refined-mixture recipe across five unlabeled reference subsets."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from try_zero_refinement_bridge import density

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zero_adapt import predict_proxy_memory


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    previous = root / "zero_memory_confirmation_v1"
    verify_files(previous)
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    previous_ids = read_json(previous / "reference_ids.json")
    with np.load(previous / "states/full.npz") as state:
        a = state["teacher_anchors"]
    x = np.concatenate([np.sqrt(0.75) * tr["v"], np.sqrt(0.25) * tr["t"]], axis=1).astype(float)
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    base = q @ a.T
    rows, arrays = [], {}
    with exclusive_output(root / "refined_mix_confirmation_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                reference_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                refinement_steps=3,
                temperature=0.01,
                beta=30,
                damping=0.5,
                density_weight=0.75,
                refined_softmax_scale=100,
                final_refined_weight=0.25,
                seeds=[11, 23, 37, 53, 71],
                fit_real_labels=0,
                test_opened=False,
                warning="Reference-subset robustness after exploratory dev selection, not independent validation.",
            ),
        )
        for seed in [None, 11, 23, 37, 53, 71]:
            ix = (
                np.arange(len(x))
                if seed is None
                else np.sort(np.random.default_rng(seed).permutation(len(x))[: int(0.9 * len(x))])
            )
            name = "full" if seed is None else str(seed)
            assert [tr["ids"][i] for i in ix] == previous_ids[name]["reference_ids"]
            xx = x[ix]
            teacher = xx @ a.T
            initial = softmax(teacher / 0.01, axis=1)
            assignment = initial.copy()
            kernel = 30 * (xx @ xx.T)
            np.fill_diagonal(kernel, -np.inf)
            for _ in range(3):
                assignment = 0.5 * initial + 0.5 * softmax(
                    (0.5 * density(kernel, assignment, leave_self_out=True) + 0.5 * teacher) / 0.01, axis=1
                )
            refined = 0.25 * base + 0.75 * density(30 * (q @ xx.T), assignment)
            with np.load(previous / "states" / f"{name}.npz") as loaded:
                old = predict_proxy_memory(dv["v"], dv["t"], dict(loaded))["scores"]
            z = 0.75 * old + 0.25 * softmax(100 * refined, axis=1)
            if seed is None:
                with np.load(root / "refined_mix_v1/scores.npz") as check:
                    np.testing.assert_allclose(z, check["6way_scale100_w0.25_seedNone"], atol=1e-10)
            arrays[name] = z
            rows.append(dict(key=name, seed=seed, task="6way", metrics=metrics(dv["labels"], z.argmax(1))))
            np.savez_compressed(
                out / "states" / f"{name}.npz",
                assignments=assignment,
                reference_indices=ix,
                teacher_anchors=a,
            )
            print(name, 100 * rows[-1]["metrics"]["macro_f1"], flush=True)
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels6=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays, baseline=base)
        seal_files(out)
    values = [r["metrics"]["macro_f1"] for r in rows if r["seed"] is not None]
    baseline = metrics(dv["labels"], base.argmax(1))
    print(
        "mean/std",
        100 * np.mean(values),
        100 * np.std(values, ddof=1),
        "minrecall",
        [100 * (np.array(r["metrics"]["recall"]) - baseline["recall"]).min() for r in rows],
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
