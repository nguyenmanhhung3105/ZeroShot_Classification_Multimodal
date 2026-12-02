"""Fixed refined-density mixtures; score replay only, no fitting or test access."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    for name in [
        "refinement_bridge_v1",
        "zero_memory_confirmation_v1",
        "zero_memory_mix_v1",
        "zero_pipeline_search_v1",
    ]:
        verify_files(root / name)
    truth = read_json(root / "refinement_bridge_v1/truth.json")
    rows, arrays = [], {}
    with (
        np.load(root / "refinement_bridge_v1/scores.npz") as refined,
        np.load(root / "zero_memory_confirmation_v1/scores.npz") as old6,
        np.load(root / "zero_memory_mix_v1/scores.npz") as old2,
        np.load(root / "zero_pipeline_search_v1/scores.npz") as base,
    ):
        for task in ["2way", "6way"]:
            y = np.array(truth["labels2" if task == "2way" else "labels6"])
            original = (binary_metrics if task == "2way" else metrics)(
                y, base[f"{task}_main_baseline"].argmax(1)
            )
            sources = (
                [(None, old6["full_memory0.25"])]
                if task == "6way"
                else [(seed, old2[f"binary_stata_w0.25_seed{seed}"]) for seed in [11, 23, 37, 53, 71]]
            )
            for scale in [25, 100]:
                new = softmax(scale * refined[f"{task}_refine_temp0.01_iter3_w0.75"], axis=1)
                for seed, old in sources:
                    for w in [0.1, 0.25, 0.5]:
                        key = f"{task}_scale{scale}_w{w}_seed{seed}"
                        z = (1 - w) * old + w * new
                        arrays[key] = z
                        m = (binary_metrics if task == "2way" else metrics)(y, z.argmax(1))
                        np.testing.assert_allclose(
                            m["macro_f1"], f1_score(y, z.argmax(1), average="macro"), atol=1e-12
                        )
                        delta = np.array(m["recall"]) - original["recall"]
                        rows.append(
                            dict(
                                key=key,
                                task=task,
                                seed=seed,
                                scale=scale,
                                weight=w,
                                metrics=m,
                                recall_delta=delta.tolist(),
                                passes_full_recall_screen=bool(delta.min() >= -0.03),
                            )
                        )
    with exclusive_output(root / "refined_mix_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                sources=["refinement_bridge_v1", "zero_memory_confirmation_v1", "zero_memory_mix_v1"],
                new_real_labels=0,
                test_opened=False,
                scales=[25, 100],
                weights=[0.1, 0.25, 0.5],
                warning="Exploratory reused dev, seed means not seed selection. Six-way inductive; binary still transductive.",
            ),
        )
        write_json(out / "truth.json", truth)
        write_json(out / "runs.json", rows)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        for scale in [25, 100]:
            for w in [0.1, 0.25, 0.5]:
                rr = [r for r in rows if r["task"] == task and r["scale"] == scale and r["weight"] == w]
                print(
                    task,
                    scale,
                    w,
                    "mean",
                    100 * np.mean([r["metrics"]["macro_f1"] for r in rr]),
                    "worst_recall_pp",
                    100 * min(min(r["recall_delta"]) for r in rr),
                    flush=True,
                )


if __name__ == "__main__":
    run()
