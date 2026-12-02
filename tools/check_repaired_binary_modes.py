"""Direct binary density decisions from six pseudo-reference modes; never collapse six-way argmax."""

from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    source = root / "teacher_repair_confirmation_v1"
    verify_files(source)
    truth = read_json(source / "truth.json")
    y = binary_labels(np.array(truth["labels6"]))
    rows, arrays = [], {}
    with exclusive_output(root / "repaired_binary_modes_v1") as out:
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                pool_temperatures=[0.25, 0.5, 1, 2],
                names=["class_mean_density", "natural_class_mass_control"],
                true_labels_fit=0,
                test_opened=False,
                decision="Two real/fake scores from six latent pseudo-reference modes; no six-way argmax collapse.",
                warning="Mean-density pooling encodes equal binary decision mass, not natural calibrated probabilities. This differs from a standalone two-anchor classifier. Exploratory reused dev.",
            ),
        )
        with np.load(source / "scores.npz") as saved:
            for seed in [None, 11, 23, 37, 53, 71]:
                name = "full" if seed is None else str(seed)
                logp = np.log(np.maximum(saved[f"repaired_{name}"], 1e-100))
                for temperature in [0.25, 0.5, 1, 2]:
                    fake = temperature * (logsumexp(logp[:, 1:] / temperature, axis=1) - np.log(5))
                    z = np.stack([logp[:, 0], fake], axis=1)
                    key = f"mode_temp{temperature}_{name}"
                    arrays[key] = z
                    rows.append(
                        dict(
                            key=key,
                            task="2way",
                            seed=seed,
                            temperature=temperature,
                            regime="two_way_six_latent_mode_density",
                            metrics=binary_metrics(y, z.argmax(1)),
                        )
                    )
                z = np.stack([logp[:, 0], logsumexp(logp[:, 1:], axis=1)], axis=1)
                key = f"natural_mass_{name}"
                arrays[key] = z
                rows.append(
                    dict(
                        key=key,
                        task="2way",
                        seed=seed,
                        temperature=None,
                        regime="two_way_natural_class_mass_control",
                        metrics=binary_metrics(y, z.argmax(1)),
                    )
                )
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", dict(ids=truth["ids"], labels2=y.tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    for temp in [0.25, 0.5, 1, 2, None]:
        rr = [r["metrics"]["macro_f1"] for r in rows if r["seed"] is not None and r["temperature"] == temp]
        full = next(r for r in rows if r["seed"] is None and r["temperature"] == temp)
        print(
            temp,
            "full",
            100 * full["metrics"]["macro_f1"],
            "mean/std",
            100 * np.mean(rr),
            100 * np.std(rr, ddof=1),
            "recall",
            full["metrics"]["recall"],
            flush=True,
        )


if __name__ == "__main__":
    run()
