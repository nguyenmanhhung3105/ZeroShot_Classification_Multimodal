"""Combine multiple pseudo-support memories with a proxy anchor; no supervised fitting."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics


def execute(output):
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    a = root / "zero_pipeline_search_v1"
    b = root / "zero_expanded_v1"
    for p in [a, b]:
        verify_files(p)
    truth = read_json(a / "truth.json")
    if truth["ids"] != read_json(b / "truth.json")["ids"]:
        raise ValueError("Query order mismatch")
    y6 = np.array(truth["labels6"])
    y2 = np.array(truth["labels2"])
    arrays = {}
    rows = []
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="proxy-memory-mixture-v1",
                sources=[str(a), str(b)],
                code_sha256=file_hash(__file__),
                memory_keys=["6way_memory_transport_K50_beta30_base50", "6way_memory_raw_K50_beta30_base50"],
                memory_softmax_scale=100,
                proxy_softmax_scale=25,
                weights=[0.25, 0.5, 0.75],
                labels_used_for_fit=False,
                test_opened=False,
                scope="Exploratory after reused-dev screen; no best-seed selection or main promotion",
            ),
        )

        def record(key, task, z, seed=None):
            arrays[key] = z
            fn = binary_metrics if task == "2way" else metrics
            y = y2 if task == "2way" else y6
            rows.append(dict(key=key, task=task, seed=seed, metrics=fn(y, z.argmax(1))))
            print(key, round(rows[-1]["metrics"]["macro_f1"] * 100, 3), flush=True)

        with np.load(a / "scores.npz") as source, np.load(b / "scores.npz") as expanded:
            proxy = softmax(source["6way_main_proxy_raw"] / 0.04, axis=1)
            for teacher in ["raw", "transport"]:
                memory = softmax(100 * expanded[f"6way_memory_{teacher}_K50_beta30_base50"], axis=1)
                for w in [0.25, 0.5, 0.75]:
                    record(f"six_{teacher}_memory_w{w}", "6way", (1 - w) * proxy + w * memory)
            base = softmax(100 * source["2way_main_baseline"], axis=1)
            for w in [0.25, 0.5, 0.75]:
                for seed in [11, 23, 37, 53, 71]:
                    posterior = source[f"2way_ensemble_stata_seed{seed}"]
                    record(f"binary_stata_w{w}_seed{seed}", "2way", (1 - w) * base + w * posterior, seed)
        write_json(out / "truth.json", truth)
        write_json(out / "runs.json", rows)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
