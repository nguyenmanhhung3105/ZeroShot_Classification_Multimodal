"""Binary scoring that preserves five Fake modes; distinguish density pooling from6way argmax collapse."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json


def execute(output):
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    source = root / "zero_pipeline_search_v1"
    memory = root / "zero_memory_confirmation_v1"
    for p in [source, memory]:
        verify_files(p)
    truth = read_json(source / "truth.json")
    y = np.array(truth["labels2"])
    rows = []
    arrays = {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="binary-multimode-readout-v1",
                source=[str(source), str(memory)],
                code_sha256=file_hash(__file__),
                true_labels_used_for_fit=False,
                test_opened=False,
                note="RealvsFake class likelihood pooling retains five prompt-defined fake modes.6way argmax collapse is an explicit derived-only reference. Flat binary density prior is a declared decision assumption,not calibrated natural frequency.",
            ),
        )

        def record(name, z, regime):
            arrays[name] = z
            rows.append(dict(key=name, task="2way", regime=regime, metrics=binary_metrics(y, z.argmax(1))))

        with np.load(source / "scores.npz") as a, np.load(memory / "scores.npz") as m:
            for name, scores in [("proxy", a["6way_main_proxy_raw"]), ("raw", a["6way_main_baseline"])]:
                for beta in [10, 25, 100]:
                    real = scores[:, 0]
                    fake = (logsumexp(beta * scores[:, 1:], axis=1) - np.log(5)) / beta
                    record(
                        name + f"_logmeanexp_beta{beta}", np.column_stack([real, fake]), "binary_mode_density"
                    )
            for name, p in [
                ("memory25", m["full_memory0.25"]),
                ("memory50", m["full_memory0.5"]),
                ("graph", a["6way_main_graph_transport"]),
            ]:
                p = p / p.sum(1, keepdims=True)
                record(
                    name + "_mean_density",
                    np.column_stack([p[:, 0], p[:, 1:].mean(1)]),
                    "binary_mode_density",
                )
                record(
                    name + "_sum_mass",
                    np.column_stack([p[:, 0], p[:, 1:].sum(1)]),
                    "binary_natural_mass_assumption",
                )
                pred = (p.argmax(1) > 0).astype(int)
                record(name + "_six_argmax_collapse", np.eye(2)[pred], "derived_binary_reference_only")
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", truth)
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print(
        [
            (r["key"], round(r["metrics"]["macro_f1"] * 100, 3), r["metrics"]["recall"])
            for r in sorted(rows, key=lambda r: -r["metrics"]["macro_f1"])
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.output)
