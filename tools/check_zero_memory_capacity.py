"""Check pseudo-memory capacity on fixed teacher margins; proxy and weights remain frozen."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import paired_space
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(output):
    source = Path("results/zero_shot/pipeline_search/dev_n2997/zero_pipeline_search_v1")
    verify_files(source)
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    s = Path(ref["study"])
    tr = feature_block(ref["dataset"], s / "train_cache", "train")
    dv = feature_block(ref["dataset"], s / "dev_cache", "dev")
    tr.pop("labels")
    p = load_prototypes(s / "prototypes", read_json(s / "bank.json"))
    aa = [unit(p[k].mean(1)) for k in ["image", "title"]]
    x, a = paired_space(tr["v"], tr["t"], *aa)
    q, _ = paired_space(dv["v"], dv["t"], *aa)
    x, q, a = [np.asarray(z, dtype=float) for z in [x, q, a]]
    teacher = x @ a.T
    base = q @ a.T
    with np.load(source / "states/6way_main_transport0.03.npz") as st:
        adjusted = teacher / 0.03 + st["bias"]
    with np.load(source / "states/6way_main_proxy_raw.npz") as st:
        proxy = softmax(q @ st["anchors"].T / 0.04, axis=1)
    rows = []
    arrays = {}
    quality = []
    ids = {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                code_sha256=file_hash(__file__),
                K=[100, 200],
                beta=[30, 100],
                true_labels_used_for_fit=False,
                test_opened=False,
                note="Exploratory capacity check; topK are pseudo-supports,not ground truth.",
            ),
        )
        for name, z in [("raw", teacher), ("transport", adjusted)]:
            for count in [100, 200]:
                selected = []
                fractions = []
                for c in range(6):
                    other = z.copy()
                    other[:, c] = -np.inf
                    margin = z[:, c] - other.max(1)
                    ix = np.argsort(-margin, kind="stable")[:count]
                    selected.append(ix)
                    fractions.append(float((margin[ix] > 0).mean()))
                selected = np.array(selected)
                ids[f"{name}_{count}"] = [[tr["ids"][i] for i in row] for row in selected]
                quality.append(dict(teacher=name, K=count, positive_teacher_margin_fraction=fractions))
                sim = (q @ x[selected.ravel()].T).reshape(len(q), 6, count)
                for beta in [30, 100]:
                    memory = (logsumexp(beta * sim, axis=2) - np.log(count)) / beta
                    combined = 0.5 * memory + 0.5 * base
                    for w in [0, 0.25, 0.5, 0.75, 1]:
                        value = (
                            combined
                            if w == 1
                            else proxy
                            if w == 0
                            else (1 - w) * proxy + w * softmax(100 * combined, axis=1)
                        )
                        key = f"{name}_K{count}_beta{beta}_memory{w}"
                        arrays[key] = value
                        rows.append(dict(key=key, metrics=metrics(dv["labels"], value.argmax(1))))
        write_json(out / "runs.json", rows)
        write_json(out / "pseudo_quality.json", quality)
        write_json(out / "pseudo_ids.json", ids)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        seal_files(out)
    print(
        [
            (r["key"], r["metrics"]["macro_f1"])
            for r in sorted(rows, key=lambda r: -r["metrics"]["macro_f1"])[:8]
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.output)
