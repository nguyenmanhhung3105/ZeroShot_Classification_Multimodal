"""Adapt verified v3 run metrics to the original v2 analytics presentation schema."""

import hashlib
import json
from pathlib import Path

import numpy as np

from fakeddit_v3.common import LABELS

root = Path(__file__).resolve().parents[1]
source = (
    root
    / "results/final_evaluation/metaclip2_worldwide/train3000_dev3000_test3000/2026-12-02T164324.080402_0000/results/final9000"
)
runs = json.loads((source / "runs.json").read_text())
checks = json.loads((source / "checksums.json").read_text())
assert hashlib.sha256((source / "runs.json").read_bytes()).hexdigest() == checks["runs.json"]
web = root / "src/fakeddit_v3/web"
entries = []


def agg(values):
    return dict(mean=float(np.mean(values)), std=float(np.std(values)))


for split in ["dev", "test"]:
    for task in ["2way", "6way"]:
        identity = f"final-v3-{split}-{task}"
        methods = []
        for method in ["zero_shot", "few_shot"]:
            rows = [r for r in runs if (r["split"], r["task"], r["method"]) == (split, task, method)]
            labels = ["Real", "Fake"] if task == "2way" else LABELS
            per_class = []
            for i, label in enumerate(labels):
                precisions = []
                for r in rows:
                    matrix = np.asarray(r["metrics"]["confusion"])
                    precisions.append(float(matrix[i, i] / matrix[:, i].sum()) if matrix[:, i].sum() else 0.0)
                per_class.append(
                    dict(
                        label=label,
                        support=rows[0]["metrics"]["support"][i],
                        precision=agg(precisions),
                        recall=agg([r["metrics"]["recall"][i] for r in rows]),
                        f1=agg([r["metrics"]["f1"][i] for r in rows]),
                    )
                )
            methods.append(
                dict(
                    key=method,
                    method=method,
                    regime="Few-shot" if method == "few_shot" else "Zero-shot contextual",
                    metrics={
                        m: agg([r["metrics"][m] for r in rows])
                        for m in ["accuracy", "macro_f1", "balanced_accuracy"]
                    },
                    seeds=len(rows),
                    samples=3000,
                    seed_type="support sampling" if method == "few_shot" else "batch grouping",
                    labels=labels,
                    per_class=per_class,
                    confusion=np.mean([r["metrics"]["confusion"] for r in rows], axis=0).tolist(),
                    seed_confusions=[
                        dict(seed=str(r["seed"]), matrix=r["metrics"]["confusion"]) for r in rows
                    ],
                    seed_metrics=[
                        dict(
                            seed=str(r["seed"]),
                            **{m: r["metrics"][m] for m in ["accuracy", "macro_f1", "balanced_accuracy"]},
                        )
                        for r in rows
                    ],
                )
            )
        entry = dict(
            id=identity,
            kind="fakeddit_comparison",
            dataset="fakeddit_" + task,
            model="metaclip2_worldwide",
            split=split,
            samples=3000,
            cohort=json.loads((source / "plan.json").read_text())["cohort"],
            source=str(source.relative_to(root)),
            methods=2,
        )
        payload = dict(
            **{k: v for k, v in entry.items() if k != "methods"},
            scope="Final runner v3; điểm contextual/few-shot không phải điểm baseline native đang demo. Std hiển thị là population std trên 5 seed.",
            sources=[dict(run=str(source.relative_to(root)), sha256=checks["runs.json"])],
            methods=methods,
            artifacts={},
            diagnostics={},
        )
        file = web / ("experiment-" + identity + ".json")
        file.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
        entry["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        entries.append(entry)
(web / "experiment-results.json").write_text(
    json.dumps(
        dict(version=1, audit="final9000/checksums.json", default=entries[0]["id"], runs=entries),
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
print("Exported 4 source-verified v3 experiment snapshots")
