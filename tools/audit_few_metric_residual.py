"""Replay research heads and independently verify metrics, selection and support budgets."""

from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import read_json, verify_files, write_json
from fakeddit_v3.metric_kernel import angular_kernel, metric_state
from fakeddit_v3.workflow import feature_block


def run():
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    blocks = {s: feature_block(cfg["dataset"], study / f"{s}_cache", s) for s in ["train", "dev"]}
    root = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997")
    original = read_json(root / "train_selected_v1/plan.json")
    report = {}
    for name in ["metric_kernel_v1", "covariance_residual_v1"]:
        p = root / name
        verify_files(p)
        plan = read_json(p / "plan.json")
        assert plan["support"] == original["support"] and not plan["test_opened"]
        sel = plan["selection_ids"]
        assert sel == original["roles"]["selection"] and len(sel) == 377
        for ids in plan["support"].values():
            assert len(ids) == len(set(ids)) == 384 and not set(ids) & set(sel)
        idx = {sid: i for i, sid in enumerate(blocks["train"]["ids"])}
        si = [idx[sid] for sid in sel]
        raw = {
            "train_selection": probe_features(blocks["train"]["v"][si], blocks["train"]["t"][si], "vtr_raw"),
            "dev": probe_features(blocks["dev"]["v"], blocks["dev"]["t"], "vtr_raw"),
        }
        truth = read_json(p / "truth.json")
        assert truth["ids"] == blocks["dev"]["ids"]
        rows = read_json(p / "runs.json")
        saved = np.load(p / "scores.npz")
        references = {}
        maximum = 0.0
        for row in rows:
            key = row["key"]
            task = row["task"]
            split = row["split"]
            with np.load(p / "heads" / f"{key}.npz") as f:
                model = dict(f)
            if name == "metric_kernel_v1":
                rk = f"{task}_{row['seed']}"
                if rk not in references:
                    with np.load(p / "references" / f"{rk}.npz") as f:
                        references[rk] = dict(f)
                ref = references[rk]
                q = (raw[split] - ref["mean"]) / ref["scale"]
                k = angular_kernel(
                    ref, metric_state(ref, float(model["shrinkage"])), q, float(model["gamma"])
                )
                z = k @ model["coef"] + model["bias"]
            else:
                x = raw[split]
                z = x @ model["weight"].T + x * x @ model["quadratic"].T + model["bias"]
            y = np.asarray(
                truth[
                    ("selection_labels" if split == "train_selection" else "labels")
                    + ("2" if task == "2way" else "6")
                ]
            )
            actual = f1_score(y, z.argmax(1), average="macro", labels=np.arange(z.shape[1]), zero_division=0)
            assert abs(actual - row["metrics"]["macro_f1"]) < 1e-12
            if split == "dev":
                err = float(np.max(np.abs(z - saved[key])))
                maximum = max(maximum, err)
                assert err < 1e-7
        summary = []
        for family in read_json(p / "selection.json")["families"]:
            selected = family["selected"]
            best = max(family["candidates"], key=lambda r: (r["mean"], -abs(r["candidate"])))
            assert selected == best
            field = "family" if name == "metric_kernel_v1" else "kind"
            rr = [
                r
                for r in rows
                if r["split"] == "dev"
                and r["task"] == selected["task"]
                and r[field] == selected[field]
                and r["candidate"] == selected["candidate"]
            ]
            assert sorted(r["seed"] for r in rr) == [11, 23, 37, 53, 71]
            values = [r["metrics"]["macro_f1"] for r in rr]
            summary.append(
                dict(
                    task=selected["task"],
                    family=selected[field],
                    mean=float(np.mean(values)),
                    std=float(np.std(values, ddof=1)),
                )
            )
        report[name] = dict(records=len(rows), max_logit_error=maximum, selected=summary)
    out = Path("artifacts/fakeddit_v3/result_audits/few_metric_residual_v1")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
