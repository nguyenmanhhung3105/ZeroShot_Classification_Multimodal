"""Cross reference-pool and query-grouping variation without choosing either best seed."""

from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import batch_stata
from fakeddit_v3.refined_head import RepairedMemoryHead
from fakeddit_v3.workflow import feature_block


def run():
    root = Path("results/zero_shot/pipeline_search/dev_n2997")
    cfg = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(cfg["study"])
    tr = feature_block(cfg["dataset"], study / "train_cache", "train")
    tr.pop("labels")
    dv = feature_block(cfg["dataset"], study / "dev_cache", "dev")
    q = np.concatenate([np.sqrt(0.75) * dv["v"], np.sqrt(0.25) * dv["t"]], axis=1).astype(float)
    repaired = root / "teacher_repair_confirmation_v1"
    old = root / "refined_mix_confirmation_v1"
    verify_files(repaired)
    verify_files(old)
    rows, arrays = [], {}
    with exclusive_output(root / "context_reference_confirmation_v1") as out:
        (out / "states").mkdir()
        write_json(
            out / "plan.json",
            dict(
                train_fingerprint=tr["fingerprint"],
                dev_fingerprint=dv["fingerprint"],
                reference_seeds=[None, 11, 23, 37, 53, 71],
                grouping_seeds=[11, 23, 37, 53, 71],
                fusion_weights=[0.1, 0.15],
                likelihood_temperature=25,
                batch_size=75,
                fit_real_labels=0,
                test_opened=False,
                warning="Crossed reference/grouping factors;30 cells are not30 independent replications. Additional fusion weight.15 exploratory after.1/.25 screen.",
            ),
        )
        with np.load(old / "scores.npz") as previous:
            for name in ["full", "11", "23", "37", "53", "71"]:
                with np.load(repaired / "states" / f"{name}.npz") as saved:
                    state = dict(saved)
                head = RepairedMemoryHead(state)
                prior = head.predict(dv["v"], dv["t"])["scores"]
                anchors = unit(state["memory"].mean(1))
                base = previous[name]
                for seed in [11, 23, 37, 53, 71]:
                    result = batch_stata(q, anchors, seed, class_prior=prior, likelihood_temperature=25)
                    keybase = f"ref{name}_group{seed}"
                    np.savez_compressed(
                        out / "states" / f"{keybase}.npz",
                        prior=result["prior"],
                        posterior=result["posterior"],
                        groups=result["groups"],
                        anchors=anchors,
                    )
                    for weight in [0, 0.1, 0.15, 1]:
                        z = (1 - weight) * base + weight * result["posterior"]
                        key = f"{keybase}_w{weight}"
                        arrays[key] = z
                        rows.append(
                            dict(
                                key=key,
                                task="6way",
                                reference_seed=None if name == "full" else int(name),
                                grouping_seed=seed,
                                weight=weight,
                                metrics=metrics(dv["labels"], z.argmax(1)),
                            )
                        )
                print(name, "done", flush=True)
        write_json(out / "runs.json", rows)
        write_json(out / "truth.json", dict(ids=dv["ids"], labels6=dv["labels"].tolist()))
        np.savez_compressed(out / "scores.npz", **arrays)
        summary = []
        for weight in [0, 0.1, 0.15, 1]:
            rr = [r for r in rows if r["weight"] == weight]
            full = [r["metrics"]["macro_f1"] for r in rr if r["reference_seed"] is None]
            refs = [
                np.mean([r["metrics"]["macro_f1"] for r in rr if r["reference_seed"] == seed])
                for seed in [11, 23, 37, 53, 71]
            ]
            minrecall = []
            for r in rr:
                b = next(
                    x
                    for x in rows
                    if x["reference_seed"] == r["reference_seed"]
                    and x["grouping_seed"] == r["grouping_seed"]
                    and x["weight"] == 0
                )
                minrecall.append(float((np.array(r["metrics"]["recall"]) - b["metrics"]["recall"]).min()))
            entry = dict(
                weight=weight,
                full_reference_mean=float(np.mean(full)),
                full_reference_grouping_std=float(np.std(full, ddof=1)),
                reference_marginal_mean=float(np.mean(refs)),
                reference_marginal_std=float(np.std(refs, ddof=1)),
                worst_matched_recall_delta=min(minrecall),
            )
            summary.append(entry)
            print(entry, flush=True)
        write_json(out / "summary.json", summary)
        seal_files(out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
