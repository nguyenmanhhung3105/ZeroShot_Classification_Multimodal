"""Support-only fitting, group-isolated development and paired-seed comparison."""

import itertools
import time

import numpy as np

from .common import SEEDS, VERSION, digest, exclusive_output, seal_files, write_json
from .models import METHODS, fit_head, save_head


def metrics(truth, predicted):
    y = np.asarray(truth)
    pred = np.asarray(predicted)
    if (
        y.ndim != 1
        or y.shape != pred.shape
        or not len(y)
        or y.dtype.kind not in "iu"
        or pred.dtype.kind not in "iu"
    ):
        raise ValueError("Metrics require aligned integer predictions")
    if not np.isin(y, range(6)).all() or not np.isin(pred, range(6)).all():
        raise ValueError("Unknown six-class label")
    cm = np.zeros((6, 6), dtype=int)
    np.add.at(cm, (y, pred), 1)
    support = cm.sum(1)
    tp = cm.diagonal()
    recall = np.divide(tp, support, out=np.zeros(6), where=support > 0)
    denom = cm.sum(0) + support
    f1 = np.divide(2 * tp, denom, out=np.zeros(6), where=denom > 0)
    return dict(
        macro_f1=float(f1.mean()),
        accuracy=float(tp.sum() / len(y)),
        balanced_accuracy=float(recall.mean()),
        recall=recall.tolist(),
        f1=f1.tolist(),
        support=support.tolist(),
        confusion=cm.tolist(),
    )


def binary_metrics_from_six(truth, predicted):
    """Evaluate the fixed True=Real / other five=Fake mapping; no new classifier."""
    six = metrics(truth, predicted)  # Preserve strict six-label/input validation.
    cm6 = np.asarray(six["confusion"], dtype=int)
    cm = np.array([[cm6[0, 0], cm6[0, 1:].sum()], [cm6[1:, 0].sum(), cm6[1:, 1:].sum()]], dtype=int)
    support = cm.sum(1)
    tp = cm.diagonal()
    recall = np.divide(tp, support, out=np.zeros(2), where=support > 0)
    denominator = support + cm.sum(0)
    f1 = np.divide(2 * tp, denominator, out=np.zeros(2), where=denominator > 0)
    return dict(
        label_order=["Real", "Fake"],
        mapping="0=Real;1,2,3,4,5=Fake",
        macro_f1=float(f1.mean()),
        accuracy=float(tp.sum() / cm.sum()),
        balanced_accuracy=float(recall.mean()),
        recall=recall.tolist(),
        f1=f1.tolist(),
        support=support.tolist(),
        confusion=cm.tolist(),
    )


def select_support(rows, quota, seed):
    if quota < 1 or any(r["split"] != "train" for r in rows):
        raise ValueError("Support must come from train")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate support ID")
    selected = []
    used = set()
    for label in range(6):
        candidates = sorted(
            (r for r in rows if r["label"] == label),
            key=lambda r: digest([VERSION, seed, label, r["group_id"], r["id"]]),
        )
        chosen = []
        for row in candidates:
            if row["group_id"] in used:
                continue
            chosen.append(row["id"])
            used.add(row["group_id"])
            if len(chosen) == quota:
                break
        if len(chosen) != quota:
            raise ValueError(f"Insufficient support class {label}: {len(chosen)}/{quota}")
        selected += chosen
    return selected


def partition_validate(rows, seed=20261129):
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("Only official validate can be partitioned")
    groups = {}
    for row in rows:
        group = groups.setdefault(row["group_id"], dict(label=row["label"], rows=[]))
        if group["label"] != row["label"]:
            raise ValueError("Group has conflicting labels")
        group["rows"].append(row["id"])
    roles = ["dev_model", "cal_fit", "cal_eval", "dev_review"]
    result = {}
    for label in range(6):
        keys = sorted((k for k, g in groups.items() if g["label"] == label), key=lambda k: digest([seed, k]))
        exact = np.asarray([0.5, 0.2, 0.15, 0.15]) * len(keys)
        sizes = np.floor(exact).astype(int)
        for i in sorted(range(4), key=lambda i: (-(exact[i] - sizes[i]), i))[: len(keys) - int(sizes.sum())]:
            sizes[i] += 1
        if np.any(sizes < 1):
            raise ValueError(f"Insufficient validate groups class {label}")
        offset = 0
        for role, size in zip(roles, sizes, strict=True):
            for key in keys[offset : offset + size]:
                for sample_id in groups[key]["rows"]:
                    result[sample_id] = role
            offset += size
    if len(result) != len(rows):
        raise ValueError("Duplicate validate IDs")
    return result


def _block(block, split, role=None):
    if block.get("split") != split or role and block.get("role") != role:
        raise ValueError("Train/dev role mismatch; test is sealed")
    n = len(block["ids"])
    if len(set(block["ids"])) != n or any(len(block[k]) != n for k in ["v", "t", "labels", "group_ids"]):
        raise ValueError("Feature/label ID alignment mismatch")
    if not block.get("cohort") or not block.get("backbone"):
        raise ValueError("Missing experiment identity")


def run_grid(train, dev, config, output):
    _block(train, "train")
    _block(dev, "dev", "dev_model")
    if train["cohort"] != dev["cohort"] or train["backbone"] != dev["backbone"]:
        raise ValueError("Experiment identity mismatch")
    if set(train["ids"]) & set(dev["ids"]) or set(train["group_ids"]) & set(dev["group_ids"]):
        raise ValueError("Support/dev overlap")
    seeds = config.get("seeds", SEEDS)
    if bool(config.get("synthetic")) != bool(train.get("synthetic")) or bool(config.get("synthetic")) != bool(
        dev.get("synthetic")
    ):
        raise ValueError("Synthetic and real experiment modes must not be mixed")
    if seeds != SEEDS and not config.get("synthetic"):
        raise ValueError("Five locked seeds required")
    rows = [
        dict(id=i, label=int(y), group_id=g, split="train")
        for i, y, g in zip(train["ids"], train["labels"], train["group_ids"], strict=True)
    ]
    support = {str(seed): select_support(rows, config.get("quota", 64), seed) for seed in seeds}
    index = {i: n for n, i in enumerate(train["ids"])}
    grid = list(
        itertools.product(
            config.get("learning_rates", [0.001, 0.003]), config.get("weight_decays", [0.0001, 0.001, 0.01])
        )
    )
    if not grid:
        raise ValueError("Empty hyperparameter grid")
    if not config.get("synthetic") and (
        config.get("quota", 64) != 64
        or config.get("epochs", 200) != 200
        or grid != list(itertools.product([0.001, 0.003], [0.0001, 0.001, 0.01]))
    ):
        raise ValueError("Real pilot grid/quota/epochs differ from specification")
    selected = {}
    with exclusive_output(output) as stage:
        write_json(stage / "support.json", support)
        write_json(stage / "dev_labels.json", dict(ids=dev["ids"], labels=np.asarray(dev["labels"]).tolist()))
        write_json(stage / "config.json", config)
        from importlib.metadata import version
        from pathlib import Path

        from .common import file_hash

        identity = dict(
            cohort=train["cohort"],
            backbone=train["backbone"],
            train_cache=train.get("fingerprint"),
            dev_cache=dev.get("fingerprint"),
            source={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
            dependencies={p: version(p) for p in ["numpy", "torch", "Pillow"]},
            support_fingerprint=digest(support),
        )
        write_json(stage / "identity.json", identity)
        for method in METHODS:
            print(f"[FEW-SHOT] method={method}; seeds={len(seeds)}; grid={len(grid)}", flush=True)
            candidates = []
            for lr, wd in grid:
                trial = digest([method, lr, wd])[:12]
                runs = []
                for seed in seeds:
                    indices = [index[i] for i in support[str(seed)]]
                    started = time.perf_counter()
                    model = fit_head(
                        np.asarray(train["v"])[indices],
                        np.asarray(train["t"])[indices],
                        np.asarray(train["labels"])[indices],
                        method,
                        seed,
                        lr=lr,
                        weight_decay=wd,
                        epochs=config.get("epochs", 200),
                        batch_size=config.get("batch_size", 64),
                    )
                    training = time.perf_counter() - started
                    started = time.perf_counter()
                    model.predict(dev["v"], dev["t"])
                    cold = time.perf_counter() - started
                    started = time.perf_counter()
                    pred = model.predict(dev["v"], dev["t"])
                    inference = time.perf_counter() - started
                    path = stage / trial / str(seed)
                    save_head(
                        model,
                        path,
                        dict(
                            seed=seed,
                            support_ids=support[str(seed)],
                            identity=identity,
                            config=config,
                            lr=lr,
                            weight_decay=wd,
                        ),
                    )
                    np.savez_compressed(
                        path / "dev_logits.npz", **{k: v for k, v in pred.items() if v is not None}
                    )
                    write_json(path / "dev_ids.json", dev["ids"])
                    seal_files(path)
                    result = dict(
                        seed=seed,
                        metrics=metrics(dev["labels"], pred["logits"].argmax(1)),
                        training_seconds=training,
                        cold_inference_seconds=cold,
                        inference_seconds=inference,
                        artifact_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
                        parameters=sum(p.numel() for p in model.parameters()),
                        artifact=f"{trial}/{seed}",
                    )
                    runs.append(result)
                    print(
                        f"[HEAD DONE] {method}; lr={lr}; wd={wd}; seed={seed}; "
                        f"dev_macro_f1={result['metrics']['macro_f1']:.6f}; train_s={training:.2f}",
                        flush=True,
                    )
                values = [r["metrics"]["macro_f1"] for r in runs]
                aggregates = {}
                for metric in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]:
                    array = np.asarray([r["metrics"][metric] for r in runs])
                    aggregates[metric] = {
                        "mean": array.mean(axis=0).tolist(),
                        "std": array.std(axis=0, ddof=1).tolist() if len(runs) > 1 else None,
                    }
                candidates.append(
                    dict(
                        method=method,
                        lr=lr,
                        weight_decay=wd,
                        runs=runs,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        aggregates=aggregates,
                    )
                )
            write_json(stage / f"{method}_candidates.json", candidates)
            selected[method] = max(
                candidates,
                key=lambda r: (r["mean"], -r["runs"][0]["parameters"], r["weight_decay"], -r["lr"]),
            )
        summary = compare(selected, seeds)
        summary.update(
            cohort=train["cohort"],
            backbone=train["backbone"],
            dev_ids=dev["ids"],
            support=support,
            execution_mode="synthetic_demo" if config.get("synthetic") else "development",
            test_opened=False,
        )
        write_json(stage / "comparison.json", summary)
        import csv

        with (stage / "comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "execution_mode",
                    "method",
                    "macro_f1_mean",
                    "macro_f1_std",
                    "accuracy_mean",
                    "accuracy_std",
                    "balanced_accuracy_mean",
                    "balanced_accuracy_std",
                    "recall_mean",
                    "recall_std",
                    "parameters",
                    "training_seconds_mean",
                    "inference_seconds_mean",
                    "artifact_bytes_mean",
                ]
            )
            for method, trial in selected.items():
                a = trial["aggregates"]
                writer.writerow(
                    [
                        summary["execution_mode"],
                        method,
                        trial["mean"],
                        trial["std"],
                        a["accuracy"]["mean"],
                        a["accuracy"]["std"],
                        a["balanced_accuracy"]["mean"],
                        a["balanced_accuracy"]["std"],
                        a["recall"]["mean"],
                        a["recall"]["std"],
                        trial["runs"][0]["parameters"],
                        np.mean([r["training_seconds"] for r in trial["runs"]]),
                        np.mean([r["inference_seconds"] for r in trial["runs"]]),
                        np.mean([r["artifact_bytes"] for r in trial["runs"]]),
                    ]
                )
        seal_files(stage)
    return summary


def replay_metrics(run, truth, ids):
    from .common import read_json, safe_path, verify_files

    root = safe_path(run)
    verify_files(root)
    if ids != read_json(root / "dev_ids.json"):
        raise ValueError("Replay IDs/order mismatch")
    with np.load(root / "dev_logits.npz", allow_pickle=False) as data:
        return metrics(truth, data["logits"].argmax(1))


def compare(selected, seeds):
    simple = max(
        (selected[m] for m in ["image", "title", "concat_vt", "concat_vtr", "fixed"]),
        key=lambda r: (r["mean"], -r["runs"][0]["parameters"]),
    )
    gate = selected["gated"]
    deltas = [
        a["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
        for a, b in zip(gate["runs"], simple["runs"], strict=True)
    ]

    def recalls(r):
        return np.mean([x["metrics"]["recall"] for x in r["runs"]], axis=0)

    class_ok = all((recalls(gate) - recalls(simple))[c] >= -0.03 for c in [2, 1, 4])

    def cost(r, k):
        return float(np.mean([x[k] for x in r["runs"]]))

    eligible = (
        len(seeds) == 5
        and gate["mean"] - simple["mean"] >= 0.01
        and sum(d > 0 for d in deltas) >= 4
        and gate["mean"] > selected["fixed"]["mean"]
        and gate["mean"] > selected["fixed_capacity"]["mean"]
        and class_ok
        and cost(gate, "inference_seconds") <= 2 * cost(selected["concat_vtr"], "inference_seconds")
        and cost(gate, "artifact_bytes") <= 2 * cost(selected["concat_vtr"], "artifact_bytes")
    )
    return dict(
        methods=selected,
        selected_method="gated" if eligible else simple["method"],
        gate_selected=bool(eligible),
        paired_macro_f1_deltas=deltas,
        target_class_recall_tradeoff=(recalls(gate) - recalls(simple)).tolist(),
        complete=len(seeds) == 5,
        parameter_gap_fixed_capacity=selected["fixed_capacity"]["runs"][0]["parameters"]
        - gate["runs"][0]["parameters"],
        references=[
            dict(method="DCLIP", modality="image only", learning="zero shot", scores=None),
            dict(method="WaffleCLIP", modality="image only", learning="zero shot", scores=None),
        ],
    )
