"""Audit existing prompt banks and zero-shot readouts; train-selected variants labeled separately."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from fakeddit_v3.binary import group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.pair_structure import projected_pair_scores
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def branch(query, prompts, task, aggregation):
    if aggregation == "unit_mean":
        anchors = unit(prompts.mean(1))
        if task == "2way":
            anchors = group_anchors(anchors)
        return query @ anchors.T
    values = np.einsum("nd,cpd->ncp", query, prompts)
    groups = (
        [values[:, c] for c in range(6)]
        if task == "6way"
        else [values[:, 0], values[:, 1:].reshape(len(query), -1)]
    )
    if aggregation.startswith("prompt"):
        values = values[:, :, int(aggregation[-1])]
        return values if task == "6way" else np.column_stack([values[:, 0], values[:, 1:].mean(1)])
    if aggregation == "mean_score":
        return np.column_stack([v.mean(1) for v in groups])
    if aggregation == "max":
        return np.column_stack([v.max(1) for v in groups])
    if aggregation == "logmeanexp30":
        return np.column_stack([(logsumexp(30 * v, axis=1) - np.log(v.shape[1])) / 30 for v in groups])
    raise ValueError("Unknown aggregation")


def measure(y, z):
    pred = z.argmax(1)
    return dict(
        macro_f1=float(f1_score(y, pred, average="macro")),
        accuracy=float(accuracy_score(y, pred)),
        recall=recall_score(y, pred, average=None, zero_division=0).tolist(),
        confusion=confusion_matrix(y, pred).tolist(),
    )


def eligible_main(key, task=None):
    # Two-class row normalization maps each modality to approximately [+1,-1].
    # The heavier modality then wins every disagreement, discarding the other margin.
    if task == "2way" and "/row_std/" in key:
        return False
    if "/geometry/" in key:
        return "/class_conditioned/" in key
    return key.endswith(("/w0.25", "/w0.5", "/w0.75"))


def all_scores(v, t, banks, task):
    result = {}
    for name, p in banks.items():
        for aggregation in [
            "unit_mean",
            "mean_score",
            "max",
            "logmeanexp30",
            "prompt0",
            "prompt1",
            "prompt2",
        ]:
            image, title = [branch(q, p[k], task, aggregation) for q, k in [(v, "image"), (t, "title")]]
            for scale in ["raw", "row_std", "prob100_25"]:
                if scale == "row_std":
                    a, b = [
                        (z - z.mean(1, keepdims=True)) / np.maximum(z.std(1, keepdims=True), 1e-6)
                        for z in [image, title]
                    ]
                elif scale == "prob100_25":
                    a, b = softmax(100 * image, axis=1), softmax(25 * title, axis=1)
                else:
                    a, b = image, title
                for w in [0, 0.25, 0.5, 0.75, 1]:
                    result[f"{name}/{aggregation}/{scale}/w{w}"] = w * a + (1 - w) * b
        # Existing geometric hypothesis and two matched controls, not semantic entailment.
        ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
        if task == "2way":
            ai, at = group_anchors(ai), group_anchors(at)
        for mode in ["class_conditioned", "shared_cosine_control", "permuted_classes_control"]:
            for weight in [0.1, 0.25]:
                result[f"{name}/geometry/{mode}/r{weight}"] = projected_pair_scores(
                    v, t, ai, at, mode=mode, relation_weight=weight
                )["scores"]
    return result


def execute(output):
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    selection_ids = read_json(source / "plan.json")["roles"]["selection"]
    idx = {k: i for i, k in enumerate(tr["ids"])}
    ix = [idx[k] for k in selection_ids]
    paths = dict(
        main=study / "prototypes",
        observable=Path("artifacts/fakeddit_v3/diagnostics/observable_prompts_v1/prototypes"),
        style=Path("artifacts/fakeddit_v3/diagnostics/observable_style_rewrite_v1/prototypes"),
    )
    banks = {}
    encoder = read_json(study / "train_cache/metadata.json")["identity"]["encoder"]
    for name, path in paths.items():
        bank = read_json(path / "metadata.json")["bank"]
        p = load_prototypes(path, bank)
        for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
            if p["metadata"]["identity"]["encoder"][key] != encoder[key]:
                raise ValueError("Prompt/query encoder identity mismatch")
        banks[name] = p
    selected = {}
    trainmetrics = {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="zero-readout-audit-v3",
                code_sha256=file_hash(__file__),
                prompt_sources={k: str(v) for k, v in paths.items()},
                new_text_encodings=0,
                new_image_encodings=0,
                test_opened=False,
                selection_ids=selection_ids,
                bank_history="Existing banks already exposed to prior dev; not newly blind-designed prompts.",
                strict_reference="main/unit_mean/raw/w0.75",
                selected_status="Readout/prompt selection uses377 labeled train rows: label-informed tuning, not strict untuned zero-shot.",
                binary_pooling="unit_mean normalizes grouped class anchors; other reducers pool true3 vs fake15 prompts; max is cardinality-biased control.",
                scaling="row_std is per sample across classes; binary row_std discards margin magnitudes. Prob scales100/25 uncalibrated.",
            ),
        )
        for task in ["2way", "6way"]:
            y = (tr["labels"][ix] > 0).astype(int) if task == "2way" else tr["labels"][ix]
            arrays = all_scores(tr["v"][ix], tr["t"][ix], banks, task)
            trainmetrics[task] = {k: measure(y, z) for k, z in arrays.items()}
            selected[task] = max(
                sorted(k for k in arrays if eligible_main(k, task)),
                key=lambda k: trainmetrics[task][k]["macro_f1"],
            )
        write_json(out / "train_selection.json", dict(selected=selected, metrics=trainmetrics))
        dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
        if (
            len(dv["ids"]) != 2997
            or dv["cohort"] != tr["cohort"]
            or dv["backbone"] != tr["backbone"]
            or set(dv["group_ids"]) & set(tr["group_ids"])
        ):
            raise ValueError("Split identity mismatch")
        rows = []
        scores = {}
        branch_stats = {}
        changes = {}
        for task in ["2way", "6way"]:
            y = (dv["labels"] > 0).astype(int) if task == "2way" else dv["labels"]
            arrays = all_scores(dv["v"], dv["t"], banks, task)
            baseline = arrays["main/unit_mean/raw/w0.75"].argmax(1)
            for k, z in arrays.items():
                key = task + "/" + k
                scores[key] = z
                rows.append(
                    dict(
                        key=key,
                        task=task,
                        method=k,
                        selected_on_train=(selected[task] == k),
                        metrics=measure(y, z),
                    )
                )
            pred = arrays[selected[task]].argmax(1)
            changes[task] = dict(
                selected=selected[task],
                corrected_ids=[
                    k for k, a, b, c in zip(dv["ids"], baseline, pred, y, strict=True) if a != c and b == c
                ],
                broken_ids=[
                    k for k, a, b, c in zip(dv["ids"], baseline, pred, y, strict=True) if a == c and b != c
                ],
            )
            branch_stats[task] = {}
            for name, p in banks.items():
                si, st = [
                    branch(q, p[k], task, "unit_mean") for q, k in [(dv["v"], "image"), (dv["t"], "title")]
                ]
                branch_stats[task][name] = dict(
                    image_std_mean=float(si.std(1).mean()),
                    title_std_mean=float(st.std(1).mean()),
                    prompt_cosine_image=(unit(p["image"].mean(1)) @ unit(p["image"].mean(1)).T).tolist(),
                    prompt_cosine_title=(unit(p["title"].mean(1)) @ unit(p["title"].mean(1)).T).tolist(),
                )
            print(
                task,
                "baseline",
                measure(y, arrays["main/unit_mean/raw/w0.75"])["macro_f1"],
                "train-selected",
                selected[task],
                measure(y, arrays[selected[task]])["macro_f1"],
                flush=True,
            )
        write_json(out / "runs.json", rows)
        write_json(out / "changed_samples.json", changes)
        write_json(out / "branch_stats.json", branch_stats)
        write_json(
            out / "truth.json",
            dict(
                ids=dv["ids"], labels2=(dv["labels"] > 0).astype(int).tolist(), labels6=dv["labels"].tolist()
            ),
        )
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.output)
