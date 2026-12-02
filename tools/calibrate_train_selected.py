"""Two/six-way temperature and review checks on the reserved train roles only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.calibration import reliability_svg
from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block


def confidence(z, y, temperature=1):
    z = np.asarray(z, dtype=float)
    y = np.asarray(y)
    if (
        z.ndim != 2
        or z.shape[1] not in [2, 6]
        or len(z) == 0
        or y.shape != (len(z),)
        or y.dtype.kind not in "iu"
        or not np.isin(y, range(z.shape[1])).all()
        or not np.isfinite(z).all()
        or not np.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Aligned finite two/six-way logits and labels required")
    z = z / temperature
    p = softmax(z, axis=1)
    c = p.max(1)
    correct = p.argmax(1) == y
    bins = []
    ece = 0
    for i in range(15):
        mask = (c >= i / 15) & (c < (i + 1) / 15 if i < 14 else c <= 1)
        n = int(mask.sum())
        a = float(correct[mask].mean()) if n else None
        m = float(c[mask].mean()) if n else None
        bins.append(dict(lower=i / 15, upper=(i + 1) / 15, count=n, accuracy=a, confidence=m))
        if n:
            ece += n / len(y) * abs(a - m)
    return dict(
        nll=float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y])),
        brier=float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1))),
        ece=float(ece),
        bins=bins,
    )


def risk(z, y, t, threshold):
    p = softmax(z / t, axis=1)
    mask = p.max(1) >= threshold
    pred = p.argmax(1)
    correct = pred == y
    return dict(
        threshold=float(threshold),
        coverage=float(mask.mean()),
        count=int(mask.sum()),
        risk=float((~correct[mask]).mean()) if mask.any() else None,
        recall_with_abstention=[
            float((mask & (pred == c) & (y == c)).sum() / (y == c).sum()) if (y == c).any() else None
            for c in range(z.shape[1])
        ],
    )


def execute(output):
    source = Path("results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1")
    verify_files(source)
    plan = read_json(source / "plan.json")
    chosen = read_json(source / "selection.json")["selected"]
    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(ref["study"])
    tr = feature_block(ref["dataset"], study / "train_cache", "train")
    idx = {k: i for i, k in enumerate(tr["ids"])}
    if tr["fingerprint"] != plan["train_fingerprint"]:
        raise ValueError("Changed train features")
    groups = {tr["group_ids"][idx[k]] for ids in plan["support"].values() for k in ids}
    roles = {}
    for role, ids in plan["roles"].items():
        ix = np.array([idx[k] for k in ids])
        gs = {tr["group_ids"][i] for i in ix}
        if groups & gs:
            raise ValueError("Roles overlap")
        groups |= gs
        roles[role] = ix
    reports = []
    arrays = {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                source=str(source),
                test_opened=False,
                fit_role="train.cal_fit",
                threshold_role="train.review",
                evaluation_role="train.cal_eval",
                roles=plan["roles"],
                max_risk=0.1,
                min_coverage=0.5,
                language_scope="No cross-language calibration validity claim",
            ),
        )
        for task in ["2way", "6way"]:
            c = chosen[task]
            for seed in [11, 23, 37, 53, 71]:
                key = f"{task}_balanced{c['balance']}_C{c['C']}_seed{seed}"
                with np.load(source / "heads" / (key + ".npz")) as h:
                    logits = {
                        r: predict_affine(h, probe_features(tr["v"][ix], tr["t"][ix], "vtr_raw"))
                        for r, ix in roles.items()
                        if r != "selection"
                    }
                ys = {
                    r: (tr["labels"][roles[r]] > 0).astype(int) if task == "2way" else tr["labels"][roles[r]]
                    for r in logits
                }
                result = minimize_scalar(
                    lambda a, z=logits["cal_fit"], y=ys["cal_fit"]: confidence(z, y, np.exp(a))["nll"],
                    bounds=(-5, 5),
                    method="bounded",
                )
                if not result.success:
                    raise ValueError("Temperature fitting failed")
                t = float(np.exp(result.x))
                curves = [risk(logits["review"], ys["review"], t, a) for a in np.linspace(0, 1, 101)]
                eligible = [
                    r for r in curves if r["risk"] is not None and r["risk"] <= 0.1 and r["coverage"] >= 0.5
                ]
                policy = max(eligible, key=lambda r: (r["coverage"], r["threshold"])) if eligible else None
                held = logits["cal_eval"]
                y = ys["cal_eval"]
                np.testing.assert_array_equal(held.argmax(1), softmax(held / t, axis=1).argmax(1))
                record = dict(
                    task=task,
                    seed=seed,
                    key=key,
                    temperature=t,
                    threshold=policy,
                    raw=confidence(held, y),
                    calibrated=confidence(held, y, t),
                    heldout_review=risk(held, y, t, policy["threshold"]) if policy else dict(review_all=True),
                    review_curve=curves,
                    accuracy_unchanged=True,
                )
                reports.append(record)
                reliability_svg(record["raw"], out / f"{key}_raw.svg")
                reliability_svg(record["calibrated"], out / f"{key}_calibrated.svg")
                for role, z in logits.items():
                    arrays[f"{key}_{role}"] = z
        # All temperatures and thresholds are saved before evaluating validate.
        write_json(out / "train_calibration.json", reports)
        dv = feature_block(ref["dataset"], study / "dev_cache", "dev")
        devrecords = []
        with np.load(source / "scores.npz") as scores:
            for r in reports:
                z = scores[r["key"]]
                y = (dv["labels"] > 0).astype(int) if r["task"] == "2way" else dv["labels"]
                devrecords.append(
                    dict(
                        task=r["task"],
                        seed=r["seed"],
                        raw=confidence(z, y),
                        calibrated=confidence(z, y, r["temperature"]),
                        review=risk(z, y, r["temperature"], r["threshold"]["threshold"])
                        if r["threshold"]
                        else dict(review_all=True),
                    )
                )
        write_json(out / "dev_report.json", devrecords)
        np.savez_compressed(out / "role_logits.npz", **arrays)
        seal_files(out)
    for task in ["2way", "6way"]:
        rr = [r for r in reports if r["task"] == task]
        print(
            task,
            "heldout raw/calibrated NLL",
            np.mean([r["raw"]["nll"] for r in rr]),
            np.mean([r["calibrated"]["nll"] for r in rr]),
            "threshold available",
            sum(r["threshold"] is not None for r in rr),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    execute(a.output)
