"""Scalar temperature calibration and review policy on disjoint held-out roles."""

import math

import numpy as np

from .common import write_json


def probabilities(logits, temperature=1.0):
    z = np.asarray(logits, dtype=float)
    if (
        temperature <= 0
        or not np.isfinite(temperature)
        or z.ndim != 2
        or z.shape[1] != 6
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid six-class logits/temperature")
    z = z / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def confidence_metrics(logits, labels, temperature=1.0):
    p = probabilities(logits, temperature)
    y = np.asarray(labels)
    if len(y) != len(p) or not len(y) or y.dtype.kind not in "iu" or not np.isin(y, np.arange(6)).all():
        raise ValueError("Invalid calibration labels")
    confidence = p.max(1)
    correct = p.argmax(1) == y
    bins = []
    ece = 0.0
    for i in range(15):
        mask = (confidence >= i / 15) & (confidence < (i + 1) / 15 if i < 14 else confidence <= 1)
        n = int(mask.sum())
        accuracy = float(correct[mask].mean()) if n else None
        mean = float(confidence[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(accuracy - mean)
        bins.append(dict(lower=i / 15, upper=(i + 1) / 15, count=n, accuracy=accuracy, confidence=mean))
    z = np.asarray(logits, dtype=float) / temperature
    a = z.max(1)
    logden = a + np.log(np.exp(z - a[:, None]).sum(1))
    return dict(
        nll=float((logden - z[np.arange(len(y)), y]).mean()),
        brier=float(((p - np.eye(6)[y]) ** 2).sum(1).mean()),
        ece=float(ece),
        bins=bins,
    )


def fit_temperature(logits, labels):
    # Bounded golden section in log T, stable and independent of torch/backbone.
    def objective(log_t):
        return confidence_metrics(logits, labels, math.exp(log_t))["nll"]

    lo, hi = -5.0, 5.0
    ratio = (math.sqrt(5) - 1) / 2
    a = hi - ratio * (hi - lo)
    b = lo + ratio * (hi - lo)
    for _ in range(100):
        if objective(a) < objective(b):
            hi = b
            b = a
            a = hi - ratio * (hi - lo)
        else:
            lo = a
            a = b
            b = lo + ratio * (hi - lo)
    return math.exp((lo + hi) / 2)


def select_threshold(logits, labels, temperature=1.0, max_risk=0.10, min_coverage=0.50):
    p = probabilities(logits, temperature)
    y = np.asarray(labels)
    confidence_metrics(logits, y, temperature)
    correct = p.argmax(1) == y
    curve = []
    for threshold in np.linspace(0, 1, 101):
        mask = p.max(1) >= threshold
        n = int(mask.sum())
        coverage = n / len(y)
        risk = float((~correct[mask]).mean()) if n else None
        recall = []
        conditional = []
        per_class_coverage = []
        for c in range(6):
            group = y == c
            accepted = group & mask
            denominator = int(group.sum())
            accepted_n = int(accepted.sum())
            recall.append(float((accepted & correct).sum() / denominator) if denominator else None)
            conditional.append(float(correct[accepted].mean()) if accepted_n else None)
            per_class_coverage.append(accepted_n / denominator if denominator else None)
        curve.append(
            dict(
                threshold=float(threshold),
                coverage=coverage,
                risk=risk,
                count=n,
                recall_with_abstention=recall,
                conditional_recall=conditional,
                per_class_coverage=per_class_coverage,
            )
        )
    eligible = [
        r for r in curve if r["risk"] is not None and r["risk"] <= max_risk and r["coverage"] >= min_coverage
    ]
    selected = (
        max(eligible, key=lambda r: (r["coverage"], r["threshold"]))
        if eligible
        else dict(threshold=None, coverage=0.0, risk=None, count=0)
    )
    return {
        **selected,
        "review_all": not bool(eligible),
        "curve": curve,
        "max_risk": max_risk,
        "min_coverage": min_coverage,
    }


def reliability_svg(report, path):
    bars = []
    for i, b in enumerate(report["bins"]):
        if b["count"]:
            height = 200 * b["accuracy"]
            bars.append(
                f'<rect x="{40 + i * 20}" y="{220 - height}" width="18" height="{height}" fill="#307b78"><title>n={b["count"]}, confidence={b["confidence"]:.3f}</title></rect>'
            )
    from pathlib import Path

    Path(path).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 380 260"><rect width="380" height="260" fill="white"/><path d="M40 20V220H340M40 220L340 20" fill="none" stroke="#777"/>'
        + "".join(bars)
        + '<text x="90" y="250">Confidence bins (15); accuracy</text></svg>'
    )


def calibrate(fit, heldout, review, output, *, classifier_identity=None):
    """Each input has role, ids, group_ids, logits and labels; no test accepted."""
    from .common import exclusive_output, seal_files

    seen = set()
    for block, role in [(fit, "cal_fit"), (heldout, "cal_eval"), (review, "dev_review")]:
        if block.get("role") != role or block.get("split") != "dev":
            raise ValueError("Calibration role mismatch")
        groups = set(block["group_ids"])
        if seen & groups:
            raise ValueError("Calibration groups overlap")
        seen |= groups
        if len(block["ids"]) != len(block["labels"]):
            raise ValueError("Calibration ID alignment mismatch")
        if (
            len(set(block["ids"])) != len(block["ids"])
            or len(block["group_ids"]) != len(block["ids"])
            or set(block["labels"]) != set(range(6))
        ):
            raise ValueError("Calibration requires aligned IDs/groups and all six classes")
    candidate = fit_temperature(fit["logits"], fit["labels"])
    before = confidence_metrics(heldout["logits"], heldout["labels"])
    after = confidence_metrics(heldout["logits"], heldout["labels"], candidate)
    keep = after["nll"] < before["nll"] and after["brier"] <= before["brier"]
    temperature = candidate if keep else 1.0
    result = dict(
        classifier_identity=classifier_identity,
        temperature=temperature,
        candidate_temperature=candidate,
        status="calibrated" if keep else "uncalibrated",
        heldout_before=before,
        heldout_after=after,
        fit_ids=fit["ids"],
        heldout_ids=heldout["ids"],
        review_ids=review["ids"],
        fit_group_ids=fit["group_ids"],
        heldout_group_ids=heldout["group_ids"],
        review_group_ids=review["group_ids"],
        review=select_threshold(review["logits"], review["labels"], temperature),
    )
    with exclusive_output(output) as stage:
        write_json(stage / "calibration.json", result)
        reliability_svg(before, stage / "before.svg")
        reliability_svg(after, stage / "after.svg")
        seal_files(stage)
    return result
