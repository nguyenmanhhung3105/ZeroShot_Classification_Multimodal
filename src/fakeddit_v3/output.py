"""Independent prediction/evidence states with templates separate from computation."""

import json
from importlib.resources import files

import numpy as np
from jsonschema import validate

from .common import LABELS, VERSION


def prediction_record(
    logits,
    *,
    language,
    temperature=None,
    threshold=None,
    calibrated_languages=(),
    evidence=None,
    execution_mode="live_inference",
    metadata=None,
    branch_contributions=None,
    reason=None,
    method_version=None,
    task="6way",
):
    if task not in {"2way", "6way"}:
        raise ValueError("Only2way/6way outputs supported")
    labels = ["Real", "Fake"] if task == "2way" else LABELS
    evidence = evidence or dict(
        evidence_status="not_computed",
        evidence_reason_codes=["EXPLANATION_NOT_RUN"],
        spans=[],
        regions=[],
        interventions=[],
    )
    if logits is None:
        if not reason:
            raise ValueError("Invalid inputs require a reason code")
        label = None
        raw = None
        calibrated = None
        status = "invalid_input"
        reasons = [reason]
    else:
        z = np.asarray(logits, dtype=float)
        if z.shape != (len(labels),) or not np.isfinite(z).all():
            raise ValueError("Task/logit shape mismatch")

        def scores(temperature=1.0):
            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError("Invalid temperature")
            shifted = z / temperature - np.max(z / temperature)
            value = np.exp(shifted)
            return (value / value.sum()).tolist()

        raw = scores()
        label = int(z.argmax())
        calibrated = scores(temperature) if temperature is not None else None
        score = max(calibrated or raw)
        reasons = []
        if temperature is None:
            reasons.append("CALIBRATION_NOT_FITTED")
        if language not in calibrated_languages:
            reasons.append("LANGUAGE_CALIBRATION_UNVALIDATED")
        if threshold is None:
            reasons.append("REVIEW_THRESHOLD_NOT_FITTED")
        elif score < threshold:
            reasons.append("LOW_CONFIDENCE")
        status = "review_required" if reasons else "accepted"
    record = dict(
        schema_version="1.0",
        task=task,
        method_version=method_version or VERSION,
        labels=labels,
        predicted_label=label,
        predicted_name=labels[label] if label is not None else None,
        derived_group=("Real" if label == 0 else "Fake") if label is not None else None,
        raw_logits=np.asarray(logits).tolist() if logits is not None else None,
        raw_scores=raw,
        calibrated_scores=calibrated,
        temperature=temperature,
        calibration_status="calibrated" if temperature is not None else "uncalibrated",
        prediction_status=status,
        prediction_reason_codes=reasons,
        evidence_status=evidence["evidence_status"],
        evidence_reason_codes=evidence["evidence_reason_codes"],
        evidence=evidence,
        branch_contributions=branch_contributions
        if branch_contributions is not None
        else evidence.get("branch_contributions"),
        language=language,
        metadata=metadata or {},
        execution_mode=execution_mode,
        template_version="vi-v1",
    )
    record["explanation"] = render_template(record)
    validate_record(record)
    return record


def render_template(record, templates=None):
    templates = templates or json.loads(files("fakeddit_v3").joinpath("templates/vi.json").read_text())
    if record["prediction_status"] == "invalid_input":
        return templates["invalid"].format(reasons=", ".join(record["prediction_reason_codes"]))
    sentence = templates["prediction"].format(
        label=record["predicted_name"], status=record["prediction_status"]
    )
    if record["evidence_status"] == "available":
        return sentence + " " + templates["available"]
    return (
        sentence + " " + templates["unavailable"].format(reasons=", ".join(record["evidence_reason_codes"]))
    )


def validate_record(record):
    schema = json.loads(files("fakeddit_v3").joinpath("schemas/output.json").read_text())
    validate(record, schema)
    task = record.get("task", "6way")
    labels = ["Real", "Fake"] if task == "2way" else LABELS
    if task not in {"2way", "6way"} or record["labels"] != labels:
        raise ValueError("Taxonomy mismatch")
    if record["prediction_status"] == "invalid_input":
        if record["predicted_label"] is not None or record["raw_logits"] is not None:
            raise ValueError("Invalid input cannot predict")
    else:
        z = np.asarray(record["raw_logits"], dtype=float)
        if (
            z.shape != (len(labels),)
            or not np.isfinite(z).all()
            or int(z.argmax()) != record["predicted_label"]
        ):
            raise ValueError("Output label/logit mismatch")
        if record["predicted_name"] != labels[record["predicted_label"]]:
            raise ValueError("Output display taxonomy mismatch")
        for key in ["raw_scores", "calibrated_scores"]:
            if record[key] is not None:
                p = np.asarray(record[key], dtype=float)
                if (
                    p.shape != (len(labels),)
                    or not np.isfinite(p).all()
                    or np.any(p < 0)
                    or not np.isclose(p.sum(), 1)
                ):
                    raise ValueError("Invalid output scores")
                temperature = record["temperature"] if key == "calibrated_scores" else 1.0
                if temperature is None or not np.isfinite(temperature) or temperature <= 0:
                    raise ValueError("Scores require a valid temperature")
                shifted = z / temperature - np.max(z / temperature)
                expected = np.exp(shifted) / np.exp(shifted).sum()
                if not np.allclose(p, expected, atol=1e-7, rtol=1e-7):
                    raise ValueError("Output scores do not match logits/temperature")
        if record["derived_group"] != ("Real" if record["predicted_label"] == 0 else "Fake"):
            raise ValueError("Invalid derived group")
    if record["evidence_status"] != "available" and not record["evidence_reason_codes"]:
        raise ValueError("Missing evidence reason")
    evidence = record["evidence"]
    if (
        evidence.get("evidence_status") != record["evidence_status"]
        or evidence.get("evidence_reason_codes") != record["evidence_reason_codes"]
    ):
        raise ValueError("Evidence status/reason mismatch")
    if evidence.get("method") == "joint_integrated_gradients_v1":
        from .attribution import validate_attribution
        validate_attribution(evidence, record["raw_logits"])
    if "target" in evidence:
        if evidence["target"] != record["predicted_label"]:
            raise ValueError("Evidence target differs from prediction")
        if record["evidence_status"] == "available":
            rules = evidence.get("rules", {})
            pairs = evidence.get("selected_pairs", [])
            observed = {i["pair"] for i in evidence.get("interventions", []) if not i["control"]}
            if (
                not rules.get("audit_passed")
                or not rules.get("version")
                or not pairs
                or not set(pairs) <= observed
            ):
                raise ValueError("Available evidence lacks validated rules/selected interventions")
        title = record["metadata"].get("title")
        size = record["metadata"].get("image_size")
        for item in [*evidence.get("spans", []), *evidence.get("interventions", [])]:
            if "start" in item and title is not None:
                a, b = item["start"], item["end"]
                if (
                    type(a) is not int
                    or type(b) is not int
                    or not 0 <= a < b <= len(title)
                    or title[a:b] != item["text"]
                ):
                    raise ValueError("Evidence text offsets do not match original title")
            if "x1" in item and size is not None:
                x1, y1, x2, y2 = [item[k] for k in ["x1", "y1", "x2", "y2"]]
                if not all(type(x) is int for x in [x1, y1, x2, y2]) or not (
                    0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]
                ):
                    raise ValueError("Evidence image region outside displayed raster")
        for item in evidence.get("interventions", []):
            target, rival = evidence["target"], evidence.get("rival")
            if item["target"] != target or item.get("rival") != rival:
                raise ValueError("Intervention changed target/rival")
            values = []
            for when in ["before", "after"]:
                z = np.asarray(item[f"logits_{when}"], dtype=float)
                v = np.asarray(item.get(f"score_values_{when}", z), dtype=float)
                if z.shape != (len(labels),) or v.shape != z.shape or not np.isfinite([z, v]).all():
                    raise ValueError("Invalid saved intervention scores")
                space = evidence.get("score_space", "logit")
                if space == "logit" and not np.allclose(v, z, atol=1e-7, rtol=0):
                    raise ValueError("Logit explanation uses inconsistent score values")
                if space == "decision_score" and ((v < 0).any() or not np.isclose(v.sum(), 1)):
                    raise ValueError("Invalid saved decision scores")
                if when == "before" and not np.allclose(z, record["raw_logits"], atol=1e-6):
                    raise ValueError("Evidence initial logits differ from prediction")
                if (
                    type(target) is not int
                    or not 0 <= target < len(labels)
                    or (rival is not None and (type(rival) is not int or not 0 <= rival < len(labels)))
                ):
                    raise ValueError("Invalid explanation target/rival")
                value = float(v[target] - v[rival]) if rival is not None else float(v[target])
                if not np.isclose(value, item[when], rtol=0, atol=1e-7):
                    raise ValueError("Saved intervention score mismatch")
                values.append(value)
            delta = values[0] - values[1]
            direction = "decrease" if delta > 0 else "increase" if delta < 0 else "unchanged"
            if not np.isclose(delta, item["delta"], rtol=0, atol=1e-7) or item["direction"] != direction:
                raise ValueError("Saved intervention delta/direction mismatch")


def transfer_report(records):
    """Reviewed translations stay with source group and are reported per language."""
    from .evaluation import metrics

    groups = {}
    languages = {}
    for row in records:
        if not row.get("reviewer") or not row.get("translation_version"):
            raise ValueError("Reviewed translation metadata required")
        identity = (row["split"], row["role"], row["label"])
        prior = groups.setdefault(row["source_group_id"], identity)
        if prior != identity:
            raise ValueError("Translation group crosses splits/roles/labels")
        if row["split"] == "test":
            raise ValueError("Test evaluation is not enabled")
        languages.setdefault(row["language"], []).append(row)
    result = {}
    for language, rows in languages.items():
        if len({r["source_group_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate language/group observation")
        result[language] = dict(
            metrics=metrics([r["label"] for r in rows], [r["prediction"] for r in rows]),
            groups=[r["source_group_id"] for r in rows],
            calibration_validated=False,
        )
    return dict(languages=result, statistical_unit="source_group_id", native_news_validated=False)
