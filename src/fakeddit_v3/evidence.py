"""Fixed-target interventions. Occlusion is not a reproduction of RISE."""

import re
import time

import numpy as np


def explain(
    predictor,
    image,
    text,
    language,
    *,
    spans=None,
    protected_spans=(),
    budget=49,
    seconds=10.0,
    seed=11,
    rules=None,
):
    if type(budget) is not int or budget < 1 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Positive explanation budgets required")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nonempty original title required")

    def valid_span(span):
        return (
            isinstance(span, (list, tuple))
            and len(span) == 2
            and all(type(x) is int for x in span)
            and 0 <= span[0] < span[1] <= len(text)
        )

    if not isinstance(spans, (list, tuple, type(None))) or not isinstance(protected_spans, (list, tuple)):
        raise ValueError("Reviewed Unicode span lists required")
    protected = list(protected_spans)
    reviewed = list(spans or ())
    if any(not valid_span(s) for s in [*reviewed, *protected]):
        raise ValueError("Invalid Unicode offsets")
    ordered = sorted(reviewed)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("Overlapping reviewed spans")
    if any(not text[a:b].strip() or any(a < y and b > x for x, y in protected) for a, b in reviewed):
        raise ValueError("Empty span or protected name/negation overlap")
    rules = rules or {}
    score_space = rules.get("score_space", "logit")
    score_kind = rules.get(
        "score_kind", "raw_target_score" if score_space == "decision_score" else "raw_target_logit"
    )
    if score_space not in {"logit", "decision_score"}:
        raise ValueError("Unsupported explanation score space")
    if score_kind not in {"raw_target_logit", "raw_target_score", "fixed_rival_margin"} or (
        score_space == "decision_score" and score_kind == "raw_target_logit"
    ):
        raise ValueError("Unsupported explanation score")
    grid = rules.get("grid_size", 4)
    mask_mode = rules.get("mask_mode", "mean")
    min_delta = rules.get("min_delta", 0.1)
    if not isinstance(min_delta, (int, float)) or not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Finite nonnegative evidence threshold required")
    controls_required = rules.get("controls_per_intervention", 1)
    if type(controls_required) is not int or not 1 <= controls_required <= 8:
        raise ValueError("One to eight matched controls required")
    if type(grid) is not int or not 1 <= grid <= 8 or mask_mode not in {"mean", "blur"}:
        raise ValueError("Invalid occlusion settings")
    start = time.perf_counter()
    calls = 0
    truncated = False
    expected_shape = None

    def predict(img, title):
        nonlocal calls, truncated, expected_shape
        if calls >= budget or time.perf_counter() - start >= seconds:
            truncated = True
            return None
        calls += 1
        result = predictor(img, title)
        if time.perf_counter() - start > seconds:
            truncated = True
        logits = np.asarray(result["logits"], dtype=float)
        if logits.shape not in {(2,), (6,)} or not np.isfinite(logits).all():
            raise ValueError("Invalid intervention logits")
        if expected_shape is not None and logits.shape != expected_shape:
            raise ValueError("Intervention cannot change task dimension")
        expected_shape = logits.shape
        values = logits
        if score_space == "decision_score":
            values = np.asarray(result.get("scores"), dtype=float)
            if (
                values.shape != logits.shape
                or not np.isfinite(values).all()
                or (values < 0).any()
                or not np.isclose(values.sum(), 1, atol=1e-5)
            ):
                raise ValueError("Normalized decision scores required for this explanation space")
        return {**result, "logits": logits, "_explanation_values": values}

    initial = predict(image, text)
    if initial is None:
        raise ValueError("Initial prediction budget expired")
    target = int(initial["logits"].argmax())
    rivals = initial["_explanation_values"].copy()
    rivals[target] = -np.inf
    rival = int(rivals.argmax()) if score_kind == "fixed_rival_margin" else None

    def score(logits):
        return float(logits[target] - logits[rival]) if rival is not None else float(logits[target])

    before = score(initial["_explanation_values"])
    interventions = []
    span_records = []
    regions = []
    rng = np.random.default_rng(seed)

    def measure(img, title, kind, details):
        result = predict(img, title)
        if result is None:
            return None
        after = score(result["_explanation_values"])
        delta = before - after
        record = dict(
            kind=kind,
            target=target,
            score_kind=score_kind,
            rival=rival,
            before=before,
            after=after,
            delta=delta,
            logits_before=initial["logits"].tolist(),
            logits_after=result["logits"].tolist(),
            score_values_before=initial["_explanation_values"].tolist(),
            score_values_after=result["_explanation_values"].tolist(),
            score_space=score_space,
            direction="decrease" if delta > 0 else "increase" if delta < 0 else "unchanged",
            **details,
        )
        if initial.get("estimator_contributions") is not None:
            record["estimator_contributions_before"] = np.asarray(initial["estimator_contributions"]).tolist()
            record["estimator_contributions_after"] = np.asarray(result["estimator_contributions"]).tolist()
        if initial.get("alpha") is not None and initial.get("branches") is not None:
            # Preserve actual recomputed gate/branches, never reuse the initial gate.
            for when, prediction in [("before", initial), ("after", result)]:
                record[f"gate_weights_{when}"] = np.asarray(prediction["alpha"]).tolist()
                record[f"branch_logits_{when}"] = np.asarray(prediction["branches"]).tolist()
        interventions.append(record)
        return record

    # Reviewed offsets are safest for multilingual names/negation. No silent English tokenization of other scripts.
    omitted_spans = len(reviewed) > 8
    if not spans:
        text_reason = "UNSUPPORTED_SPAN_SEGMENTATION"
    else:
        text_reason = None
        for a, b in reviewed[:8]:
            if not (0 <= a < b <= len(text)) or any(a < y and b > x for x, y in protected):
                raise ValueError("Invalid span or protected name/negation overlap")
            changed = text[:a] + text[b:]
            if not changed.strip():
                continue
            record = dict(
                start=a,
                end=b,
                text=text[a:b],
                offset_unit="unicode_code_point",
                language=language,
                segmentation="reviewed_offsets_v1",
                rule="delete_original_span",
            )
            span_records.append(record)
            if budget - calls < 1 + controls_required:
                truncated = True
                break
            observed = measure(image, changed, "text", {**record, "control": False, "pair": f"text-{a}-{b}"})
            if observed is None:
                break
            tokens = list(re.finditer(r"\S+", text))
            candidates = []
            for i, token in enumerate(tokens):
                for end in tokens[i:]:
                    x, y = token.start(), end.end()
                    if x == a and y == b or any(x < q and y > p for p, q in protected):
                        continue
                    if not (text[:x] + text[y:]).strip():
                        continue
                    candidates.append((abs((y - x) - (b - a)), x, y))
            if candidates:
                difference = min(x[0] for x in candidates)
                pool = [x for x in candidates if x[0] == difference]
                indices = (
                    [int(rng.integers(len(pool)))]
                    if controls_required == 1
                    else rng.choice(len(pool), min(controls_required, len(pool)), replace=False)
                )
                for control_index in indices:
                    _, x, y = pool[control_index]
                    measure(
                        image,
                        text[:x] + text[y:],
                        "text",
                        dict(
                            start=x,
                            end=y,
                            text=text[x:y],
                            control=True,
                            pair=f"text-{a}-{b}",
                            size_difference=difference,
                            matched=difference == 0,
                            rule="random_token_aligned_deletion",
                            seed=seed,
                        ),
                    )
    width, height = image.size
    fill = tuple(rules.get("fill_rgb", [123, 117, 104]))
    if len(fill) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in fill):
        raise ValueError("Invalid occlusion fill")

    def occlude(box):
        # Encoder preprocessing also converts grayscale/palette inputs to RGB.
        altered = image.convert("RGB")
        if mask_mode == "mean":
            altered.paste(fill, box)
        else:
            from PIL import ImageFilter

            crop = altered.crop(box)
            try:
                blurred = crop.filter(
                    ImageFilter.GaussianBlur(radius=max(box[2] - box[0], box[3] - box[1]) / 4)
                )
                try:
                    altered.paste(blurred, box)
                finally:
                    blurred.close()
            finally:
                crop.close()
        return altered

    for row in range(grid):
        for col in range(grid):
            if budget - calls < 1 + controls_required:
                truncated = True
                break
            x1, x2 = col * width // grid, (col + 1) * width // grid
            y1, y2 = row * height // grid, (row + 1) * height // grid
            if x1 == x2 or y1 == y2:
                continue
            region = dict(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                coordinate_system="original_pixels_before_exif",
                rule=f"occlusion_grid{grid}_{mask_mode}",
                mask_mode=mask_mode,
                fill_rgb=fill,
            )
            regions.append(region)
            pair = f"image-{row}-{col}"
            altered = occlude((x1, y1, x2, y2))
            try:
                observed = measure(altered, text, "image", {**region, "control": False, "pair": pair})
            finally:
                altered.close()
            if observed is None:
                break
            locations = set()
            attempts = 0
            while len(locations) < controls_required and attempts < 128:
                attempts += 1
                x = int(rng.integers(width - (x2 - x1) + 1))
                y = int(rng.integers(height - (y2 - y1) + 1))
                if (x, y) in locations or (x, y) == (x1, y1):
                    continue
                locations.add((x, y))
                altered = occlude((x, y, x + x2 - x1, y + y2 - y1))
                try:
                    measure(
                        altered,
                        text,
                        "image",
                        dict(
                            x1=x,
                            y1=y,
                            x2=x + x2 - x1,
                            y2=y + y2 - y1,
                            control=True,
                            pair=pair,
                            matched=True,
                            size_difference=0,
                            rule="random_same_shape_occlusion",
                            mask_mode=mask_mode,
                            fill_rgb=fill,
                            seed=seed,
                        ),
                    )
                finally:
                    altered.close()
        if truncated:
            break
    selected = []
    for record in interventions:
        if record["control"]:
            continue
        controls = [
            r for r in interventions if r["control"] and r["pair"] == record["pair"] and r.get("matched")
        ]
        if len(controls) >= controls_required and record["delta"] > max(
            min_delta, max(r["delta"] for r in controls)
        ):
            selected.append(record["pair"])
    available = bool(
        selected
        and rules.get("audit_passed")
        and rules.get("version")
        and not truncated
        and not omitted_spans
    )
    reasons = []
    if not selected:
        reasons.append("NO_STABLE_LOCAL_EVIDENCE")
    if not rules.get("audit_passed") or not rules.get("version"):
        reasons.append("EXPLANATION_RULES_NOT_VALIDATED")
    if text_reason:
        reasons.append(text_reason)
    if omitted_spans:
        reasons.append("TEXT_SPAN_LIMIT_EXCEEDED")
    if any(
        len([c for c in interventions if c["control"] and c["pair"] == r["pair"] and c.get("matched")])
        < controls_required
        for r in interventions
        if not r["control"]
    ):
        reasons.append("MATCHED_CONTROLS_INSUFFICIENT")
    if truncated:
        reasons.append("EXPLANATION_BUDGET_EXCEEDED")
    contributions = None
    if score_space == "logit" and initial.get("alpha") is not None and initial.get("branches") is not None:
        branches = np.asarray(initial["branches"])
        branch_scores = branches[:, target] - branches[:, rival] if rival is not None else branches[:, target]
        contributions = (np.asarray(initial["alpha"]) * branch_scores).tolist()
    return dict(
        evidence_status="available" if available else "insufficient",
        evidence_reason_codes=reasons,
        target=target,
        score_kind=score_kind,
        rival=rival,
        branch_contributions=contributions,
        estimator_contributions=initial.get("estimator_contributions").tolist()
        if isinstance(initial.get("estimator_contributions"), np.ndarray)
        else initial.get("estimator_contributions"),
        score_space=score_space,
        score_units="uncalibrated_decision_score"
        if score_space == "decision_score"
        else initial.get("score_units", "model_logit"),
        spans=span_records,
        regions=regions,
        interventions=interventions,
        selected_pairs=selected if available else [],
        candidate_pairs=selected,
        controls_per_intervention=controls_required,
        budget=budget,
        evaluations=calls,
        latency_seconds=time.perf_counter() - start,
        rules=rules,
        method="occlusion_not_RISE",
    )
