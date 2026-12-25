"""Bounded all-label occlusion/deletion effects; no additive attribution claim."""

import math
import re
import time

import numpy as np
from PIL import ImageDraw


def explain_occlusion(
    predictor, image, text, initial, *, grid=6, group_size=1, spans=(), protected_spans=(), seconds=120
):
    if type(grid) is not int or grid not in (4, 6, 8):
        raise ValueError("Lưới ảnh phải là 4, 6 hoặc 8")
    if type(group_size) is not int or group_size not in (1, 2):
        raise ValueError("Cụm chữ phải gồm 1 hoặc 2 từ")
    if not isinstance(text, str) or not text.strip() or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid occlusion input/budget")
    before = np.asarray(initial["logits"], dtype=float)
    if before.shape not in ((2,), (6,)) or not np.isfinite(before).all():
        raise ValueError("Invalid initial occlusion scores")
    target = int(before.argmax())
    tokens = list(re.finditer(r"\S+", text))
    width = max(group_size, math.ceil(len(tokens) / 24))
    candidates = (
        list(spans)
        if spans
        else [
            [tokens[i].start(), tokens[min(i + width, len(tokens)) - 1].end()]
            for i in range(0, len(tokens), width)
        ]
    )
    if len(candidates) > 24:
        raise ValueError("Too many deletion spans")
    for a, b in [*candidates, *protected_spans]:
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError("Invalid Unicode deletion span")
    chosen = [
        (a, b)
        for a, b in candidates
        if text[a:b].strip()
        and (text[:a] + text[b:]).strip()
        and not any(a < y and b > x for x, y in protected_spans)
    ]
    w, h = image.size
    xs = sorted(set(i * w // grid for i in range(grid + 1)))
    ys = sorted(set(i * h // grid for i in range(grid + 1)))
    boxes = [
        (x1, y1, x2, y2)
        for y1, y2 in zip(ys, ys[1:], strict=False)
        for x1, x2 in zip(xs, xs[1:], strict=False)
    ]
    planned = len(boxes) + len(chosen)
    started = time.monotonic()
    rows = []
    interrupted = False
    failed = False

    def measure(changed_image, changed_text, kind, details):
        nonlocal interrupted, failed
        if time.monotonic() - started >= seconds:
            interrupted = True
            return False
        try:
            prediction = predictor(changed_image, changed_text)
        except ValueError as error:
            if str(error) in {"EMPTY_TITLE", "TEXT_CONTEXT_EXCEEDED"}:
                interrupted = True
                return False
            raise
        except (RuntimeError, MemoryError):
            failed = True
            return False
        after = np.asarray(prediction["logits"], dtype=float)
        if after.shape != before.shape or not np.isfinite(after).all():
            raise ValueError("Invalid intervention scores")
        delta = float(before[target] - after[target])
        rows.append(
            dict(
                kind=kind,
                pair=f"{kind}-{len(rows)}",
                control=False,
                target=target,
                rival=None,
                before=float(before[target]),
                after=float(after[target]),
                delta=delta,
                logits_before=before.tolist(),
                logits_after=after.tolist(),
                score_values_before=before.tolist(),
                score_values_after=after.tolist(),
                score_space="logit",
                score_kind="raw_target_logit",
                direction="decrease" if delta > 0 else "increase" if delta < 0 else "unchanged",
                **details,
            )
        )
        return True

    # Interleave image and text so a timeout does not always omit one modality.
    for i in range(max(len(boxes), len(chosen))):
        if i < len(boxes):
            x1, y1, x2, y2 = boxes[i]
            masked = image.copy()
            ImageDraw.Draw(masked).rectangle((x1, y1, x2 - 1, y2 - 1), fill=(123, 117, 104))
            if not measure(masked, text, "image", dict(x1=x1, y1=y1, x2=x2, y2=y2)):
                break
        if i < len(chosen):
            a, b = chosen[i]
            if not measure(image, text[:a] + text[b:], "text", dict(start=a, end=b, text=text[a:b])):
                break
    complete = len(rows) == planned and not interrupted and not failed
    reasons = ["OCCLUSION_EFFECT_NOT_CAUSAL"]
    if not complete:
        reasons.append("EXPLANATION_MEASUREMENT_FAILED" if failed else "EXPLANATION_BUDGET_EXCEEDED")
    return dict(
        method="occlusion_deletion_v1",
        target=target,
        rival=None,
        score_space="logit",
        score_kind="raw_target_logit",
        score_units="model_logit",
        complete=complete,
        evaluations=1 + len(rows),
        planned_evaluations=1 + planned,
        grid_size=grid,
        group_size=width,
        seconds_budget=seconds,
        latency_seconds=time.monotonic() - started,
        interventions=rows,
        evidence_status="insufficient",
        evidence_reason_codes=reasons,
        mask_fill=[123, 117, 104],
        offset_unit="unicode_code_point",
        skipped_spans=len(candidates) - len(chosen),
    )
