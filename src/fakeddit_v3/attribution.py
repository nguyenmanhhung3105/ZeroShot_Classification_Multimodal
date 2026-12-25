"""Joint image/text integrated gradients, with explicit baseline and residual.

Explains classifier logits, not probabilities or semantic truth. No input occlusion.
Only scorers with a parity-checked differentiable implementation are supported.
"""

import base64
import re
import time
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps


def integrate(score, image, embeddings, image_base, text_base, *, steps=16, seconds=30):
    """Gauss-Legendre path integral for every class. Residuals are never redistributed."""
    import torch

    if type(steps) is not int or not 2 <= steps <= 128 or seconds <= 0:
        raise ValueError("Invalid attribution budget")
    start = time.monotonic()
    with torch.no_grad():
        before = score(image, embeddings).detach().float()
        base = score(image_base, text_base).detach().float()
    if before.ndim != 1 or base.shape != before.shape:
        raise ValueError("One score per class required")
    ig_image = torch.zeros((len(before), *image.shape), device=image.device)
    ig_text = torch.zeros((len(before), *embeddings.shape), device=embeddings.device)
    completed = 0
    # Each completed step is a prefix of the fixed integration grid. A timeout
    # returns unavailable rather than rescaling that prefix into a false integral.
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    for node, weight in zip(nodes, weights, strict=True):
        if time.monotonic() - start >= seconds:
            break
        # alpha=u² concentrates samples near the zero baseline. The
        # Jacobian 2u preserves the original straight-line integral.
        u = float((node + 1) / 2)
        alpha = u * u
        weight *= 2 * u
        x = (image_base + alpha * (image - image_base)).detach().requires_grad_(True)
        e = (text_base + alpha * (embeddings - text_base)).detach().requires_grad_(True)
        values = score(x, e)
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite attribution score")
        for c in range(len(values)):
            gx, ge = torch.autograd.grad(values[c], (x, e), retain_graph=c + 1 < len(values))
            ig_image[c].add_(gx.detach().float(), alpha=float(weight / 2))
            ig_text[c].add_(ge.detach().float(), alpha=float(weight / 2))
        completed += 1
    if completed != steps:
        return dict(complete=False, steps_completed=completed, steps=steps)
    image_values = (ig_image * (image - image_base)).sum(dim=(1, 2))
    text_values = (ig_text * (embeddings - text_base)).sum(dim=(1, 3))
    residual = before - base - image_values.sum(dim=(1, 2)) - text_values.sum(dim=1)
    if not all(torch.isfinite(v).all() for v in (image_values, text_values, before, base, residual)):
        raise ValueError("Nonfinite attribution")
    return dict(
        complete=True,
        steps=steps,
        steps_completed=completed,
        image_values=image_values.cpu().numpy(),
        text_values=text_values.cpu().numpy(),
        logits=before.cpu().numpy(),
        baseline=base.cpu().numpy(),
        residual=residual.cpu().numpy(),
    )


def integrate_adaptive(score, image, embeddings, image_base, text_base, *, steps=128, seconds=30):
    """Split intervals with large local completeness error; never correct residuals."""
    import torch

    if type(steps) is not int or not 8 <= steps <= 128 or seconds <= 0:
        raise ValueError("Invalid adaptive attribution budget")
    started = time.monotonic()
    evaluations = 0
    endpoints = {}
    nodes, weights = np.polynomial.legendre.leggauss(4)
    dx, de = image - image_base, embeddings - text_base

    def endpoint(alpha):
        if alpha not in endpoints:
            with torch.no_grad():
                values = score(image_base + alpha * dx, text_base + alpha * de).detach().float()
            if values.ndim != 1 or not torch.isfinite(values).all():
                raise ValueError("Invalid adaptive attribution score")
            endpoints[alpha] = values.cpu().numpy().astype(np.float64)
        return endpoints[alpha]

    before, base = endpoint(1.0), endpoint(0.0)
    tolerance = .0001 + .005 * np.abs(before - base)

    def interval(a, b):
        nonlocal evaluations
        left, right = endpoint(a), endpoint(b)
        gi = torch.zeros((len(before), *image.shape), device=image.device)
        gt = torch.zeros((len(before), *embeddings.shape), device=embeddings.device)
        for node, weight in zip(nodes, weights, strict=True):
            if time.monotonic() - started >= seconds:
                return None
            alpha = a + (float(node) + 1) * (b - a) / 2
            x = (image_base + alpha * dx).detach().requires_grad_(True)
            e = (text_base + alpha * de).detach().requires_grad_(True)
            values = score(x, e)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite attribution score")
            for c in range(len(values)):
                gx, ge = torch.autograd.grad(values[c], (x, e), retain_graph=c + 1 < len(values))
                gi[c].add_(gx.detach().float(), alpha=float(weight * (b - a) / 2))
                gt[c].add_(ge.detach().float(), alpha=float(weight * (b - a) / 2))
            evaluations += 1
        vi = (gi * dx).sum((1, 2)).cpu().numpy().astype(np.float64)
        vt = (gt * de).sum((1, 3)).cpu().numpy().astype(np.float64)
        error = right - left - vi.sum((1, 2)) - vt.sum(1)
        if not all(np.isfinite(v).all() for v in (vi, vt, error)):
            raise ValueError("Nonfinite adaptive attribution")
        return dict(a=a, b=b, image_values=vi, text_values=vt, error=error)

    first = interval(0.0, 1.0)
    if first is None:
        return dict(complete=False, steps=steps, steps_completed=evaluations)
    leaves = [first]
    reason = "max_steps"
    while True:
        local_error = np.sum([np.abs(leaf["error"]) for leaf in leaves], axis=0)
        if np.all(local_error <= tolerance):
            reason = "converged"
            break
        if time.monotonic() - started >= seconds:
            reason = "time_budget"
            break
        if evaluations + 8 > steps:
            break
        index = max(range(len(leaves)), key=lambda i: float(np.max(np.abs(leaves[i]["error"]) / tolerance)))
        parent = leaves[index]
        mid = (parent["a"] + parent["b"]) / 2
        left = interval(parent["a"], mid)
        right = interval(mid, parent["b"]) if left is not None else None
        if right is None:
            reason = "time_budget"
            break  # A half-finished split never replaces its complete parent.
        leaves[index:index + 1] = [left, right]
    vi = np.sum([leaf["image_values"] for leaf in leaves], axis=0)
    vt = np.sum([leaf["text_values"] for leaf in leaves], axis=0)
    return dict(
        complete=True, steps=evaluations, steps_completed=evaluations,
        image_values=vi, text_values=vt, logits=before, baseline=base,
        residual=before - base - vi.sum((1, 2)) - vt.sum(1),
        adaptive_stop_reason=reason, interval_count=len(leaves),
        local_error_bound=local_error,
    )


def refine_integral(score, x, e, x0, e0, *, steps, seconds, adaptive_first=False):
    """Keep a complete grid on timeout. Never add the residual to a feature."""
    start = time.monotonic()
    best = None
    pending = None
    remaining = seconds
    attempts = []

    def finish(result, reason):
        result["integration_diagnostic"] = dict(
            stop_reason=reason,
            elapsed_seconds=time.monotonic() - start,
            budget_seconds=seconds,
            attempts=attempts,
        )
        return result

    while True:
        selected = score if pending is None else lambda a, b, indices=pending: score(a, b)[indices]
        adaptive = steps >= 64 or adaptive_first and steps >= 8
        quadrature = integrate_adaptive if adaptive else integrate
        result = quadrature(selected, x, e, x0, e0, steps=steps, seconds=remaining)
        attempts.append(dict(
            steps=steps, steps_completed=result["steps_completed"], complete=result["complete"],
            quadrature="adaptive_gauss_legendre" if adaptive else "gauss_legendre",
        ))
        if not result["complete"]:
            return finish(best if best is not None else result, "time_budget")
        if best is None:
            best = result
            best["class_steps"] = [result["steps_completed"]] * len(best["logits"])
        else:
            for j, c in enumerate(pending):
                if abs(result["residual"][j]) < abs(best["residual"][c]):
                    for key in ("image_values", "text_values", "residual"):
                        best[key][c] = result[key][j]
                    best["class_steps"][c] = result["steps_completed"]
            best["steps"] = best["steps_completed"] = max(best["class_steps"])
        limit = 0.001 + 0.05 * np.abs(best["logits"] - best["baseline"])
        pending = np.flatnonzero(np.abs(best["residual"]) > limit).tolist()
        remaining = seconds - (time.monotonic() - start)
        if not pending:
            return finish(best, "converged")
        if remaining <= 0:
            return finish(best, "time_budget")
        if steps >= 128:
            return finish(best, "max_steps")
        next_steps = min(128, steps * 2)
        steps = next_steps


def feature_scores(model, v, t):
    """Exact affine head terms, independent of the IG path and its baseline."""
    v, t = np.asarray(v)[0], np.asarray(t)[0]
    d = len(v)
    w = np.asarray(model["weight"], dtype=float)
    relation = np.concatenate([np.abs(v - t), v * t, [v @ t]])
    return dict(
        image=(w[:, :d] @ v).tolist(),
        title=(w[:, d : 2 * d] @ t).tolist(),
        relation=(w[:, 2 * d :] @ relation).tolist(),
        bias=np.asarray(model["bias"]).reshape(-1).tolist(),
    )


def scorer(service, task):
    """Use frozen production parameters, with no new classifier fitting."""
    import torch

    from .binary import group_anchors
    from .zero_demo import FrozenPromptHead

    head = service.head
    if isinstance(head, FrozenPromptHead):
        anchors = {k: group_anchors(v) if task == "2way" else v for k, v in head.anchors.items()}

        def forward(v, t):
            def tensor(a):
                return torch.as_tensor(a, device=v.device, dtype=v.dtype)

            return (0.75 * v @ tensor(anchors["image"]).T + 0.25 * t @ tensor(anchors["title"]).T)[0]

        return forward
    if getattr(head, "method", None) == "fewshot_flat":
        model = head.models[task]

        def forward(v, t):
            h = torch.cat([v, t, (v - t).abs(), v * t, (v * t).sum(1, keepdim=True)], dim=1)
            weight = torch.as_tensor(model["weight"], device=h.device, dtype=h.dtype)
            bias = torch.as_tensor(model["bias"], device=h.device, dtype=h.dtype)
            return (h @ weight.T + bias)[0]

        return forward
    raise ValueError("ATTRIBUTION_SCORER_UNSUPPORTED")


def text_embedding_layer(model):
    """Resolve native CLIP, CustomTextCLIP or an HF text tower via public APIs."""
    for tower in (model, getattr(model, "text", None)):
        if tower is None:
            continue
        layer = getattr(tower, "token_embedding", None)
        if callable(getattr(layer, "register_forward_hook", None)):
            return layer
        transformer = getattr(tower, "transformer", None)
        getter = getattr(transformer, "get_input_embeddings", None)
        if callable(getter):
            layer = getter()
            if callable(getattr(layer, "register_forward_hook", None)):
                return layer
    raise ValueError("ATTRIBUTION_TEXT_EMBEDDING_UNSUPPORTED")


def _group_values(result, text, offsets, height, width):
    regions = []
    for y1, y2 in zip(range(0, height, 14), range(14, height + 14, 14), strict=True):
        for x1, x2 in zip(range(0, width, 14), range(14, width + 14, 14), strict=True):
            regions.append(
                dict(
                    x1=x1,
                    y1=y1,
                    x2=min(x2, width),
                    y2=min(y2, height),
                    values=result["image_values"][:, y1:y2, x1:x2].sum((1, 2)).tolist(),
                )
            )

    words = []
    for match in re.finditer(r"\S+", text):
        # Allocate tokens that cross word boundaries by character overlap.
        values = np.zeros(len(result["text_values"]))
        for i, (a, b) in enumerate(offsets):
            if b > a:
                overlap = max(0, min(b, match.end()) - max(a, match.start()))
                values += result["text_values"][:, i] * overlap / (b - a)
        words.append(dict(start=match.start(), end=match.end(), text=match[0], values=values.tolist()))
    return regions, words


def local_sensitivity(score, x, embeddings):
    """Squared gradient norms per pixel/token at the actual input, before pooling."""
    import torch

    pixels = x.detach().requires_grad_(True)
    tokens = embeddings.detach().requires_grad_(True)
    scores = score(pixels, tokens)
    image_energy, token_energy = [], []
    for i, scalar in enumerate(scores):
        gx, ge = torch.autograd.grad(scalar, (pixels, tokens), retain_graph=i + 1 < len(scores))
        image_energy.append(gx.float().square().sum((0, 1)))
        token_energy.append(ge.float().square().sum((0, 2)))
    return dict(
        image_values=torch.stack(image_energy).cpu().numpy(),
        text_values=torch.stack(token_energy).cpu().numpy(),
    )


def explain_relevance(
    service, image, text, task, expected_logits, *, seconds=30, steps=16, context_stages=None
):
    """Input pixels and token embeddings -> all-class signed contributions."""
    import torch
    import torch.nn.functional as F

    from .dataset import normalize_title

    out = dict(
        method="joint_integrated_gradients_v1",
        evidence_status="insufficient",
        evidence_reason_codes=["ATTRIBUTION_NOT_VALIDATED"],
        target=int(np.argmax(expected_logits)),
    )
    started = time.monotonic()
    handle = None
    stage = "scorer"
    try:
        if context_stages is None:
            head_score = scorer(service, task)
        else:
            # StatA includes discrete neighbour selection. Explain only the
            # actual anchor cosine, never pass it off as the final decision.
            context = service.head.contexts[task]
            out.update(context_stages=context_stages, score_scope="anchor_cosine")
            expected_logits = context_stages["anchor_scores"]

            def head_score(v, t):
                anchors = torch.as_tensor(context.anchors, device=v.device, dtype=v.dtype)
                q = torch.cat([np.sqrt(0.75) * v, np.sqrt(0.25) * t], dim=1)
                return (q @ anchors.T)[0]

        stage = "encoder_contract"
        encoder = service.encoder
        model = encoder.model
        hf = encoder.tokenizer.tokenizer
        text = normalize_title(text)
        cleaned = encoder.tokenizer.clean_fn(text)
        # Offset maps must refer to the exact displayed original title.
        if cleaned != text:
            raise ValueError("ATTRIBUTION_TEXT_NORMALIZATION_UNSUPPORTED")
        stage = "token_offsets"
        packed = hf(
            [text],
            add_special_tokens=True,
            truncation=False,
            padding="max_length",
            max_length=encoder.context,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids = encoder.tokenizer([text], context_length=encoder.context).to(encoder.device)
        if not torch.equal(packed["input_ids"].to(ids.device), ids):
            raise ValueError("ATTRIBUTION_TOKEN_PARITY_FAILED")
        stage = "text_embedding"
        embedding_layer = text_embedding_layer(model)
        with torch.no_grad():
            actual_e = embedding_layer(ids).detach()
        offsets = packed["offset_mapping"][0].tolist()
        base_e = actual_e.clone()
        for i, (a, b) in enumerate(offsets):
            if b > a:
                base_e[:, i] = 0
        x = encoder.preprocess(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0).to(encoder.device)
        x = x.detach().float()
        base_x = torch.zeros_like(x)
        current = [actual_e]
        handle = embedding_layer.register_forward_hook(lambda module, args, output: current[0])

        def score(pixels, embeddings):
            current[0] = embeddings
            v = F.normalize(model.encode_image(pixels).float(), dim=-1)
            t = F.normalize(model.encode_text(ids).float(), dim=-1)
            return head_score(v, t)

        height, width = x.shape[-2:]
        # Display the exact raster seen by the encoder, including its crop.
        mean = torch.tensor(model.visual.image_mean, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(model.visual.image_std, device=x.device).view(1, 3, 1, 1)
        rgb = ((x * std + mean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        stage = "score_parity"
        with torch.enable_grad():
            with torch.no_grad():
                v = F.normalize(model.encode_image(x).float(), dim=-1)
                t = F.normalize(model.encode_text(ids).float(), dim=-1)
                native = head_score(v, t).cpu().numpy()
            if not np.allclose(native, expected_logits, atol=2e-4, rtol=2e-4):
                raise ValueError("ATTRIBUTION_CLASSIFIER_PARITY_FAILED")
            if getattr(service.head, "method", None) == "fewshot_flat":
                parts = feature_scores(
                    service.head.models[task], v.detach().cpu().numpy(), t.detach().cpu().numpy()
                )
                if np.allclose(np.sum(list(parts.values()), axis=0), expected_logits, atol=2e-4, rtol=2e-4):
                    out["feature_scores"] = parts
            stage = "integrated_gradients"
            remaining = seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise ValueError("ATTRIBUTION_TIME_BUDGET")
            result = refine_integral(
                score, x, actual_e, base_x, base_e, steps=steps, seconds=remaining, adaptive_first=True
            )
        if not result["complete"]:
            out.update(evidence_reason_codes=["ATTRIBUTION_TIME_BUDGET"], **result)
            return out
        out["integration_diagnostic"] = result["integration_diagnostic"]
        regions, words = _group_values(result, text, offsets, height, width)
        image_sum = result["image_values"].sum((1, 2))
        text_sum = np.sum([w["values"] for w in words], axis=0)
        unassigned = result["text_values"].sum(1) - text_sum
        out.update(
            complete=True,
            steps=result["steps"],
            class_steps=result["class_steps"],
            steps_completed=result["steps_completed"],
            quadrature=("adaptive_gauss_legendre" if any(
                attempt.get("quadrature") == "adaptive_gauss_legendre"
                for attempt in result["integration_diagnostic"]["attempts"]
            ) else "gauss_legendre"),
            score_units="anchor_cosine" if context_stages is not None else "model_logit",
            baseline=result["baseline"].tolist(),
            logits=result["logits"].tolist(),
            image_total=image_sum.tolist(),
            text_total=text_sum.tolist(),
            unassigned_text=unassigned.tolist(),
            residual=result["residual"].tolist(),
            regions=regions,
            words=words,
            title=text,
            image_size=[width, height],
            display_image="data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
            baseline_description="Ảnh màu trung bình chuẩn hóa; vector từ bằng 0, giữ token đặc biệt.",
            completeness="score = baseline + image_total + text_total + unassigned_text + residual",
        )
        return out
    except (ValueError, AttributeError, RuntimeError, TypeError, KeyError, NotImplementedError) as error:
        # Classifier output remains valid even when attribution is unavailable.
        code = str(error) if str(error).startswith("ATTRIBUTION_") else "ATTRIBUTION_RUNTIME_UNSUPPORTED"
        if isinstance(error, torch.OutOfMemoryError):
            code = "ATTRIBUTION_OUT_OF_MEMORY"
        out["evidence_reason_codes"] = [code]
        # Only static stage/type identifiers. Never return exception strings,
        # input text, file paths or runtime credentials to the browser.
        out["diagnostic"] = {"stage": stage, "error_type": type(error).__name__}
        return out
    finally:
        if handle is not None:
            handle.remove()


def validate_attribution(evidence, logits):
    """Reject broken all-class sums and maps before returning a prediction record."""
    if "feature_scores" in evidence:
        parts = np.asarray([evidence["feature_scores"][k] for k in ("image", "title", "relation", "bias")])
        if parts.shape != (4, len(logits)) or not np.allclose(parts.sum(0), logits, atol=2e-4, rtol=2e-4):
            raise ValueError("Head decomposition mismatch")
    if "context_stages" in evidence:
        stages = evidence["context_stages"]
        weight = stages["weight"]
        pred = np.asarray(stages["posterior"])
        if stages["reference"] is not None:
            pred = weight * pred + (1 - weight) * np.asarray(stages["reference"])
        if pred.shape != (len(logits),) or not np.allclose(pred, np.exp(logits), atol=2e-6):
            raise ValueError("Contextual decision mismatch")
        logits = stages["anchor_scores"]
    if "sensitivity" in evidence:
        local = evidence["sensitivity"]
        if local["method"] != "input_gradient_l2":
            raise ValueError("Invalid sensitivity method")
        for row in local["regions"] + local["words"]:
            values = np.asarray(row["values"], dtype=float)
            if values.shape != (len(logits),) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Invalid local sensitivity")
    if not evidence.get("complete"):
        return
    classes = len(logits)
    names = ("baseline", "logits", "image_total", "text_total", "unassigned_text", "residual")
    arrays = {name: np.asarray(evidence[name], dtype=float) for name in names}
    if any(a.shape != (classes,) or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid attribution class vectors")
    if not np.allclose(arrays["logits"], logits, atol=2e-4, rtol=2e-4):
        raise ValueError("Attribution classifier mismatch")
    total = sum(arrays[k] for k in names if k != "logits")
    if not np.allclose(total, arrays["logits"], atol=2e-5, rtol=2e-5):
        raise ValueError("Attribution completeness mismatch")
    width, height = evidence["image_size"]
    if not all(type(n) is int and 0 < n <= 2048 for n in (width, height)):
        raise ValueError("Invalid attribution raster")
    occupied = np.zeros((height, width), dtype=np.uint8)
    sums = np.zeros(classes)
    for row in evidence["regions"]:
        a, b, c, d = (row[k] for k in ("x1", "y1", "x2", "y2"))
        values = np.asarray(row["values"], dtype=float)
        if (
            not all(type(n) is int for n in (a, b, c, d))
            or not 0 <= a < c <= width
            or not 0 <= b < d <= height
            or values.shape != (classes,)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid attribution region")
        if occupied[b:d, a:c].any():
            raise ValueError("Overlapping attribution regions")
        occupied[b:d, a:c] = 1
        sums += values
    if not occupied.all() or not np.allclose(sums, arrays["image_total"], atol=2e-5, rtol=2e-5):
        raise ValueError("Attribution image sum mismatch")
    sums = np.zeros(classes)
    last = 0
    for row in evidence["words"]:
        a, b = row["start"], row["end"]
        values = np.asarray(row["values"], dtype=float)
        if (
            type(a) is not int
            or type(b) is not int
            or not last <= a < b <= len(evidence["title"])
            or evidence["title"][a:b] != row["text"]
            or values.shape != (classes,)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid attribution word")
        sums += values
        last = b
    if not np.allclose(sums, arrays["text_total"], atol=2e-5, rtol=2e-5):
        raise ValueError("Attribution word sum mismatch")
