"""Full-frame view with explicit original-coordinate mapping; no content-dependent cropping."""

from PIL import Image, ImageOps


def full_frame(image, size=224, fill=(128, 128, 128)):
    if (
        type(size) is not int
        or size < 1
        or len(fill) != 3
        or any(type(x) is not int or not 0 <= x <= 255 for x in fill)
    ):
        raise ValueError("Positive view size and RGB fill required")
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    scale = size / max(w, h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - rw) // 2, (size - rh) // 2
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(image.resize((rw, rh), Image.Resampling.BICUBIC), (left, top))
    return canvas, dict(
        original_size=[w, h],
        original_box=[0, 0, w, h],
        view_size=[size, size],
        content_box=[left, top, left + rw, top + rh],
        scale_xy=[rw / w, rh / h],
        fill=list(fill),
        intervention="full_frame_letterbox_no_content_crop",
        center_square_retained_fraction=min(w, h) / max(w, h),
    )


def predict_full_frame(image, title, encoder, prototypes, language="und"):
    """Versioned zero-shot inference; no reuse of calibration from another view policy."""
    from .common import digest
    from .dataset import normalize_title
    from .output import prediction_record
    from .zeroshot import predict

    version = "fakeddit-zero-full-frame-v1"
    mode = encoder.metadata.get("execution_mode", "synthetic_demo")
    if mode not in {"live_inference", "synthetic_demo"}:
        raise ValueError("Unsupported encoder execution mode")
    if not isinstance(title, str) or not title.strip():
        return prediction_record(
            None, language=language, reason="EMPTY_TITLE", method_version=version, execution_mode=mode
        )
    for key in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "preprocessing",
        "context_length",
    ]:
        if prototypes["metadata"]["identity"]["encoder"][key] != encoder.metadata[key]:
            raise ValueError("Full-frame prompt/runtime asset mismatch")
    text = normalize_title(title)
    view, geometry = full_frame(image)
    v = encoder.encode_images([view])
    try:
        t = encoder.encode_texts([text])
    except ValueError as error:
        if "TEXT_CONTEXT_EXCEEDED" not in str(error):
            raise
        return prediction_record(
            None,
            language=language,
            reason="TEXT_CONTEXT_EXCEEDED",
            method_version=version,
            execution_mode=mode,
        )
    finally:
        view.close()
    result = predict(v, t, prototypes, "weighted_vt")
    z = result["scores"][0]
    target = int(z.argmax())
    contributions = (result["alpha"][0] * result["branches"][0, :, target]).tolist()
    return prediction_record(
        z,
        language=language,
        temperature=None,
        threshold=None,
        method_version=version,
        execution_mode=mode,
        branch_contributions=contributions,
        metadata=dict(
            task="6way",
            view_policy=geometry,
            original_title=title,
            normalized_title=text,
            text_sha256=digest(text),
            prototype_fingerprint=prototypes["metadata"]["fingerprint"],
            encoder=encoder.metadata,
            score_space="raw_cosine_affinity_not_calibrated_probability",
            relation_mechanism="additive_image_title_baseline_no_learned_relation",
            calibration_reused=False,
            semantic_evidence_validated=False,
        ),
    )
