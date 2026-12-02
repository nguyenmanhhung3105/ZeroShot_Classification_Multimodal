"""Read-only intermediate features from the same frozen MetaCLIP2 checkpoint."""

import numpy as np
import torch
from PIL import ImageOps

from .common import digest, read_json, safe_path, verify_files
from .encoding import unit


def load_token_cache(folder):
    folder = safe_path(folder)
    verify_files(folder)
    m = read_json(folder / "metadata.json")
    if (
        not read_json(folder / "progress.json")["complete"]
        or m["labels_encoded"] is not False
        or m["test_opened"] is not False
        or not m["global_local_same_forward"]
        or len(set(m["ids"])) != len(m["ids"])
        or [r["id"] for r in m["ordered_inputs"]] != m["ids"]
    ):
        raise ValueError("Completed canonical label-free token cache required")
    identity = dict(
        config=m["config"], encoder=m["encoder"], ordered_inputs=m["ordered_inputs"], cohort=m["cohort"]
    )
    if digest(identity) != m["fingerprint"]:
        raise ValueError("Token-cache fingerprint mismatch")
    arrays = {
        name: np.load(folder / filename, mmap_mode="r", allow_pickle=False)
        for name, filename in [
            ("v", "global_image.npy"),
            ("t", "global_title.npy"),
            ("image_tokens", "image_tokens.npy"),
            ("text_tokens", "text_tokens.npy"),
            ("text_mask", "text_mask.npy"),
        ]
    }
    if (
        arrays["v"].shape != (len(m["ids"]), 1024)
        or arrays["t"].shape != arrays["v"].shape
        or arrays["image_tokens"].shape != (len(m["ids"]), 16, 1024)
        or arrays["text_tokens"].shape != arrays["image_tokens"].shape
        or arrays["text_mask"].shape != (len(m["ids"]), 16)
        or arrays["text_mask"].dtype != np.bool_
        or not arrays["text_mask"].any(1).all()
    ):
        raise ValueError("Token cache dimensions/order invalid")
    for name in ["v", "t", "image_tokens", "text_tokens"]:
        if not np.isfinite(arrays[name]).all():
            raise ValueError("Nonfinite token-cache feature")
    for name in ["v", "t"]:
        if not np.allclose(np.linalg.norm(arrays[name], axis=1), 1, atol=1e-5):
            raise ValueError("Canonical global features must have unit norm")
    return {**arrays, "metadata": m, "ids": m["ids"], "fingerprint": m["fingerprint"]}


def projected_groups(
    image_sequence,
    text_sequence,
    visual_projection,
    text_projection,
    token_ids,
    special_ids,
    grid=4,
    text_bins=16,
):
    """Fixed pooling positions; these groups are not reviewed explanation spans."""
    if grid != 4 or text_bins != 16:
        raise ValueError("Fixed4x4 image and16 text-group policy required")
    if (
        image_sequence.ndim != 3
        or image_sequence.shape[1] != 257
        or text_sequence.ndim != 3
        or text_sequence.shape[:2] != token_ids.shape
    ):
        raise ValueError("Expected native256-patch image sequence and full text context")
    b, _, width = image_sequence.shape
    image = image_sequence[:, 1:].reshape(b, 16, 16, width)
    cells = torch.stack(
        [image[:, r : r + 4, c : c + 4].mean((1, 2)) for r in range(0, 16, 4) for c in range(0, 16, 4)], 1
    )
    image_features = torch.nn.functional.normalize(cells @ visual_projection, dim=-1)
    values, valid, positions = word_groups(text_sequence, text_projection, token_ids, special_ids, text_bins)
    return image_features, values, valid, positions


def word_groups(text_sequence, text_projection, token_ids, special_ids, text_bins=16):
    words = text_sequence @ text_projection
    b = len(words)
    values = torch.zeros((b, text_bins, words.shape[-1]), device=words.device, dtype=words.dtype)
    valid = torch.zeros((b, text_bins), device=words.device, dtype=torch.bool)
    positions = []
    for i in range(b):
        ids = token_ids[i].detach().cpu().numpy()
        keep = np.flatnonzero(~np.isin(ids, list(special_ids)))
        if not len(keep):
            raise ValueError("No non-special title tokens")
        groups = np.array_split(keep, text_bins)
        positions.append([g.tolist() for g in groups])
        for j, g in enumerate(groups):
            if len(g):
                values[i, j] = words[i, g.tolist()].mean(0)
                valid[i, j] = True
    values = torch.nn.functional.normalize(values, dim=-1)
    return values, valid, positions


def extract_text_tokens(encoder, titles):
    if encoder.model.training or any(p.requires_grad for p in encoder.model.parameters()):
        raise ValueError("Frozen eval backbone required")
    raw = encoder.tokenizer.tokenizer(
        [encoder.tokenizer.clean_fn(t) for t in titles],
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )["input_ids"]
    if any(len(t) > encoder.context for t in raw):
        raise ValueError("TEXT_CONTEXT_EXCEEDED_NO_TRUNCATION")
    tokens = encoder.tokenizer(titles, context_length=encoder.context).to(encoder.device)
    captured = {}

    def hook(module, inputs, output):
        captured["text"] = output.detach()

    handle = encoder.model.ln_final.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            original = encoder.model.encode_text(tokens)
            words, mask, positions = word_groups(
                captured["text"],
                encoder.model.text_projection,
                tokens,
                encoder.tokenizer.tokenizer.all_special_ids,
            )
            return dict(
                t=unit(original.float().cpu().numpy()),
                text_tokens=words.float().cpu().numpy().astype(np.float16),
                text_mask=mask.cpu().numpy(),
                token_positions=positions,
            )
    finally:
        handle.remove()


def extract_tokens(encoder, images, titles):
    """Hooks observe native final norms, leaving all forward results/weights unchanged."""
    model = encoder.model
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Frozen eval backbone required")
    if (
        model.visual.final_ln_after_pool
        or model.visual.attn_pool is not None
        or not hasattr(model, "ln_final")
    ):
        raise ValueError("Unsupported MetaCLIP token extraction architecture")
    raw = encoder.tokenizer.tokenizer(
        [encoder.tokenizer.clean_fn(t) for t in titles],
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )["input_ids"]
    if any(len(r) > encoder.context for r in raw):
        raise ValueError("TEXT_CONTEXT_EXCEEDED_NO_TRUNCATION")
    tokens = encoder.tokenizer(titles, context_length=encoder.context).to(encoder.device)
    rgb = [ImageOps.exif_transpose(i).convert("RGB") for i in images]
    captured = {}

    def image_hook(module, inputs, output):
        captured["image"] = output.detach()

    def text_hook(module, inputs, output):
        captured["text"] = output.detach()

    hooks = [
        model.visual.ln_post.register_forward_hook(image_hook),
        model.ln_final.register_forward_hook(text_hook),
    ]
    try:
        with torch.inference_mode():
            pixel = torch.stack([encoder.preprocess(i) for i in rgb]).to(encoder.device)
            v = model.encode_image(pixel)
            t = model.encode_text(tokens)
            image, words, mask, positions = projected_groups(
                captured["image"],
                captured["text"],
                model.visual.proj,
                model.text_projection,
                tokens,
                encoder.tokenizer.tokenizer.all_special_ids,
            )
            return dict(
                v=unit(v.float().cpu().numpy()),
                t=unit(t.float().cpu().numpy()),
                image_tokens=image.float().cpu().numpy().astype(np.float16),
                text_tokens=words.float().cpu().numpy().astype(np.float16),
                text_mask=mask.cpu().numpy(),
                token_positions=positions,
            )
    finally:
        for hook in hooks:
            hook.remove()
        for image in rgb:
            image.close()
