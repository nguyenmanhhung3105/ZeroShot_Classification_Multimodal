"""Isolated frozen SigLIP 2 encoder; never substitutes the MetaCLIP runtime lock."""

import importlib.metadata
import os
import re

import numpy as np
from PIL import ImageOps

from .common import digest, file_hash, read_json, safe_path, verify_files, write_json
from .encoding import unit

REPO = "google/siglip2-large-patch16-256"
REVISION = "787800c8990e6f058423089178e718139608408c"
FILES = [
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
]
REMOTE_HASHES = {
    "model.safetensors": "fa34f822f016dbb167d8d0e3a8af99b5e199aa28573360d4295252b9ec418e2a",
    "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    "tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
}


def download_assets(folder):
    """Explicit public download only. Resume partial files, never overwrite a sealed asset set."""
    folder = safe_path(folder)
    if (folder / "checksums.json").exists():
        verify_assets(folder)
        return
    folder.mkdir(parents=True, exist_ok=True)
    # Public model: no credential lookup or writes outside project-owned assets.
    os.environ["HF_HOME"] = str(folder.parent / "hf_public_cache")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO,
        revision=REVISION,
        local_dir=str(folder),
        allow_patterns=FILES,
        token=False,
        max_workers=2,
    )
    for name, expected in REMOTE_HASHES.items():
        if file_hash(folder / name) != expected:
            raise ValueError("Official asset SHA256 mismatch: " + name)
    write_json(
        folder / "origin.json",
        dict(
            repo=REPO,
            revision=REVISION,
            files=FILES,
            hashes={name: file_hash(folder / name) for name in FILES},
        ),
    )
    # Download bookkeeping is not part of the portable asset identity.
    write_json(
        folder / "checksums.json", {name: file_hash(folder / name) for name in [*FILES, "origin.json"]}
    )


def verify_assets(folder):
    folder = safe_path(folder)
    verify_files(folder)
    origin = read_json(folder / "origin.json")
    if origin["repo"] != REPO or origin["revision"] != REVISION or origin["files"] != FILES:
        raise ValueError("Unexpected SigLIP asset source")
    for name in FILES:
        if file_hash(folder / name) != origin["hashes"][name]:
            raise ValueError("SigLIP asset fingerprint mismatch")
    for name, expected in REMOTE_HASHES.items():
        if origin["hashes"][name] != expected:
            raise ValueError("Unexpected official checkpoint/tokenizer")
    return origin


def checked_tokens(tokenizer, texts, context):
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("EMPTY_TITLE")
    lengths = [
        len(x)
        for x in tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
    ]
    if any(length > context for length in lengths):
        raise ValueError("TEXT_CONTEXT_EXCEEDED")
    return tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding="max_length",
        max_length=context,
        return_tensors="pt",
    )


class SigLIPEncoder:
    def __init__(self, assets, *, device="cpu"):
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        assets = safe_path(assets)
        origin = verify_assets(assets)
        config = AutoConfig.from_pretrained(str(assets), local_files_only=True, trust_remote_code=False)
        if config.model_type != "siglip":
            raise ValueError("Unexpected SigLIP model architecture")
        self.processor = AutoProcessor.from_pretrained(
            str(assets), local_files_only=True, trust_remote_code=False, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            str(assets),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        self.model.to(device).eval().requires_grad_(False)
        self.device, self.torch = device, torch
        self.context = int(config.text_config.max_position_embeddings)
        self.metadata = dict(
            architecture=REPO,
            revision=REVISION,
            checkpoint_sha256=origin["hashes"]["model.safetensors"],
            tokenizer_files={
                name: origin["hashes"][name] for name in FILES if re.search("token|special", name)
            },
            model_config_sha256=origin["hashes"]["config.json"],
            preprocessing=self.processor.image_processor.to_dict(),
            context_length=self.context,
            tokenizer_config_sha256=origin["hashes"]["tokenizer_config.json"],
            feature_policy="unit_norm_pooled_image_and_text_v1",
            execution_mode="live_inference",
            device=device,
            dtype=str(next(self.model.parameters()).dtype),
            dependencies={k: importlib.metadata.version(k) for k in ["torch", "transformers", "Pillow"]},
        )
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Encoder must be frozen in eval mode")

    def encode_images(self, images):
        rgb = [ImageOps.exif_transpose(i).convert("RGB") for i in images]
        try:
            inputs = self.processor.image_processor(images=rgb, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                return unit(self.model.get_image_features(**inputs).float().cpu().numpy())
        finally:
            for image in rgb:
                image.close()

    def encode_texts(self, texts):
        inputs = checked_tokens(self.processor.tokenizer, texts, self.context).to(self.device)
        # SigLIP pools at fixed sequence end; use checkpoint-specific fixed padding.
        with self.torch.inference_mode():
            vectors = self.model.get_text_features(**inputs)
            return unit(vectors.float().cpu().numpy())

    def native_pair_logits(self, images, texts):
        """Pair matching scores, not six-class calibrated probabilities."""
        with self.torch.inference_mode():
            scale = float(self.model.logit_scale.exp().cpu())
            bias = float(self.model.logit_bias.cpu())
        return scale * (np.asarray(images) @ np.asarray(texts).T) + bias

    @property
    def fingerprint(self):
        return digest(self.metadata)
