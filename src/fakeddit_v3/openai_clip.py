"""Frozen OpenAI ViT-L/14 reference with exact QuickGELU and untruncated CLIP BPE."""

import importlib.metadata
import time
from pathlib import Path

from PIL import ImageOps

from .common import digest, file_hash, safe_path
from .encoding import unit

ARCH = "ViT-L-14-quickgelu"
REPO = "timm/vit_large_patch14_clip_224.openai"
REVISION = "18d0535469bb561bf468d76c1d73aa35156c922b"
CHECKPOINT_SHA256 = "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"


def checked_tokens(tokenizer, texts, context=77):
    import torch

    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("EMPTY_TITLE")
    tokens = [[tokenizer.sot_token_id, *tokenizer.encode(t), tokenizer.eot_token_id] for t in texts]
    if any(len(t) > context for t in tokens):
        raise ValueError("TEXT_CONTEXT_EXCEEDED_NO_TRUNCATION")
    result = torch.zeros((len(tokens), context), dtype=torch.long)
    for i, row in enumerate(tokens):
        result[i, : len(row)] = torch.tensor(row)
    return result


class OpenAICLIPEncoder:
    def __init__(self, checkpoint, *, device="cpu"):
        import open_clip
        import torch

        # HF snapshots are symlinks to hash-only blob names. Preserve the original
        # suffix for OpenCLIP's safetensors loader after validating the resolved path.
        source_path = Path(checkpoint).expanduser().absolute()
        if file_hash(safe_path(source_path)) != CHECKPOINT_SHA256:
            raise ValueError("Pinned OpenAI CLIP checkpoint SHA256 mismatch")
        if importlib.metadata.version("open_clip_torch") != "3.3.0":
            raise ValueError("OpenCLIP implementation pin mismatch")
        config = open_clip.get_model_config(ARCH)
        if config["quick_gelu"] is not True or config["vision_cfg"]["image_size"] != 224:
            raise ValueError("OpenAI checkpoint requires QuickGELU and224px")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            ARCH, pretrained=str(source_path), device=device, precision="fp32"
        )
        self.model.eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(ARCH)
        self.context = int(self.model.context_length)
        if self.context != 77 or self.tokenizer.sot_token_id != 49406 or self.tokenizer.eot_token_id != 49407:
            raise ValueError("Wrong OpenAI checkpoint tokenizer")
        self.device, self.torch = device, torch
        self.count, self.started = 0, time.perf_counter()
        self.metadata = dict(
            architecture=ARCH,
            checkpoint_sha256=CHECKPOINT_SHA256,
            checkpoint_origin=REPO,
            checkpoint_revision=REVISION,
            tokenizer="OpenAI CLIP BPE49408",
            tokenizer_vocabulary_sha256=digest(self.tokenizer.encoder),
            tokenizer_merges_sha256=digest(sorted((list(k), v) for k, v in self.tokenizer.bpe_ranks.items())),
            model_config_sha256=digest(config),
            preprocessing=str(self.preprocess),
            context_length=self.context,
            feature_policy="unit_norm_pooled_image_and_text_v1",
            dtype="torch.float32",
            device=device,
            execution_mode="live_local_reference",
            dependencies={
                k: importlib.metadata.version(k)
                for k in ["open_clip_torch", "torch", "Pillow", "ftfy", "regex"]
            },
        )
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Frozen eval encoder required")

    def encode_images(self, images):
        rgb = [ImageOps.exif_transpose(i).convert("RGB") for i in images]
        try:
            inputs = self.torch.stack([self.preprocess(i) for i in rgb]).to(self.device)
            with self.torch.inference_mode():
                values = self.model.encode_image(inputs).float().cpu().numpy()
            self.count += len(images)
            if self.count % 64 < len(images):
                print(
                    "OpenAI CLIP images encoded",
                    self.count,
                    "elapsed_seconds",
                    round(time.perf_counter() - self.started, 1),
                    flush=True,
                )
            return unit(values)
        finally:
            for image in rgb:
                image.close()

    def encode_texts(self, texts):
        tokens = checked_tokens(self.tokenizer, texts, self.context).to(self.device)
        with self.torch.inference_mode():
            return unit(self.model.encode_text(tokens).float().cpu().numpy())
