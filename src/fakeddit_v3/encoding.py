"""Checkpoint-specific encoder and label-free immutable shared feature cache."""

import importlib.metadata

import numpy as np
from PIL import Image, ImageOps

from .common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    safe_path,
    seal_files,
    verify_files,
    write_json,
)

ARCH = "ViT-H-14-worldwide-quickgelu"
TOKENIZER = "facebook/xlm-v-base"


def validate_training_runtime(training_dependencies, runtime_dependencies):
    """Do not equate identical transform reprs with identical preprocessing kernels."""
    required = {"Pillow", "torch", "open_clip_torch", "transformers"}
    if (
        not isinstance(training_dependencies, dict)
        or not isinstance(runtime_dependencies, dict)
        or not required <= training_dependencies.keys()
        or not required <= runtime_dependencies.keys()
        or any(
            not isinstance(d[k], str) for d in [training_dependencies, runtime_dependencies] for k in required
        )
    ):
        raise ValueError("Training/runtime dependency provenance incomplete")
    for name in required:
        trained, serving = training_dependencies[name], runtime_dependencies[name]
        # CPU/CUDA build suffixes differ legitimately; this is not a numerical parity proof.
        if name == "torch":
            trained, serving = trained.split("+", 1)[0], serving.split("+", 1)[0]
        if trained != serving:
            raise ValueError(
                f"Training/runtime {name} mismatch: {trained} vs {serving}; rebuild features/calibration in the chosen runtime"
            )


def capture_runtime(checkpoint, tokenizer_path, revision, output):
    """Explicit local-only checkpoint inspection, never called by prepare-only."""
    import open_clip

    destination = safe_path(output)
    if destination.exists():
        raise FileExistsError(destination)
    if not revision:
        raise ValueError("Checkpoint/tokenizer source revision required")
    checkpoint = safe_path(checkpoint)
    tokenizer_path = safe_path(tokenizer_path)
    allowed = {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "config.json",
    }
    tokenizer_files = {
        p.name: file_hash(p) for p in tokenizer_path.iterdir() if p.is_file() and p.name in allowed
    }
    if not tokenizer_files:
        raise ValueError("Tokenizer assets missing")
    config = open_clip.get_model_config(ARCH)
    if config["text_cfg"]["hf_tokenizer_name"] != TOKENIZER:
        raise ValueError("Unexpected tokenizer config")
    model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=str(checkpoint))
    model.eval().requires_grad_(False)
    lock = dict(
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=file_hash(checkpoint),
        tokenizer_path=str(tokenizer_path),
        tokenizer_files=tokenizer_files,
        revision=revision,
        model_config_sha256=digest(config),
        preprocessing=str(preprocess),
        context_length=int(model.context_length),
        dtype=str(next(model.parameters()).dtype),
        checkpoint_origin="https://dl.fbaipublicfiles.com/MMPT/metaclip/metaclip2_h14_quickgelu_224px_worldwide.pt",
        tokenizer_origin=TOKENIZER,
        dependencies={
            name: importlib.metadata.version(name)
            for name in ["open_clip_torch", "torch", "transformers", "Pillow"]
        },
    )
    del model
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        import json

        stream.write(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    return lock


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(norm <= 1e-12):
        raise ValueError("Invalid encoder vector")
    return x / norm


class SyntheticEncoder:
    """Deterministic fake encoder. Never a scientific or deployment backbone."""

    metadata = {
        "execution_mode": "synthetic_demo",
        "checkpoint": "FAKE-NO-WEIGHTS",
        "tokenizer": "FAKE",
        "dim": 8,
    }

    def encode_images(self, images):
        vectors = []
        for image in images:
            a = np.asarray(image.convert("RGB").resize((2, 2)), dtype=float).reshape(-1)
            vectors.append(np.r_[a[:7] + 1, a.mean() + 1])
        return unit(vectors)

    def encode_texts(self, texts):
        if any(not t.strip() for t in texts):
            raise ValueError("EMPTY_TITLE")
        return unit(
            [np.frombuffer(bytes.fromhex(digest(t))[:8], dtype=np.uint8).astype(float) + 1 for t in texts]
        )


class MetaCLIPEncoder:
    def __init__(self, lock, *, device="cpu"):
        # Local-only paths: no implicit model/tokenizer downloads in inference.
        required = {
            "checkpoint_path",
            "checkpoint_sha256",
            "tokenizer_path",
            "tokenizer_files",
            "revision",
            "model_config_sha256",
            "preprocessing",
            "context_length",
            "dependencies",
        }
        if not required <= lock.keys() or not lock["revision"]:
            raise ValueError("Runtime lock incomplete")
        checkpoint = safe_path(lock["checkpoint_path"])
        tokenizer_path = safe_path(lock["tokenizer_path"])
        if file_hash(checkpoint) != lock["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        if not lock["tokenizer_files"]:
            raise ValueError("Tokenizer files missing")
        for name, h in lock["tokenizer_files"].items():
            p = safe_path(tokenizer_path / name)
            if not p.is_relative_to(tokenizer_path) or file_hash(p) != h:
                raise ValueError("Tokenizer hash mismatch")
        for package, version in lock["dependencies"].items():
            if importlib.metadata.version(package) != version:
                raise ValueError("Dependency version mismatch")
        import open_clip
        import torch
        from open_clip.tokenizer import HFTokenizer

        config = open_clip.get_model_config(ARCH)
        if (
            digest(config) != lock["model_config_sha256"]
            or config["text_cfg"]["hf_tokenizer_name"] != TOKENIZER
        ):
            raise ValueError("Checkpoint/tokenizer configuration mismatch")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            ARCH, pretrained=str(checkpoint)
        )
        self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.torch = torch
        self.context = int(self.model.context_length)
        if self.context != lock["context_length"] or str(self.preprocess) != lock["preprocessing"]:
            raise ValueError("Preprocessing/context mismatch")
        self.tokenizer = HFTokenizer(str(tokenizer_path), context_length=self.context, local_files_only=True)
        self.metadata = {
            **lock,
            "architecture": ARCH,
            "tokenizer": TOKENIZER,
            "execution_mode": "live_inference",
            "device": device,
        }

    def encode_images(self, images):
        with self.torch.inference_mode():
            batch = self.torch.stack(
                [self.preprocess(ImageOps.exif_transpose(i).convert("RGB")) for i in images]
            ).to(self.device)
            return unit(self.model.encode_image(batch).float().cpu().numpy())

    def encode_texts(self, texts):
        if any(not t.strip() for t in texts):
            raise ValueError("EMPTY_TITLE")
        tokens = self.tokenizer.tokenizer(
            [self.tokenizer.clean_fn(t) for t in texts],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )["input_ids"]
        if any(len(t) > self.context for t in tokens):
            raise ValueError("TEXT_CONTEXT_EXCEEDED")
        with self.torch.inference_mode():
            batch = self.tokenizer(texts, context_length=self.context).to(self.device)
            return unit(self.model.encode_text(batch).float().cpu().numpy())


def build_cache(encoder, samples, cohort, output, batch_size=32):
    if batch_size < 1 or not samples:
        raise ValueError("Nonempty samples and positive batch size required")
    identities = []
    for row in samples:
        if {"label", "labels", "6_way_label", "2_way_label", "truth"} & row.keys():
            raise ValueError("Labels must be managed separately from encoder inputs")
        image_hash = file_hash(row["image"])
        if row.get("image_sha256", image_hash) != image_hash:
            raise ValueError("Image hash mismatch")
        identities.append(dict(id=row["id"], text=row["text"], image_sha256=image_hash))
    ids = [r["id"] for r in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate cache IDs")
    metadata = dict(cohort=cohort, ordered_inputs=identities, encoder=encoder.metadata)
    fingerprint = digest(metadata)
    images = []
    titles = []
    with exclusive_output(output) as stage:
        for start in range(0, len(samples), batch_size):
            rows = samples[start : start + batch_size]
            batch = []
            try:
                for row in rows:
                    with Image.open(safe_path(row["image"])) as image:
                        batch.append(image.copy())
                images.append(unit(encoder.encode_images(batch)))
                titles.append(unit(encoder.encode_texts([r["text"] for r in rows])))
            finally:
                for image in batch:
                    image.close()
        v = np.concatenate(images)
        t = np.concatenate(titles)
        if v.shape != t.shape or len(v) != len(ids):
            raise ValueError("Encoder shape mismatch")
        np.savez_compressed(stage / "features.npz", v=v, t=t)
        write_json(stage / "metadata.json", dict(ids=ids, fingerprint=fingerprint, identity=metadata))
        seal_files(stage)
    return dict(ids=ids, v=v, t=t, fingerprint=fingerprint, metadata=metadata)


def load_cache(folder, expected_fingerprint):
    folder = safe_path(folder)
    verify_files(folder)
    meta = read_json(folder / "metadata.json")
    if meta["fingerprint"] != expected_fingerprint or digest(meta["identity"]) != expected_fingerprint:
        raise ValueError("Cache fingerprint mismatch")
    with np.load(folder / "features.npz", allow_pickle=False) as data:
        v = data["v"].copy()
        t = data["t"].copy()
    if v.shape != t.shape or len(v) != len(meta["ids"]) or len(set(meta["ids"])) != len(v):
        raise ValueError("Cache sample order/shape mismatch")
    for x in [v, t]:
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid normalized cache features")
    return dict(ids=meta["ids"], v=v, t=t, fingerprint=expected_fingerprint, metadata=meta["identity"])
