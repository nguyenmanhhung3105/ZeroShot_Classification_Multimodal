import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.encoding import unit
from fakeddit_v3.openai_clip import CHECKPOINT_SHA256, OpenAICLIPEncoder, checked_tokens
from tools.try_openai_clip import fit_six


class Tokenizer:
    sot_token_id, eot_token_id = 49406, 49407
    encoder = {"a": 1}
    bpe_ranks = {("a", "b"): 0}

    def encode(self, text):
        return [1] * len(text.split())


class TinyModel(torch.nn.Module):
    context_length = 77

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def encode_image(self, images):
        assert not torch.is_grad_enabled()
        return images.mean((2, 3)) + self.weight

    def encode_text(self, tokens):
        assert not torch.is_grad_enabled()
        return tokens[:, :3].float() + self.weight


class OpenAICLIPTests(unittest.TestCase):
    def test_context_boundary_counts_both_special_tokens_and_never_truncates(self):
        tokenizer = Tokenizer()
        tokens = checked_tokens(tokenizer, ["word " * 75])
        self.assertEqual(tokens.shape, (1, 77))
        self.assertEqual(tokens[0, 0], 49406)
        self.assertEqual(tokens[0, -1], 49407)
        with self.assertRaisesRegex(ValueError, "NO_TRUNCATION"):
            checked_tokens(tokenizer, ["word " * 76])
        with self.assertRaisesRegex(ValueError, "EMPTY_TITLE"):
            checked_tokens(tokenizer, [""])

    def test_checkpoint_architecture_and_freeze_unit_norm_contract(self):
        model = TinyModel()
        config = dict(quick_gelu=True, vision_cfg=dict(image_size=224))
        with (
            patch("fakeddit_v3.openai_clip.file_hash", return_value=CHECKPOINT_SHA256),
            patch("open_clip.get_model_config", return_value=config),
            patch("open_clip.get_tokenizer", return_value=Tokenizer()),
            patch(
                "open_clip.create_model_and_transforms",
                return_value=(model, None, lambda _: torch.ones(3, 8, 8)),
            ) as create,
        ):
            encoder = OpenAICLIPEncoder("/tmp/synthetic.safetensors")
        self.assertEqual(create.call_args.args[0], "ViT-L-14-quickgelu")
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        image = Image.new("RGB", (8, 8), "red")
        try:
            for features in [
                encoder.encode_images([image]),
                encoder.encode_texts(["five words are present here"]),
            ]:
                np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
        finally:
            image.close()
        with patch("fakeddit_v3.openai_clip.file_hash", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                OpenAICLIPEncoder("/tmp/synthetic.safetensors")

    def test_generic_dimension_heads_replay_without_query_labels(self):
        from fakeddit_v3.adaptation import probe_features
        from fakeddit_v3.head_trials import predict_affine

        rng = np.random.default_rng(11)
        v, t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        y = np.repeat(np.arange(6), 4)
        a, b = [unit(rng.normal(size=(6, 8))) for _ in range(2)]
        model = fit_six(v, t, y, "semantic_covariance", 1, a, b)
        query = probe_features(v[:4], t[:4], "vtr_raw")
        before = predict_affine(model, query)
        y[:] = 0
        np.testing.assert_array_equal(predict_affine(model, query), before)
        self.assertEqual(before.shape, (4, 6))

    def test_huggingface_symlink_keeps_safetensors_suffix_for_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "hash_without_extension").write_bytes(b"synthetic weights not loaded")
            link = root / "model.safetensors"
            link.symlink_to(root / "hash_without_extension")
            with (
                patch("fakeddit_v3.openai_clip.file_hash", return_value=CHECKPOINT_SHA256),
                patch("open_clip.get_tokenizer", return_value=Tokenizer()),
                patch(
                    "open_clip.create_model_and_transforms", return_value=(TinyModel(), None, None)
                ) as create,
            ):
                OpenAICLIPEncoder(link)
            self.assertEqual(create.call_args.kwargs["pretrained"], str(link))
