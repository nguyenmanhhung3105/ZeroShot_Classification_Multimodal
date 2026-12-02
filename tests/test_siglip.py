import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.common import SEEDS, read_json
from fakeddit_v3.encoding import build_cache, load_cache
from fakeddit_v3.siglip import FILES, SigLIPEncoder, checked_tokens
from tools.try_siglip2 import few_controls, retained_trial, selection


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        ids = [[1] * (len(t.split()) + 1) for t in texts]
        if kwargs.get("return_tensors"):
            padded = [x + [0] * (kwargs["max_length"] - len(x)) for x in ids]
            from transformers import BatchEncoding

            return BatchEncoding(dict(input_ids=torch.tensor(padded)))
        return dict(input_ids=ids)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))
        self.logit_scale = torch.nn.Parameter(torch.tensor(0.0))
        self.logit_bias = torch.nn.Parameter(torch.tensor(-1.0))

    def get_image_features(self, pixel_values):
        assert not torch.is_grad_enabled()
        return pixel_values.mean((2, 3)) + self.weight

    def get_text_features(self, input_ids):
        assert not torch.is_grad_enabled()
        return input_ids[:, :3].float() + self.weight


class SigLIPTests(unittest.TestCase):
    def test_failed_trial_keeps_explicit_failure_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "trial"
            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                with retained_trial(out) as stage:
                    (stage / "partial.json").write_text("{}")
                    raise ValueError("synthetic failure")
            self.assertTrue(read_json(out / "failure.json")["partial_artifacts_only"])
            self.assertTrue((out / "partial.json").exists())
            with self.assertRaises(FileExistsError):
                with retained_trial(out):
                    pass

    def test_context_guard_counts_special_tokens_preserves_original_and_pads(self):
        tokenizer = FakeTokenizer()
        title = "Nguyễn không rời Hà Nội"
        checked_tokens(tokenizer, [title], 8)
        self.assertTrue(all(c[0] == [title] for c in tokenizer.calls))
        self.assertFalse(tokenizer.calls[-1][1]["truncation"])
        self.assertEqual(tokenizer.calls[-1][1]["padding"], "max_length")
        with self.assertRaisesRegex(ValueError, "TEXT_CONTEXT_EXCEEDED"):
            checked_tokens(tokenizer, ["a " * 8], 8)
        with self.assertRaisesRegex(ValueError, "EMPTY_TITLE"):
            checked_tokens(tokenizer, [" "], 8)

    def test_fake_model_is_frozen_normalized_local_only_and_cache_isolated(self):
        from transformers import BatchEncoding

        tokenizer = FakeTokenizer()
        processor = types.SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=types.SimpleNamespace(
                to_dict=lambda: {"size": 2},
                __call__=None,
            ),
        )

        class ImageProcessor:
            def to_dict(self):
                return {"size": 2}

            def __call__(self, images, **kwargs):
                return BatchEncoding(
                    dict(
                        pixel_values=torch.stack(
                            [
                                torch.tensor(np.asarray(i.resize((2, 2))).copy()).permute(2, 0, 1).float()
                                for i in images
                            ]
                        )
                    )
                )

        processor.image_processor = ImageProcessor()
        origin = dict(hashes=dict.fromkeys(FILES, "fake-only"))
        with (
            patch("fakeddit_v3.siglip.verify_assets", return_value=origin),
            patch(
                "transformers.AutoConfig.from_pretrained",
                return_value=types.SimpleNamespace(
                    model_type="siglip", text_config=types.SimpleNamespace(max_position_embeddings=8)
                ),
            ),
            patch("transformers.AutoProcessor.from_pretrained", return_value=processor),
            patch("transformers.AutoModel.from_pretrained", return_value=TinyModel()) as load,
        ):
            encoder = SigLIPEncoder("/tmp/fake-siglip-assets")
        self.assertFalse(encoder.model.training)
        self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
        self.assertTrue(load.call_args.kwargs["local_files_only"])
        self.assertFalse(load.call_args.kwargs["trust_remote_code"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            Image.new("L", (3, 4), 123).save(path / "image.png")
            rows = [dict(id="a", text="no New York", image=str(path / "image.png"))]
            cache = build_cache(encoder, rows, "fake-cohort", path / "cache", 1)
            np.testing.assert_allclose(np.linalg.norm(cache["v"], axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(cache["t"], axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(
                encoder.native_pair_logits(cache["v"], cache["t"]), cache["v"] @ cache["t"].T - 1
            )
            load_cache(path / "cache", cache["fingerprint"])
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_cache(path / "cache", "metaclip-cache")
            with self.assertRaises(ValueError):
                build_cache(encoder, [{**rows[0], "label": 0}], "fake", path / "invalid")

    def test_paired_selection_and_support_are_deterministic_and_group_disjoint(self):
        config = read_json("configs/fakeddit_v3/siglip2_trial_v1.json")
        config.update(pilot_per_class=2, expected_full_dev_count=18, support_quota=2)
        train = dict(
            ids=[f"t{i}" for i in range(24)],
            labels=np.repeat(np.arange(6), 4),
            group_ids=[f"t{i}" for i in range(24)],
            cohort=config["cohort_fingerprint"],
        )
        dev = dict(
            ids=[f"d{i}" for i in range(18)],
            labels=np.repeat(np.arange(6), 3),
            group_ids=[f"d{i}" for i in range(18)],
            cohort=config["cohort_fingerprint"],
        )
        ix, support = selection(config, dev, train, "pilot")
        self.assertEqual(len(ix), 12)
        self.assertEqual(set(support), set(map(str, SEEDS)))
        self.assertEqual((ix, support), selection(config, dev, train, "pilot"))
        self.assertEqual(len(selection(config, dev, train, "full")[0]), 18)
        self.assertEqual(len(selection(config, dev, train, "zero")[0]), 18)
        with self.assertRaises(ValueError):
            selection({**config, "test_enabled": True}, dev, train, "pilot")
        with self.assertRaises(ValueError):
            selection(config, dev, {**train, "group_ids": ["d0"] * 24}, "pilot")

    def test_head_fits_only_support_and_evaluation_labels_do_not_change_logits(self):
        config = read_json("configs/fakeddit_v3/siglip2_trial_v1.json")
        config.update(few_features=["vtr_raw"], linear_C=1)
        eye = np.eye(6, dtype=np.float32)
        train = dict(
            ids=[f"t{i}" for i in range(12)],
            labels=np.tile(np.arange(6), 2),
            v=np.tile(eye, (2, 1)),
            t=np.tile(eye, (2, 1)),
        )
        dev = dict(ids=[f"d{i}" for i in range(6)], labels=np.arange(6), v=eye, t=eye)
        support = {str(seed): train["ids"][:6] for seed in SEEDS}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for variant in ["original", "changed"]:
                out = root / variant
                out.mkdir()
                if variant == "changed":
                    dev["labels"] = dev["labels"][::-1]
                    train["labels"][6:] = train["labels"][6:][::-1]
                few_controls(train, dev, support, config, out)
            with np.load(root / "original/scores.npz") as a, np.load(root / "changed/scores.npz") as b:
                np.testing.assert_array_equal(a["vtr_raw_11"], b["vtr_raw_11"])
