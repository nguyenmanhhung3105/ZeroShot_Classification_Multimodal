import importlib.metadata
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.cli import main
from fakeddit_v3.common import VERSION, digest, file_hash, read_json
from fakeddit_v3.encoding import TOKENIZER, MetaCLIPEncoder, validate_training_runtime
from fakeddit_v3.evaluation import replay_metrics
from fakeddit_v3.smoke import fixture


class CliEncoderTests(unittest.TestCase):
    def test_training_runtime_guard_catches_pillow_and_missing_provenance(self):
        deps = dict(Pillow="13.0.0", torch="2.11.0+cu130", open_clip_torch="3.3.0", transformers="4.57.6")
        validate_training_runtime(deps, {**deps, "torch": "2.11.0"})
        with self.assertRaisesRegex(ValueError, "Pillow mismatch"):
            validate_training_runtime(deps, {**deps, "Pillow": "10.2.0"})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_training_runtime({}, deps)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_training_runtime(None, deps)

    def test_encode_cli_forwards_device_and_batch_budget(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            write = root / "lock.json"
            write.write_text("{}")
            with (
                patch("fakeddit_v3.dataset.read_split", return_value=([{"id": "x"}], [], {"cohort": "test"})),
                patch("fakeddit_v3.encoding.MetaCLIPEncoder") as encoder,
                patch(
                    "fakeddit_v3.encoding.build_cache", return_value={"ids": ["x"], "fingerprint": "test"}
                ) as cache,
            ):
                main(
                    [
                        "encode",
                        "--dataset",
                        str(root),
                        "--split",
                        "dev",
                        "--runtime-lock",
                        str(write),
                        "--device",
                        "cuda",
                        "--batch-size",
                        "2",
                        "--output",
                        str(root / "cache"),
                    ]
                )
                encoder.assert_called_once_with({}, device="cuda")
                self.assertEqual(cache.call_args.kwargs["batch_size"], 2)

    def test_cli_real_wiring_with_fake_backend_and_synthetic_inputs(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            main(["smoke", "--output", str(root / "run")])
            main(["replay", "--input", str(root / "run/result.json"), "--output", str(root / "replay")])
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"version": VERSION}))
            main(["prepare", "--config", str(cfg), "--output", str(root / "plan")])
            image = root / "cat.png"
            Image.new("RGB", (12, 8), "red").save(image)
            main(
                [
                    "predict",
                    "--synthetic",
                    "--image",
                    str(image),
                    "--title",
                    "A cat beside a blue window",
                    "--language",
                    "en",
                    "--explain",
                    "--spans",
                    "[[2,5]]",
                    "--output",
                    str(root / "prediction"),
                ]
            )
            build = fixture(root / "input")
            cfg.write_text(json.dumps(build))
            main(["build", "--config", str(cfg), "--output", str(root / "dataset")])
            # Exercise production CLI encoding wiring with an injected fake, never download weights.
            from fakeddit_v3.encoding import SyntheticEncoder

            with patch("fakeddit_v3.encoding.MetaCLIPEncoder", return_value=SyntheticEncoder()):
                main(
                    [
                        "encode",
                        "--dataset",
                        str(root / "dataset"),
                        "--split",
                        "train",
                        "--runtime-lock",
                        str(cfg),
                        "--output",
                        str(root / "cache"),
                    ]
                )
            comparison = read_json(root / "run/evaluation/comparison.json")
            selected = comparison["methods"][comparison["selected_method"]]["runs"][0]
            truth = read_json(root / "run/evaluation/dev_labels.json")
            replayed = replay_metrics(
                root / "run/evaluation" / selected["artifact"], truth["labels"], truth["ids"]
            )
            self.assertEqual(replayed, selected["metrics"])
            main(
                [
                    "calibrate",
                    "--dataset",
                    str(root / "run/dataset"),
                    "--dev-cache",
                    str(root / "run/dev_cache"),
                    "--head",
                    str(root / "run/evaluation" / selected["artifact"]),
                    "--output",
                    str(root / "cal"),
                ]
            )
            config = read_json(root / "run/evaluation/config.json")
            cfg.write_text(json.dumps(config))
            main(
                [
                    "evaluate",
                    "--config",
                    str(cfg),
                    "--dataset",
                    str(root / "run/dataset"),
                    "--train-cache",
                    str(root / "run/train_cache"),
                    "--dev-cache",
                    str(root / "run/dev_cache"),
                    "--output",
                    str(root / "evaluation"),
                ]
            )
            cfg.write_text(
                json.dumps(
                    {
                        k: "SYNTHETIC"
                        for k in [
                            "cohort",
                            "support",
                            "seeds",
                            "preprocessing",
                            "classifier",
                            "calibration",
                            "threshold",
                        ]
                    }
                )
            )
            main(
                [
                    "seal",
                    "--config",
                    str(cfg),
                    "--artifacts",
                    str(root / "run/result.json"),
                    "--output",
                    str(root / "seal.json"),
                ]
            )

    def test_real_adapter_contract_with_fake_checkpoint_and_tokenizer(self):
        class FakeModel(torch.nn.Module):
            context_length = 8

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def encode_image(self, x):
                return torch.ones((len(x), 4), device=x.device)

            def encode_text(self, x):
                return torch.ones((len(x), 4), device=x.device)

        class Transform:
            def __call__(self, image):
                return torch.ones((3, 2, 2))

            def __str__(self):
                return "FAKE_PREPROCESS"

        class Tokenizer:
            def __init__(self, path, context_length, **kwargs):
                self.clean_fn = lambda x: x

            def tokenizer(self, texts, **kwargs):
                return {"input_ids": [[1] * (len(t.split()) + 2) for t in texts]}

            def __call__(self, texts, context_length):
                return torch.ones((len(texts), context_length), dtype=torch.long)

        config = {"text_cfg": {"hf_tokenizer_name": TOKENIZER}}
        module = types.ModuleType("open_clip")
        module.get_model_config = lambda _: config
        module.create_model_and_transforms = lambda *a, **kw: (FakeModel(), None, Transform())
        tokenizer_module = types.ModuleType("open_clip.tokenizer")
        tokenizer_module.HFTokenizer = Tokenizer
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, {"open_clip": module, "open_clip.tokenizer": tokenizer_module}),
        ):
            path = Path(d)
            ckpt = path / "FAKE.pt"
            ckpt.write_bytes(b"FAKE CHECKPOINT FOR UNIT TEST ONLY")
            token = path / "tokenizer.json"
            token.write_text("{}")
            lock = {
                "checkpoint_path": str(ckpt),
                "checkpoint_sha256": file_hash(ckpt),
                "tokenizer_path": d,
                "tokenizer_files": {"tokenizer.json": file_hash(token)},
                "revision": "FAKE-TEST",
                "model_config_sha256": digest(config),
                "preprocessing": "FAKE_PREPROCESS",
                "context_length": 8,
                "dependencies": {"torch": importlib.metadata.version("torch")},
            }
            encoder = MetaCLIPEncoder(lock)
            self.assertFalse(encoder.model.training)
            self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
            np.testing.assert_allclose(np.linalg.norm(encoder.encode_texts(["Một ảnh mèo"]), axis=1), 1)
            np.testing.assert_allclose(
                np.linalg.norm(encoder.encode_images([Image.new("RGB", (8, 8))]), axis=1), 1
            )
            with self.assertRaisesRegex(ValueError, "TEXT_CONTEXT_EXCEEDED"):
                encoder.encode_texts(["one " * 10])
            with self.assertRaisesRegex(ValueError, "EMPTY_TITLE"):
                encoder.encode_texts([" "])
            for changed in [
                {"checkpoint_sha256": "bad"},
                {"context_length": 77},
                {"tokenizer_files": {}},
                {"tokenizer_files": {"tokenizer.json": "bad"}},
                {"model_config_sha256": "bad"},
                {"dependencies": {"torch": "wrong"}},
            ]:
                with self.assertRaises(ValueError):
                    MetaCLIPEncoder({**lock, **changed})
            from fakeddit_v3.encoding import capture_runtime

            actual_version = importlib.metadata.version
            with patch(
                "importlib.metadata.version",
                side_effect=lambda name: (
                    "FAKE" if name in ["open_clip_torch", "transformers"] else actual_version(name)
                ),
            ):
                captured = capture_runtime(ckpt, path, "FAKE-SOURCE", path / "runtime.json")
            self.assertEqual(captured["context_length"], 8)
            self.assertEqual(captured["checkpoint_sha256"], file_hash(ckpt))
            with self.assertRaises(FileExistsError):
                capture_runtime(ckpt, path, "FAKE-SOURCE", path / "runtime.json")


if __name__ == "__main__":
    unittest.main()
