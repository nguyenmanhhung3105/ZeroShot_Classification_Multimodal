"""Portable seals must retain integrity without depending on the creator's paths."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fakeddit_v3.common import digest, file_hash
from fakeddit_v3.demo import InferenceService
from fakeddit_v3.encoding import ARCH, TOKENIZER
from fakeddit_v3.protocol import verify_lock


class PortableSealTests(unittest.TestCase):
    def test_shared_encoder_survives_relocation_and_rejects_wrong_backbone(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "head").mkdir()
            dependencies = dict(
                torch="2.11.0", Pillow="10.2.0", open_clip_torch="3.3.0", transformers="4.57.6"
            )
            runtime = dict(
                checkpoint_path="/old/mac/model",
                tokenizer_path="/old/mac/tokenizer",
                checkpoint_sha256="fixture",
                tokenizer_files={"test": "fixture"},
                revision="fixture",
                model_config_sha256="fixture",
                preprocessing="fixture",
                context_length=77,
                dtype="torch.float32",
                dependencies=dependencies,
            )
            source = dict(
                runtime, architecture=ARCH, tokenizer=TOKENIZER, execution_mode="live_inference", device="cpu"
            )
            live = dict(
                source, checkpoint_path="/kaggle/model", tokenizer_path="/kaggle/tokenizer", device="cuda"
            )
            (base / "runtime-lock.json").write_text(json.dumps(runtime))
            (base / "head/model.json").write_text(
                json.dumps({"metadata": {"identity": {"backbone": digest(source), "cohort": "fixture"}}})
            )
            (base / "head/weights.npz").write_bytes(b"fake fixture, never loaded")
            (base / "head/checksums.json").write_text("{}")
            calibration = {
                "classifier_identity": {
                    "weights_sha256": file_hash(base / "head/weights.npz"),
                    "model_sha256": file_hash(base / "head/model.json"),
                    "cohort": "fixture",
                }
            }
            (base / "calibration.json").write_text(json.dumps(calibration))
            lock = dict(
                status="sealed",
                portable_paths=True,
                artifacts={str(p.relative_to(base)): file_hash(p) for p in base.rglob("*") if p.is_file()},
            )
            lock["fingerprint"] = digest(lock)
            (base / "protocol.json").write_text(json.dumps(lock))
            encoder = SimpleNamespace(metadata=live)
            with patch("fakeddit_v3.demo.load_head", return_value=object()):
                service = InferenceService(bundle=base, encoder=encoder)
                self.assertIs(service.encoder, encoder)
                encoder.metadata = dict(live, checkpoint_sha256="wrong")
                with self.assertRaisesRegex(ValueError, "encoder mismatch"):
                    InferenceService(bundle=base, encoder=encoder)
                encoder.metadata = dict(live, dependencies=dict(dependencies, Pillow="11.0.0"))
                with self.assertRaisesRegex(ValueError, "Pillow mismatch"):
                    InferenceService(bundle=base, encoder=encoder)

    def test_relative_artifacts_resolve_inside_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            artifact = base / "runtime-lock.json"
            artifact.write_text("{}")
            lock = dict(status="sealed", artifacts={artifact.name: file_hash(artifact)})
            lock["fingerprint"] = digest(lock)
            self.assertTrue(verify_lock(lock, base_dir=base))
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError, "modified"):
                verify_lock(lock, base_dir=base)

    def test_portable_seal_rejects_escape(self):
        lock = dict(status="sealed", artifacts={"../outside": "unused"})
        lock["fingerprint"] = digest(lock)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "outside"):
                verify_lock(lock, base_dir=Path(folder))
