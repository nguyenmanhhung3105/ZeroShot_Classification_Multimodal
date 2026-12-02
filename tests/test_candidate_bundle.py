import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from fakeddit_v3.common import read_json, seal_files, write_json
from fakeddit_v3.demo import InferenceService
from fakeddit_v3.encoding import ARCH, TOKENIZER, SyntheticEncoder
from fakeddit_v3.models import HeadModel, save_head
from tools.review_block_heads import prepare_bundle


class CandidateBundleTests(unittest.TestCase):
    def test_bundle_identity_output_version_and_no_overwrite_with_fake_encoder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "classifiers"
            (source / "seed_11").mkdir(parents=True)
            with torch.random.fork_rng():
                torch.manual_seed(11)
                head = HeadModel(8, "fixed").eval()
            save_head(head, source / "seed_11/head", dict(method_version="synthetic-candidate-version"))
            write_json(
                source / "seed_11/calibration.json",
                dict(
                    status="calibrated",
                    temperature=1.0,
                    review=dict(threshold=0.5),
                    validated_languages=[],
                    classifier_identity={},
                ),
            )
            write_json(
                source / "frozen_candidate.json",
                dict(
                    default_seed=11,
                    support={"11": ["fake-support"]},
                    cohort="synthetic-cohort",
                    backbone="fake-cache-backbone",
                ),
            )
            seal_files(source)
            runtime = dict(
                preprocessing="fake-no-weights",
                checkpoint_sha256="fake",
                tokenizer_files={"fake": "fake"},
                model_config_sha256="fake",
                context_length=8,
            )
            frozen = read_json(source / "frozen_candidate.json")
            frozen["encoder_assets"] = runtime
            write_json(source / "frozen_candidate.json", frozen)
            seal_files(source)
            write_json(root / "runtime.json", runtime)
            prepare_bundle(source, root / "runtime.json", root / "bundle")
            fake = SyntheticEncoder()
            fake.metadata = {
                **runtime,
                "architecture": ARCH,
                "tokenizer": TOKENIZER,
                "execution_mode": "live_inference",
                "device": "cpu",
            }
            with patch("fakeddit_v3.demo.MetaCLIPEncoder", return_value=fake):
                service = InferenceService(bundle=root / "bundle")
            stream = BytesIO()
            Image.new("RGB", (4, 4), "red").save(stream, format="PNG")
            result = service.infer(
                dict(
                    image=base64.b64encode(stream.getvalue()).decode(),
                    title="five words are present here",
                    language="en",
                )
            )
            self.assertEqual(result["method_version"], "synthetic-candidate-version")
            self.assertEqual(result["evidence_status"], "not_computed")
            self.assertEqual(len(result["raw_logits"]), 6)
            self.assertEqual(service.infer(dict(title=""))["method_version"], "synthetic-candidate-version")
            with self.assertRaises(FileExistsError):
                prepare_bundle(source, root / "runtime.json", root / "bundle")
            self.assertEqual(read_json(root / "bundle/bundle.json")["seed"], 11)
            write_json(root / "wrong_runtime.json", {**runtime, "checkpoint_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                prepare_bundle(source, root / "wrong_runtime.json", root / "rejected_bundle")
            self.assertFalse((root / "rejected_bundle").exists())
            dependencies = dict(
                Pillow="13.0.0", torch="2.11.0+cu130", open_clip_torch="3.3.0", transformers="4.57.6"
            )
            frozen["encoder_dependencies"] = dependencies
            write_json(source / "frozen_candidate.json", frozen)
            seal_files(source)
            write_json(
                root / "mismatched_pillow.json",
                {**runtime, "dependencies": {**dependencies, "Pillow": "10.2.0"}},
            )
            with self.assertRaisesRegex(ValueError, "Pillow mismatch"):
                prepare_bundle(source, root / "mismatched_pillow.json", root / "rejected_pillow")
            self.assertFalse((root / "rejected_pillow").exists())
