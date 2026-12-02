import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.adaptation import METHODS, AdaptedHead, fit, fold_linear, to_fixed_branches
from fakeddit_v3.encoding import unit
from fakeddit_v3.zeroshot import REPRESENTATION_METHODS, predict, predict_neutral, predict_representation


class RepresentationTests(unittest.TestCase):
    def test_neutral_missing_evidence_has_no_cross_modality_offset(self):
        rng = np.random.default_rng(23)
        v, t = unit(rng.normal(size=(9, 8))), unit(rng.normal(size=(9, 8)))
        proto = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        centered = predict_neutral(v, t, proto, mask=False)["scores"]
        original = predict(v, t, proto, "prototype_vt")["scores"]
        np.testing.assert_array_equal(centered.argmax(1), original.argmax(1))
        for aggregation in ["prototype", "max"]:
            out = predict_neutral(v, t, proto, aggregation=aggregation, standardize=True)
            swapped = predict_neutral(v[::-1], t, proto, aggregation=aggregation, standardize=True)
            np.testing.assert_allclose(out["scores"][:, 3], swapped["scores"][:, 3], atol=1e-6)
            np.testing.assert_array_equal(out["branches"][:, 0, 3], 0)

    def test_zero_controls_preserve_batch_independence_and_use_only_prompts(self):
        rng = np.random.default_rng(31)
        v, t = unit(rng.normal(size=(12, 8))), unit(rng.normal(size=(12, 8)))
        proto = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        for method in REPRESENTATION_METHODS:
            out = predict_representation(v, t, proto, method)
            self.assertEqual(out["scores"].shape, (12, 6))
            np.testing.assert_allclose(
                out["scores"][:1], predict_representation(v[:1], t[:1], proto, method)["scores"], atol=1e-6
            )
            np.testing.assert_array_equal(out["alpha"][:, 2], 0)
        expected = np.einsum("nd,cpd->ncp", v, proto["image"]).max(-1)
        np.testing.assert_allclose(
            predict_representation(v, t, proto, "max_image")["scores"], expected, atol=1e-6
        )

    def test_scaling_fits_support_only_keeps_raw_cosine_and_replays(self):
        rng = np.random.default_rng(17)
        v, t = unit(rng.normal(size=(12, 4))), unit(rng.normal(size=(12, 4)))
        for method in METHODS:
            model = fit(v, t, np.arange(12) % 6, method, 11, lr=0.001, weight_decay=0.001, epochs=2)
            mean, scale = model.mean.clone(), model.scale.clone()
            before = model.predict(v, t)["logits"]
            if method.endswith("_linear") or method == "standard_fixed":
                folded = fold_linear(model).predict(v, t)["logits"]
                np.testing.assert_allclose(folded, before, atol=1e-5, rtol=1e-5)
                np.testing.assert_array_equal(folded.argmax(1), before.argmax(1))
                if method != "standard_vt_linear":
                    exported = to_fixed_branches(model).predict(v, t)
                    np.testing.assert_allclose(exported["logits"], before, atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(
                        (exported["alpha"][:, :, None] * exported["branches"]).sum(1),
                        before,
                        atol=1e-5,
                        rtol=1e-5,
                    )
            model.predict(v[::-1].copy(), t)
            torch.testing.assert_close(model.mean, mean)
            torch.testing.assert_close(model.scale, scale)
            if method != "standard_vt_linear":
                parts = model.raw(torch.from_numpy(v), torch.from_numpy(t))
                np.testing.assert_allclose(parts[-1].numpy().ravel(), (v * t).sum(1), atol=1e-6)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "weights.npz"
                np.savez_compressed(path, **{k: x.detach().numpy() for k, x in model.state_dict().items()})
                restored = AdaptedHead(4, method)
                with np.load(path, allow_pickle=False) as state:
                    restored.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
                np.testing.assert_array_equal(before, restored.predict(v, t)["logits"])
        with self.assertRaises(ValueError):
            fit(v, t, np.ones(12) * 0.5, METHODS[0], 11, lr=0.001, weight_decay=0.001, epochs=1)
