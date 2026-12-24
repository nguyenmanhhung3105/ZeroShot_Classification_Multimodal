"""Small deterministic CPU graphs only. No checkpoints, dataset or model downloads."""

import copy
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from fakeddit_v3.attribution import explain_relevance, integrate, scorer, validate_attribution
from fakeddit_v3.zero_demo import FrozenPromptHead


class AttributionTests(unittest.TestCase):
    def test_joint_linear_completeness_and_each_class(self):
        x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        e = torch.tensor([[[2.0, 3.0], [4.0, 5.0]]])

        def score(x, e):
            return torch.stack([2 * x.sum() - 3 * e.sum() + 7, -x.sum() + e.sum() - 2])

        r = integrate(score, x, e, x * 0, e * 0, steps=4)
        np.testing.assert_allclose(r["image_values"][0], [[2, 4], [6, 8]])
        np.testing.assert_allclose(r["text_values"][0], [-15, -27])
        np.testing.assert_allclose(r["baseline"], [7, -2])
        np.testing.assert_allclose(r["residual"], 0)

    def test_joint_interaction_is_allocated_without_double_counting(self):
        x = torch.ones(1, 1, 1, 1) * 2
        e = torch.ones(1, 1, 1) * 3

        def score(x, e):
            z = x.sum() * e.sum()
            return torch.stack([z, -z])

        r = integrate(score, x, e, x * 0, e * 0, steps=4)
        np.testing.assert_allclose(r["image_values"].reshape(2), [3, -3])
        np.testing.assert_allclose(r["text_values"].reshape(2), [3, -3])
        np.testing.assert_allclose(r["residual"], 0)

    def test_timeout_does_not_publish_partial_maps(self):
        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)
        r = integrate(
            lambda x, e: torch.stack([x.sum() + e.sum(), x.sum() - e.sum()]),
            x,
            e,
            x * 0,
            e * 0,
            seconds=1e-12,
        )
        self.assertFalse(r["complete"])
        self.assertNotIn("image_values", r)

    def test_frozen_and_fewshot_score_parity_both_tasks(self):
        rng = np.random.default_rng(11)
        p = rng.normal(size=(6, 3, 4))
        p /= np.linalg.norm(p, axis=-1, keepdims=True)
        head = FrozenPromptHead({"image": p, "title": p[::-1].copy()})
        v = rng.normal(size=(1, 4))
        v /= np.linalg.norm(v)
        t = rng.normal(size=(1, 4))
        t /= np.linalg.norm(t)
        for task in ("2way", "6way"):
            z = scorer(SimpleNamespace(head=head), task)(torch.tensor(v), torch.tensor(t)).numpy()
            np.testing.assert_allclose(z, head.predict(v, t, task)["logits"][0], atol=1e-7)
            c = 2 if task == "2way" else 6
            model = {"weight": rng.normal(size=(c, 17)), "bias": rng.normal(size=c)}
            service = SimpleNamespace(head=SimpleNamespace(method="fewshot_flat", models={task: model}))
            z = scorer(service, task)(torch.tensor(v), torch.tensor(t)).numpy()
            from fakeddit_v3.adaptation import probe_features

            np.testing.assert_allclose(
                z, (probe_features(v, t, "vtr_raw") @ model["weight"].T + model["bias"])[0]
            )

    def test_contextual_never_substitutes_zero_head(self):
        s = SimpleNamespace(head=SimpleNamespace(method="contextual_zero"))
        r = explain_relevance(s, None, "title", "2way", [0, 1])
        self.assertEqual(r["evidence_reason_codes"], ["ATTRIBUTION_SCORER_UNSUPPORTED"])

    def test_validation_rejects_tampered_sum_word_and_region(self):
        e = dict(
            complete=True,
            baseline=[1, 2],
            logits=[7, 8],
            image_total=[2, 3],
            text_total=[3, 2],
            unassigned_text=[0, 0],
            residual=[1, 1],
            image_size=[1, 1],
            title="🙂 chữ",
            regions=[dict(x1=0, y1=0, x2=1, y2=1, values=[2, 3])],
            words=[dict(start=2, end=5, text="chữ", values=[3, 2])],
        )
        validate_attribution(e, [7, 8])
        for change in ("residual", "word", "region"):
            bad = copy.deepcopy(e)
            if change == "residual":
                bad["residual"][0] = 10
            if change == "word":
                bad["words"][0]["start"] = 1
            if change == "region":
                bad["regions"][0]["x2"] = 2
            with self.assertRaises(ValueError):
                validate_attribution(bad, [7, 8])


if __name__ == "__main__":
    unittest.main()


class EncoderPathTests(unittest.TestCase):
    def test_token_hook_pixels_all_classes_and_cleanup(self):
        import torch.nn.functional as F
        from PIL import Image

        from fakeddit_v3.encoding import unit

        class Tokenizer:
            clean_fn = staticmethod(lambda text: text)

            def __init__(self):
                self.tokenizer = self

            def __call__(self, texts, context_length=None, **kwargs):
                ids = torch.tensor([[1, 2, 3, 4]])
                if context_length:
                    return ids
                return {"input_ids": ids, "offset_mapping": torch.tensor([[[0, 0], [0, 1], [2, 5], [0, 0]]])}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(5, 4)
                self.text = SimpleNamespace(
                    transformer=SimpleNamespace(get_input_embeddings=lambda: self.embedding)
                )
                self.visual = SimpleNamespace(image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5))

            def encode_image(self, pixels):
                return torch.cat([pixels.mean((2, 3)), pixels.mean((1, 2, 3))[:, None]], 1) + 1

            def encode_text(self, ids):
                return self.embedding(ids).mean(1)

        with torch.random.fork_rng():
            torch.manual_seed(7)
            model = Model().eval().requires_grad_(False)
        tokenizer = Tokenizer()

        def preprocess(image):
            return torch.tensor(np.asarray(image).copy()).permute(2, 0, 1).float() / 127.5 - 1

        encoder = SimpleNamespace(
            model=model, tokenizer=tokenizer, device="cpu", context=4, preprocess=preprocess
        )
        anchors = unit(np.arange(1, 25, dtype=np.float32).reshape(6, 4))[:, None, :]
        head = FrozenPromptHead({"image": anchors, "title": anchors[::-1].copy()})
        service = SimpleNamespace(encoder=encoder, head=head)
        image = Image.new("RGB", (2, 2), (180, 80, 30))
        with torch.no_grad():
            v = F.normalize(model.encode_image(preprocess(image)[None]), dim=-1).numpy()
            t = F.normalize(model.encode_text(tokenizer(["🙂 chữ"], context_length=4)), dim=-1).numpy()
        for task in ("2way", "6way"):
            expected = head.predict(v, t, task)["logits"][0]
            r = explain_relevance(service, image, "🙂 chữ", task, expected, steps=8, seconds=20)
            self.assertTrue(r.get("complete"), r)
            validate_attribution(r, expected)
            self.assertEqual([w["text"] for w in r["words"]], ["🙂", "chữ"])
            self.assertFalse(model.embedding._forward_hooks)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
