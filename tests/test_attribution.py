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
        np.testing.assert_allclose(r["residual"], 0, atol=5e-7)

    def test_refine_only_unresolved_classes(self):
        from fakeddit_v3.attribution import refine_integral

        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)

        def score(x, e):
            return torch.stack([x.sum() + e.sum(), torch.exp(-100 * x.sum()) + e.sum()])

        r = refine_integral(score, x, e, x * 0, e * 0, steps=4, seconds=5)
        self.assertEqual(r["class_steps"][0], 4)
        self.assertGreater(r["class_steps"][1], 4)
        np.testing.assert_allclose(r["residual"], 0, atol=0.001)

    def test_refinement_near_baseline(self):
        from fakeddit_v3.attribution import refine_integral

        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)

        def score(x, e):
            return (torch.exp(-100 * x.sum()) + 0 * e.sum()).reshape(1)

        r = refine_integral(score, x, e, x * 0, e * 0, steps=4, seconds=5)
        self.assertGreater(r["steps"], 4)
        self.assertLess(abs(r["residual"][0]), 0.051)

    def test_timeout_records_attempted_32_steps_without_relabelling_16_step_result(self):
        from unittest.mock import patch

        from fakeddit_v3.attribution import refine_integral

        completed = dict(
            complete=True, steps=16, steps_completed=16,
            logits=np.array([1.0]), baseline=np.array([0.0]),
            residual=np.array([0.3]), image_values=np.array([[[0.4]]]),
            text_values=np.array([[0.3]]),
        )
        interrupted = dict(complete=False, steps=32, steps_completed=9)
        with patch("fakeddit_v3.attribution.integrate", side_effect=[copy.deepcopy(completed), interrupted]) as run:
            result = refine_integral(None, None, None, None, None, steps=16, seconds=30)
        self.assertEqual([call.kwargs["steps"] for call in run.call_args_list], [16, 32])
        self.assertEqual(result["class_steps"], [16])
        np.testing.assert_array_equal(result["image_values"], completed["image_values"])
        np.testing.assert_array_equal(result["residual"], completed["residual"])
        diagnostic = result["integration_diagnostic"]
        self.assertEqual(diagnostic["stop_reason"], "time_budget")
        self.assertEqual(diagnostic["attempts"][-1], dict(
            steps=32, steps_completed=9, complete=False, quadrature="gauss_legendre"
        ))

    def test_adaptive_quadrature_resolves_sharp_normalized_feature(self):
        from fakeddit_v3.attribution import refine_integral

        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)

        def score(x, e):
            z = x.sum() - .37
            value = z / torch.sqrt(z.square() + .003 ** 2) + .5 * e.sum()
            return torch.stack([value, -value])

        fixed = integrate(score, x, e, x * 0, e * 0, steps=128)
        self.assertGreater(abs(fixed["residual"][0]), 1.0)
        result = refine_integral(score, x, e, x * 0, e * 0, steps=16, seconds=5)
        self.assertEqual(result["integration_diagnostic"]["stop_reason"], "converged")
        self.assertLess(np.max(np.abs(result["residual"])), .01)
        np.testing.assert_array_equal(result["logits"], fixed["logits"])
        np.testing.assert_allclose(result["text_values"], [[.5], [-.5]], atol=1e-6)
        image_exact = float(score(x, e * 0)[0] - score(x * 0, e * 0)[0])
        self.assertAlmostEqual(float(result["image_values"][0].sum()), image_exact, delta=.01)
        self.assertIn("adaptive_gauss_legendre", [a["quadrature"] for a in result["integration_diagnostic"]["attempts"]])

    def test_adaptive_timeout_discards_half_finished_split(self):
        from unittest.mock import patch

        from fakeddit_v3.attribution import integrate_adaptive

        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)
        calls = [0]

        def score(x, e):
            calls[0] += 1
            return (torch.tanh(100 * (x.sum() - .37)) + .5 * e.sum()).reshape(1)

        baseline = integrate_adaptive(score, x, e, x * 0, e * 0, steps=8, seconds=5)
        calls[0] = 0
        with patch("fakeddit_v3.attribution.time.monotonic", side_effect=lambda: 2 if calls[0] >= 11 else 0):
            timed = integrate_adaptive(score, x, e, x * 0, e * 0, steps=16, seconds=1)
        self.assertTrue(timed["complete"])
        self.assertEqual(timed["adaptive_stop_reason"], "time_budget")
        self.assertEqual(timed["interval_count"], 1)
        self.assertLessEqual(timed["steps_completed"], 16)
        np.testing.assert_array_equal(timed["image_values"], baseline["image_values"])
        np.testing.assert_array_equal(timed["residual"], baseline["residual"])

    def test_known_spatial_regions_and_unicode_words_match_actual_score_changes(self):
        from fakeddit_v3.attribution import _group_values, integrate_adaptive

        x = torch.ones(1, 3, 29, 43)
        e = torch.ones(1, 4, 2)
        weights = torch.zeros_like(x)
        weights[:, :, :14, :14] = 3 / (3 * 14 * 14)
        weights[:, :, 14:28, 28:42] = -2 / (3 * 14 * 14)
        token_weights = torch.tensor([[[0., 0.], [2., 2.], [-.5, -.5], [0., 0.]]])

        def score(x, e):
            z = (x * weights).sum() + (e * token_weights).sum() + 7
            return torch.stack([z, -z])

        r = integrate_adaptive(score, x, e, x * 0, e * 0)
        regions, words = _group_values(r, '🙂 chữ', [(0, 0), (0, 1), (2, 5), (0, 0)], 29, 43)
        observed = {(q['x1'], q['y1'], q['x2'], q['y2']): q['values'][0] for q in regions}
        self.assertEqual(len(observed), 12)  # Partial bottom/right edge cells included.
        self.assertAlmostEqual(observed[(0, 0, 14, 14)], 3, places=5)
        self.assertAlmostEqual(observed[(28, 14, 42, 28)], -2, places=5)
        for box, value in observed.items():
            if box not in [(0, 0, 14, 14), (28, 14, 42, 28)]:
                self.assertEqual(value, 0)
        np.testing.assert_allclose([w['values'][0] for w in words], [4, -1], atol=1e-6)
        for region in regions:
            deleted = x.clone()
            deleted[:, :, region['y1']:region['y2'], region['x1']:region['x2']] = 0
            measured = float((score(x, e) - score(deleted, e))[0])
            self.assertAlmostEqual(region['values'][0], measured, places=5)
        for token, word in enumerate(words, start=1):
            deleted = e.clone()
            deleted[:, token] = 0
            self.assertAlmostEqual(word['values'][0], float((score(x, e)-score(x, deleted))[0]), places=5)
        # This equality is guaranteed only by this additive fixture, not arbitrary VLMs.
        np.testing.assert_allclose(r['residual'], 0, atol=1e-6)

    def test_region_partition_conserves_pixels_in_small_and_partial_edge_images(self):
        from fakeddit_v3.attribution import _group_values

        rng = np.random.default_rng(23)
        for height, width in [(1, 1), (13, 17), (28, 28), (224, 224), (225, 229)]:
            with self.subTest(size=(width, height)):
                values = rng.normal(size=(2, height, width))
                tokens = rng.normal(size=(2, 4))
                result = {'image_values': values, 'text_values': tokens}
                regions, words = _group_values(result, '🙂 chữ', [(0, 0), (0, 1), (2, 5), (0, 0)], height, width)
                coverage = np.zeros((height, width), dtype=int)
                for r in regions:
                    self.assertTrue(0 <= r['x1'] < r['x2'] <= width)
                    self.assertTrue(0 <= r['y1'] < r['y2'] <= height)
                    coverage[r['y1']:r['y2'], r['x1']:r['x2']] += 1
                np.testing.assert_array_equal(coverage, 1)
                np.testing.assert_allclose(np.sum([r['values'] for r in regions], axis=0), values.sum((1, 2)))
                self.assertEqual([w['text'] for w in words], ['🙂', 'chữ'])
                np.testing.assert_allclose(np.sum([w['values'] for w in words], axis=0), tokens[:, 1:3].sum(1))

    def test_live_path_starts_adaptive_without_waiting_for_64_step_round(self):
        from fakeddit_v3.attribution import refine_integral

        x = torch.ones(1, 1, 1, 1)
        e = torch.ones(1, 1, 1)
        result = refine_integral(lambda x, e: (x.sum()+e.sum()).reshape(1),
                                 x, e, x*0, e*0, steps=16, seconds=5, adaptive_first=True)
        self.assertEqual(result['integration_diagnostic']['attempts'][0]['quadrature'], 'adaptive_gauss_legendre')
        self.assertEqual(result['integration_diagnostic']['stop_reason'], 'converged')

    def test_local_sensitivity_uses_actual_input_and_not_integrated_scores(self):
        from fakeddit_v3.attribution import local_sensitivity

        x = torch.tensor([[[[3.0]], [[4.0]]]])
        e = torch.tensor([[[1.0, 2.0]]])

        def score(x, e):
            value = x.square().sum() + e.sum()
            return torch.stack([value, -value])

        local = local_sensitivity(score, x, e)
        np.testing.assert_allclose(local["image_values"].ravel(), [100, 100])
        np.testing.assert_allclose(local["text_values"].ravel(), [2, 2])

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

        from fakeddit_v3.serving import ServingHead
        from fakeddit_v3.zero_context import ContextualZeroHead

        rng = np.random.default_rng(27)
        cv, ct = [unit(rng.normal(size=(149, 4))) for _ in range(2)]
        for task, n in (("2way", 2), ("6way", 6)):
            prior = SimpleNamespace(predict=lambda v, t, n=n: {"scores": np.full((len(v), n), 1 / n)})
            context = ContextualZeroHead(
                prior,
                unit(rng.normal(size=(n, 8))),
                task,
                batch_size=150 if n == 2 else 75,
                fusion_head=prior if n == 6 else None,
                context_weight=0.1,
            )
            head = ServingHead("contextual_zero", {}, {task: context}, cv, ct)
            orig = head.predict(v, t, task)
            r = explain_relevance(
                SimpleNamespace(encoder=encoder, head=head),
                image,
                "🙂 chữ",
                task,
                orig["logits"][0],
                context_stages=orig["context_stages"],
                steps=4,
            )
            self.assertTrue(r.get("complete"), r)
            self.assertEqual(r["score_units"], "anchor_cosine")
            validate_attribution(r, orig["logits"][0])
            bad = copy.deepcopy(r)
            bad["context_stages"]["posterior"][0] += 1
            with self.assertRaises(ValueError):
                validate_attribution(bad, orig["logits"][0])
            params = {"weight": rng.normal(size=(n, 17)), "bias": rng.normal(size=n)}
            head = ServingHead("fewshot_flat", {task: params}, {}, None, None)
            native = head.predict(v, t, task)
            expected = native["logits"][0]
            np.testing.assert_allclose(
                np.sum(list(native["feature_scores"].values()), axis=0), expected, atol=1e-5
            )
            timed = explain_relevance(
                SimpleNamespace(encoder=encoder, head=head), image, "🙂 chữ", task, expected, seconds=1e-12
            )
            self.assertFalse(timed.get("complete"))
            self.assertNotIn("sensitivity", timed)
            self.assertIn("feature_scores", timed)
            validate_attribution(timed, expected)
            self.assertFalse(model.embedding._forward_hooks)
            r = explain_relevance(
                SimpleNamespace(encoder=encoder, head=head), image, "🙂 chữ", task, expected, steps=4
            )
            np.testing.assert_allclose(
                np.sum(list(r["feature_scores"].values()), axis=0), expected, atol=1e-5
            )
            validate_attribution(r, expected)


class OpenCLIPRuntimeTests(unittest.TestCase):
    def test_native_clip_and_custom_text_clip_without_checkpoint(self):
        try:
            from open_clip.model import CLIP, CustomTextCLIP
        except ImportError:
            self.skipTest("OpenCLIP encoder extra not installed")
        import torch.nn.functional as F
        from PIL import Image

        from fakeddit_v3.attribution import text_embedding_layer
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

        def preprocess(image):
            return torch.tensor(np.asarray(image).copy()).permute(2, 0, 1).float() / 127.5 - 1

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for model_class in (CLIP, CustomTextCLIP):
                with self.subTest(model=model_class.__name__), torch.random.fork_rng():
                    torch.manual_seed(19)
                    model = (
                        model_class(
                            embed_dim=4,
                            vision_cfg=dict(layers=1, width=32, head_width=8, patch_size=14, image_size=28),
                            text_cfg=dict(context_length=4, vocab_size=8, width=16, heads=2, layers=1),
                        )
                        .eval()
                        .requires_grad_(False)
                    )
                    model.visual.image_mean = (0.5, 0.5, 0.5)
                    model.visual.image_std = (0.5, 0.5, 0.5)
                    embedding = text_embedding_layer(model)
                    if model_class is CLIP:
                        self.assertFalse(hasattr(model, "text"))
                        self.assertIs(embedding, model.token_embedding)
                    else:
                        self.assertIs(embedding, model.text.token_embedding)
                    tokenizer = Tokenizer()
                    encoder = SimpleNamespace(
                        model=model, tokenizer=tokenizer, device="cpu", context=4, preprocess=preprocess
                    )
                    rng = np.random.default_rng(7)
                    anchors = unit(rng.normal(size=(6, 4)).astype(np.float32))[:, None, :]
                    head = FrozenPromptHead({"image": anchors, "title": anchors[::-1].copy()})
                    service = SimpleNamespace(encoder=encoder, head=head)
                    image = Image.new("RGB", (28, 28), (180, 80, 30))
                    with torch.no_grad():
                        v = F.normalize(model.encode_image(preprocess(image)[None]), dim=-1).numpy()
                        t = F.normalize(
                            model.encode_text(tokenizer(["🙂 chữ"], context_length=4)), dim=-1
                        ).numpy()
                    for task in ("2way", "6way"):
                        expected = head.predict(v, t, task)["logits"][0]
                        result = explain_relevance(
                            service, image, "🙂 chữ", task, expected, steps=4, seconds=20
                        )
                        self.assertTrue(result.get("complete"), result)
                        validate_attribution(result, expected)
                        self.assertEqual(len(result["regions"]), 4)
                        self.assertFalse(embedding._forward_hooks)
                        self.assertTrue(all(p.grad is None for p in model.parameters()))
        finally:
            torch.set_num_threads(previous_threads)

    def test_safe_stage_diagnostic_does_not_expose_exception(self):
        from unittest.mock import patch

        service = SimpleNamespace(head=SimpleNamespace(method="fewshot_flat", models={}))
        with patch(
            "fakeddit_v3.attribution.scorer", side_effect=RuntimeError("/private/secret=do-not-return")
        ):
            result = explain_relevance(service, None, "title", "2way", [0, 1])
        self.assertEqual(result["diagnostic"], dict(stage="scorer", error_type="RuntimeError"))
        self.assertNotIn("do-not-return", str(result))
