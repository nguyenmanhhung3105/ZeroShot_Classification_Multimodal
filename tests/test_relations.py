import unittest

import numpy as np

from fakeddit_v3.relations import (
    conditioned_scores,
    contextual_prompts,
    cross_difference,
    derangement,
    grounded_class_scores,
    interaction_audit,
    interaction_summary,
    region_phrase_grounding,
    reviewed_phrases,
)


class RelationTests(unittest.TestCase):
    def test_source_pair_auc_handles_order_ties_and_rejects_unaligned_scores(self):
        from tools.review_metaclip_contract import source_pair_auc

        self.assertEqual(source_pair_auc([3.0, 4.0], [1.0, 2.0]), 1.0)
        self.assertEqual(source_pair_auc([1.0, 2.0], [3.0, 4.0]), 0.0)
        self.assertEqual(source_pair_auc([1.0, 1.0], [1.0, 1.0]), 0.5)
        with self.assertRaises(ValueError):
            source_pair_auc([1.0], [2.0, 3.0])
        with self.assertRaises(ValueError):
            source_pair_auc([float("nan")], [1.0])

    def test_reviewed_unicode_spans_cannot_cut_names_or_negation(self):
        text = "Nguyễn không rời Hà Nội"
        self.assertEqual(reviewed_phrases(text, [(0, 12)], [(0, 6), (7, 12)])[0]["text"], "Nguyễn không")
        with self.assertRaises(ValueError):
            reviewed_phrases(text, [(0, 9)], [(7, 12)])
        with self.assertRaises(ValueError):
            reviewed_phrases(text, [(0, 6), (5, 9)])
        self.assertEqual(reviewed_phrases("東京へ行かない", [(0, 7)], [(3, 7)])[0]["end"], 7)

    def test_region_phrase_pooling_and_controls_are_replayable(self):
        regions = np.eye(3)
        phrases = regions[[2, 0]]
        result = region_phrase_grounding(regions, phrases, regions[1])
        np.testing.assert_array_equal(result["selected_regions"], [2, 0])
        np.testing.assert_array_equal(result["best_affinities"], [1, 1])
        ctx = np.tile(np.eye(3), (2, 1))
        scores, _ = grounded_class_scores(regions, phrases, ctx, np.zeros((6, 3)), regions[1])
        np.testing.assert_allclose(scores, [0.5, 0, 0.5, 0.5, 0, 0.5])
        # Region order changes indices, not scores; identical region/phrase input
        # has the same result regardless of any external evaluation labels.
        other, _ = grounded_class_scores(regions[::-1], phrases, ctx, np.zeros((6, 3)), regions[1])
        np.testing.assert_allclose(scores, other)
        with self.assertRaises(ValueError):
            region_phrase_grounding(regions * 2, phrases, regions[1])
        with self.assertRaises(ValueError):
            region_phrase_grounding(regions, np.full((2, 3), np.nan), regions[1])

    def test_joint_scalar_shared_by_all_classes_is_not_decision_interaction(self):
        rng = np.random.default_rng(23)
        v, t = rng.normal(size=(12, 6)), rng.normal(size=(12, 6))
        out = interaction_audit(
            lambda a, b: 2 * a + 3 * b + (a * b).sum(1, keepdims=True), v, t, derangement(list(range(12)), 23)
        )
        stats = interaction_summary(out)
        self.assertGreater(stats["mean_absolute_cross_difference"], 0.1)
        self.assertLess(stats["mean_absolute_class_discriminative_interaction"], 1e-12)
        self.assertLess(stats["mean_absolute_margin_interaction"], 1e-12)

    def test_four_way_difference_rejects_additive_pseudo_relation(self):
        rng = np.random.default_rng(11)
        v, t = rng.normal(size=(12, 6)), rng.normal(size=(12, 6))
        ix = derangement(list(range(12)), 11)
        out = interaction_audit(lambda a, b: 2 * a + 3 * b, v, t, ix)
        np.testing.assert_allclose(out["interaction"], 0, atol=1e-12)
        actual = interaction_audit(lambda a, b: a * b, v, t, ix)
        self.assertGreater(float(np.abs(actual["interaction"]).mean()), 0.1)
        self.assertTrue(np.all(ix != np.arange(12)))
        with self.assertRaises(ValueError):
            derangement([1, 1], 11)
        with self.assertRaises(ValueError):
            cross_difference(np.zeros((2, 5)), np.zeros((2, 5)), np.zeros((2, 5)), np.zeros((2, 5)))

    def test_context_keeps_unicode_negation_and_names_and_scores_jointly(self):
        title = "Nguyễn không rời Hà Nội"
        prompts = contextual_prompts([title], [f"Style {i}: {{title}}" for i in range(6)])
        self.assertTrue(all(title in p for p in prompts))
        images = np.eye(6, dtype=np.float32)
        conditioned = np.tile(images, (6, 1, 1))
        blank = np.zeros((6, 6), dtype=np.float32)
        np.testing.assert_array_equal(conditioned_scores(images, conditioned, blank), images)
        with self.assertRaises(ValueError):
            contextual_prompts([title], ["No title here"] * 6)
