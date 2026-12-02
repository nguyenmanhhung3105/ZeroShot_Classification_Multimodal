import unittest

import numpy as np

from fakeddit_v3.encoding import unit
from fakeddit_v3.pair_structure import projected_pair_scores


class ProjectedRelationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.v, self.t = [unit(rng.normal(size=(12, 8))) for _ in range(2)]
        self.ai, self.at = [unit(rng.normal(size=(6, 8))) for _ in range(2)]

    def test_analytic_projection_matches_explicit_vectors_and_branches(self):
        result = projected_pair_scores(self.v, self.t, self.ai, self.at)
        expected = []
        v, t, ai, at = [a.astype(float) for a in [self.v, self.t, self.ai, self.at]]
        g = np.sum(v * t, axis=1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(t, axis=1))
        for a, b in zip(ai, at, strict=True):
            vv = v - (v @ a)[:, None] * a / (a @ a)
            tt = t - (t @ b)[:, None] * b / (b @ b)
            expected.append(
                np.sum(vv * tt, axis=1) / (np.linalg.norm(vv, axis=1) * np.linalg.norm(tt, axis=1)) - g
            )
        np.testing.assert_allclose(result["relation"], np.stack(expected, axis=1), atol=1e-10)
        np.testing.assert_allclose(result["contributions"].sum(1), result["scores"])

    def test_shared_shift_and_zero_weight_cannot_change_prediction(self):
        original = projected_pair_scores(self.v, self.t, self.ai, self.at, relation_weight=0)["scores"]
        shifted = projected_pair_scores(self.v, self.t, self.ai, self.at, mode="shared_cosine_control")[
            "scores"
        ]
        np.testing.assert_array_equal(original.argmax(1), shifted.argmax(1))
        expected = (
            0.75 * self.v.astype(float) @ self.ai.astype(float).T
            + 0.25 * self.t.astype(float) @ self.at.astype(float).T
        )
        np.testing.assert_allclose(original, expected, atol=1e-12)
        with self.assertRaises(TypeError):
            projected_pair_scores(self.v, self.t, self.ai, self.at, labels=np.zeros(12))

    def test_true_pair_interaction_is_not_shared_class_offset(self):
        def f(v, t):
            return projected_pair_scores(v, t, self.ai, self.at)["scores"]

        p = np.roll(np.arange(12), 1)
        delta = f(self.v, self.t) - f(self.v, self.t[p]) - f(self.v[p], self.t) + f(self.v[p], self.t[p])
        self.assertGreater(np.max(np.abs(delta - delta.mean(1, keepdims=True))), 1e-4)
        rng = np.random.default_rng(23)
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        np.testing.assert_allclose(
            f(self.v, self.t),
            projected_pair_scores(self.v @ q, self.t @ q, self.ai @ q, self.at @ q)["scores"],
            atol=1e-10,
        )

    def test_degenerate_projection_is_explicit_and_batch_invariant(self):
        result = projected_pair_scores(self.ai[:1], self.at[:1], self.ai, self.at)
        self.assertFalse(result["valid"][0, 0])
        self.assertEqual(result["relation"][0, 0], 0.0)
        self.assertTrue(np.isfinite(result["scores"]).all())
        full = projected_pair_scores(self.v, self.t, self.ai[:2], self.at[:2])["scores"]
        single = np.concatenate(
            [
                projected_pair_scores(v[None], t[None], self.ai[:2], self.at[:2])["scores"]
                for v, t in zip(self.v, self.t, strict=True)
            ]
        )
        np.testing.assert_allclose(full, single, atol=1e-12)
        with self.assertRaises(ValueError):
            projected_pair_scores(self.v * 2, self.t, self.ai, self.at)


class ProjectedRelationRunnerTests(unittest.TestCase):
    def test_label_blind_end_to_end_replay_and_overwrite_guard(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fakeddit_v3.binary import group_anchors
        from fakeddit_v3.common import seal_files, write_json
        from tools.try_projected_relation import execute, review

        rng = np.random.default_rng(53)
        dev = dict(
            v=unit(rng.normal(size=(12, 8))),
            t=unit(rng.normal(size=(12, 8))),
            labels=np.tile(np.arange(6), 2),
            ids=[f"d{i}" for i in range(12)],
            group_ids=[f"g{i}" for i in range(12)],
            cohort="cohort",
            fingerprint="dev",
        )
        encoder = {
            k: "fake"
            for k in [
                "checkpoint_sha256",
                "tokenizer_files",
                "model_config_sha256",
                "context_length",
                "dtype",
            ]
        }
        proto = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        proto["metadata"] = dict(identity=dict(encoder=encoder))
        a, b = [unit(proto[k].mean(1)) for k in ["image", "title"]]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study, baseline = root / "study", root / "baseline"
            (study / "dev_cache").mkdir(parents=True)
            baseline.mkdir()
            write_json(study / "dev_cache" / "metadata.json", dict(identity=dict(encoder=encoder)))
            write_json(study / "bank.json", {})
            write_json(baseline / "truth.json", dict(ids=dev["ids"]))
            scores = {}
            for task in ["2way", "6way"]:
                ai, at = (a, b) if task == "6way" else tuple(map(group_anchors, (a, b)))
                scores[f"zero_{task}_center"] = projected_pair_scores(
                    dev["v"], dev["t"], ai, at, relation_weight=0
                )["scores"]
            np.savez_compressed(baseline / "scores.npz", **scores)
            seal_files(baseline)
            write_json(
                root / "reference.json", dict(study=str(study), dataset="fake", cohort="cohort", seeds=[11])
            )
            cfg = root / "config.json"
            write_json(
                cfg,
                dict(
                    reference_config=str(root / "reference.json"),
                    baseline=str(baseline),
                    tasks=["2way", "6way"],
                    relation_weights=[0.1],
                    image_weight=0.75,
                    modes=["class_conditioned", "shared_cosine_control", "permuted_classes_control"],
                    permutation_seeds=[11],
                    promotion=dict(
                        minimum_macro_f1_gain=0.01, maximum_recall_drop=0.03, required_shuffle_wins=1
                    ),
                    test_enabled=False,
                ),
            )
            with (
                patch("tools.try_projected_relation.feature_block", return_value=dev) as read,
                patch("tools.try_projected_relation.load_prototypes", return_value=proto),
            ):
                execute(cfg, root / "a")
                audit = review(root / "a")
                self.assertEqual(audit["replayed_runs"], 10)
                self.assertEqual(audit["interaction_replays"], 6)
                dev["labels"] = (dev["labels"] + 1) % 6
                execute(cfg, root / "b")
                with self.assertRaises(FileExistsError):
                    execute(cfg, root / "a")
                self.assertTrue(all(call.args[2] == "dev" for call in read.call_args_list))
            for filename in ["scores.npz", "contributions.npz", "interactions.npz", "validity.npz"]:
                with (
                    np.load(root / "a" / filename, allow_pickle=False) as a,
                    np.load(root / "b" / filename, allow_pickle=False) as b,
                ):
                    self.assertEqual(a.files, b.files)
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
