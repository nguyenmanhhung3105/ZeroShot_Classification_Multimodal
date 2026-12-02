import tempfile
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.common import SEEDS, digest, read_json, verify_files
from fakeddit_v3.encoding import SyntheticEncoder, unit
from fakeddit_v3.zeroshot import build_prototypes, load_prototypes, predict, run_comparison, validate_bank


class ZeroShotTests(unittest.TestCase):
    def test_normalized_prototypes_do_not_use_relation_or_labels(self):
        with tempfile.TemporaryDirectory() as d:
            proto = build_prototypes(SyntheticEncoder(), self.bank(), Path(d) / "p")
            rng = np.random.default_rng(17)
            v, t = unit(rng.normal(size=(8, 8))), unit(rng.normal(size=(8, 8)))
            expected = (v @ unit(proto["image"].mean(1)).T + t @ unit(proto["title"].mean(1)).T) / 2
            out = predict(v, t, proto, "prototype_vt")
            np.testing.assert_allclose(out["scores"], expected, atol=1e-6)
            np.testing.assert_array_equal(out["alpha"][:, 2], 0)
            np.testing.assert_allclose(out["scores"], out["contributions"].sum(1))
            image = predict(v, t, proto, "prototype_image")
            np.testing.assert_array_equal(
                image["scores"], predict(v, t[::-1], proto, "prototype_image")["scores"]
            )
            # A held-out prediction must not depend on the surrounding query batch.
            np.testing.assert_allclose(
                out["scores"][:1], predict(v[:1], t[:1], proto, "prototype_vt")["scores"], atol=1e-6
            )

    def test_quality_revision_budget_and_cohort_fail_before_encoder(self):
        from unittest.mock import patch

        from fakeddit_v3.common import write_json
        from fakeddit_v3.study import execute_study, prepare_study, query_budget

        config_root = Path(__file__).parents[1] / "configs/fakeddit_v3"
        zero = read_json(config_root / "zeroshot_quality_v33.json")
        few = read_json(config_root / "pilot.json")
        bank = read_json(config_root / zero["bank"])
        self.assertEqual(query_budget(zero), 1497)
        for count in [True, 0, -1, "1497"]:
            with self.assertRaises(ValueError):
                query_budget({**zero, "expected_query_count": count})
        with self.assertRaises(ValueError):
            query_budget({**zero, "cohort_fingerprint": None})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare_study(zero, few, bank, root / "plan")
            self.assertEqual(read_json(root / "plan/plan.json")["expected_query_count"], 1497)
            write_json(root / "manifest.json", {"cohort_fingerprint": "wrong"})
            with patch("fakeddit_v3.study.MetaCLIPEncoder", side_effect=AssertionError("no load")):
                with self.assertRaisesRegex(ValueError, "cohort fingerprint"):
                    execute_study(root, "absent-lock", zero, few, bank)

    def test_quality_revision_exports_actual_query_count(self):
        from unittest.mock import patch

        from fakeddit_v3.common import file_hash, write_json
        from fakeddit_v3.study import execute_study

        configs = Path(__file__).parents[1] / "configs/fakeddit_v3"
        zero = read_json(configs / "zeroshot_quality_v33.json")
        zero["methods"] = ["image", "fixed_vt", "relation_only", "adaptive_vtr"]
        few = read_json(configs / "pilot.json")
        bank = read_json(configs / zero["bank"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ids = [str(i) for i in range(1497)]
            write_json(root / "validate_roles.json", dict.fromkeys(ids, "dev_model"))
            manifest = dict(
                cohort="FAKE",
                cohort_fingerprint=zero["cohort_fingerprint"],
                validate_roles=dict(
                    file="validate_roles.json", sha256=file_hash(root / "validate_roles.json")
                ),
            )
            write_json(root / "manifest.json", manifest)
            write_json(root / "lock.json", {})
            v = unit(np.tile(np.arange(8) + 1, (1497, 1)))
            block = dict(
                ids=ids,
                labels=np.arange(1497) % 6,
                v=v,
                t=v[:, ::-1].copy(),
                split="dev",
                role="dev_model",
                cohort=zero["cohort_fingerprint"],
                fingerprint="FAKE",
                backbone=digest(SyntheticEncoder.metadata),
                synthetic=False,
            )
            with (
                patch("fakeddit_v3.study.MetaCLIPEncoder", return_value=SyntheticEncoder()),
                patch("fakeddit_v3.study.read_split", return_value=([{}], [], manifest)),
                patch("fakeddit_v3.study.build_cache"),
                patch("fakeddit_v3.study.feature_block", return_value=block),
            ):
                result = execute_study(
                    root,
                    str(root / "lock.json"),
                    zero,
                    few,
                    bank,
                    results_root=root / "results",
                    artifacts_root=root / "artifacts",
                    run_id="synthetic_quality_check",
                )
            self.assertEqual(result["status"], "passed")
            for method in zero["methods"]:
                target = root / "results/zero_shot" / method / "dev_n1497/synthetic_quality_check"
                self.assertEqual(read_json(target / "summary.json")["n"], 1497)
                verify_files(target)
            self.assertFalse((root / "results/zero_shot/image/dev_n1500").exists())

    def test_relation_only_controls_exclude_image_and_title_scores(self):
        with tempfile.TemporaryDirectory() as d:
            proto = build_prototypes(SyntheticEncoder(), self.bank(), Path(d) / "p")
            rng = np.random.default_rng(83)
            v, t = unit(rng.normal(size=(7, 8))), unit(rng.normal(size=(7, 8)))
            for method in [
                "relation_only",
                "relation_abs_only",
                "relation_product_only",
                "relation_cosine_distance",
            ]:
                out = predict(v, t, proto, method)
                np.testing.assert_allclose(out["alpha"], np.tile([0, 0, 1], (7, 1)))
                np.testing.assert_allclose(out["scores"], out["branches"][:, 2])
                # rho is symmetric; image/title classifiers must not affect this control.
                np.testing.assert_allclose(out["scores"], predict(t, v, proto, method)["scores"], atol=1e-6)

    def test_cosine_distance_retains_magnitude_and_probability_fusion(self):
        a = np.tile(np.array([1.0, 0.0], dtype=np.float32), (6, 2, 1))
        angles = np.linspace(0.1, 1.5, 6)
        b = np.repeat(np.stack([np.cos(angles), np.sin(angles)], -1)[:, None, :], 2, axis=1)
        proto = dict(image=a, title=b)
        out = predict(a[:1, 0], b[3:4, 0], proto, "relation_cosine_distance")
        self.assertEqual(int(out["scores"].argmax(1)[0]), 3)
        for method in ["fixed_vt_prob", "fixed_vtr_prob"]:
            out = predict(a[:1, 0], b[3:4, 0], proto, method)
            np.testing.assert_allclose(out["scores"].sum(-1), 1, atol=1e-6)
            np.testing.assert_allclose(out["scores"], out["contributions"].sum(1))
            self.assertIn("raw_branches", out)

    def bank(self):
        return read_json(Path(__file__).parents[1] / "configs/fakeddit_v3/zeroshot_bank.json")

    def test_bank_has_equal_budget_and_no_query_examples(self):
        bank = self.bank()
        validate_bank(bank)
        self.assertEqual(len(bank["classes"]), 6)
        bank["classes"][0]["pairs"].pop()
        with self.assertRaises(ValueError):
            validate_bank(bank)

    def test_frozen_prototypes_replay_and_bank_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            bank = self.bank()
            p = build_prototypes(SyntheticEncoder(), bank, Path(d) / "p")
            q = load_prototypes(Path(d) / "p", bank)
            np.testing.assert_array_equal(p["image"], q["image"])
            bank["classes"][0]["pairs"][0]["image"] += " changed"
            with self.assertRaisesRegex(ValueError, "bank"):
                load_prototypes(Path(d) / "p", bank)

    def test_three_scores_fusion_and_label_independence(self):
        with tempfile.TemporaryDirectory() as d:
            proto = build_prototypes(SyntheticEncoder(), self.bank(), Path(d) / "p")
            rng = np.random.default_rng(3)
            v, t = unit(rng.normal(size=(6, 8))), unit(rng.normal(size=(6, 8)))
            fixed = predict(v, t, proto, "fixed_vtr")
            np.testing.assert_allclose(fixed["scores"], fixed["branches"].mean(1), atol=1e-6)
            adaptive = predict(v, t, proto, "adaptive_vtr")
            np.testing.assert_allclose(adaptive["alpha"].sum(1), 1, atol=1e-6)
            np.testing.assert_allclose(adaptive["scores"], adaptive["contributions"].sum(1), atol=1e-6)
            from fakeddit_v3.evaluation import metrics

            before = adaptive["scores"].copy()
            metrics(np.arange(6)[::-1], before.argmax(1))
            np.testing.assert_array_equal(before, predict(v, t, proto, "adaptive_vtr")["scores"])
            # Zero-vector relation ablations must not produce NaN.
            self.assertTrue(np.isfinite(predict(v, v, proto, "relation_abs")["scores"]).all())

    def test_random_and_shuffled_controls_are_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            proto = build_prototypes(SyntheticEncoder(), self.bank(), Path(d) / "p")
            v = unit(np.arange(16).reshape(2, 8) + 1)
            a = predict(v, v, proto, "shuffled_relation", seed=11)
            b = predict(v, v, proto, "shuffled_relation", seed=11)
            np.testing.assert_array_equal(a["scores"], b["scores"])
            with self.assertRaises(ValueError):
                predict(v * 2, v, proto, "fixed_vtr")

    def test_dev_runner_all_controls_and_replay_rejects_other_roles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            proto = build_prototypes(SyntheticEncoder(), self.bank(), root / "p", control_seeds=SEEDS)
            config = read_json(Path(__file__).parents[1] / "configs/fakeddit_v3/zeroshot.json")
            v = unit(np.arange(96).reshape(12, 8) + 1)
            block = dict(
                ids=[str(i) for i in range(12)],
                labels=np.arange(12) % 6,
                v=v,
                t=v[:, ::-1].copy(),
                split="dev",
                role="dev_model",
                cohort="FAKE",
                fingerprint="FAKE",
                backbone=digest(SyntheticEncoder.metadata),
                synthetic=True,
            )
            result = run_comparison(block, proto, config, root / "out")
            verify_files(root / "out")
            self.assertEqual(len(result), 11)
            self.assertEqual(len(result["random_prompt"]["runs"]), 5)
            self.assertIsNone(result["fixed_vtr"]["macro_f1_std"])
            with np.load(root / "out/fixed_vtr/fixed/scores.npz") as f:
                np.testing.assert_array_equal(
                    f["scores"], predict(v, block["t"], proto, "fixed_vtr")["scores"]
                )
            for key, value in [("split", "test"), ("role", "cal_fit"), ("backbone", "wrong")]:
                with self.assertRaises(ValueError):
                    run_comparison({**block, key: value}, proto, config, root / "bad")

    def test_study_prepare_never_loads_weights_and_export_layout(self):
        from unittest.mock import patch

        from fakeddit_v3.study import _publish, prepare_study

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config_root = Path(__file__).parents[1] / "configs/fakeddit_v3"
            with patch("fakeddit_v3.study.MetaCLIPEncoder", side_effect=AssertionError("no load")):
                prepare_study(
                    read_json(config_root / "zeroshot.json"),
                    read_json(config_root / "pilot.json"),
                    self.bank(),
                    root / "plan",
                )
            self.assertFalse(read_json(root / "plan/plan.json")["data_accessed"])
            target = root / "results/zero_shot/fixed_vtr/dev_n1500/run1"
            _publish(
                None,
                target,
                {"config.json": config_root / "zeroshot.json"},
                dict(method="fixed_vtr", n=1500, mean=0.0, std=None),
            )
            verify_files(target)
            with self.assertRaises(FileExistsError):
                _publish(None, target, {}, {})

    def test_study_orchestration_publishes_methods_and_refuses_overwrite(self):
        from unittest.mock import patch

        from fakeddit_v3.common import write_json
        from fakeddit_v3.study import execute_study

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config_root = Path(__file__).parents[1] / "configs/fakeddit_v3"
            zero, few = read_json(config_root / "zeroshot.json"), read_json(config_root / "pilot.json")
            zero["methods"] = ["fixed_vtr", "adaptive_vtr"]
            write_json(root / "lock.json", {})
            v = unit(np.tile(np.arange(8) + 1, (1500, 1)))
            block = dict(
                ids=[str(i) for i in range(1500)],
                labels=np.arange(1500) % 6,
                v=v,
                t=v[:, ::-1].copy(),
                split="dev",
                role="dev_model",
                cohort="FAKE",
                fingerprint="FAKE",
                backbone=digest(SyntheticEncoder.metadata),
                synthetic=False,
            )
            with (
                patch("fakeddit_v3.study.MetaCLIPEncoder", return_value=SyntheticEncoder()),
                patch("fakeddit_v3.study.read_split", return_value=([{}], [], {"cohort": "FAKE"})),
                patch("fakeddit_v3.study.build_cache"),
                patch("fakeddit_v3.study.feature_block", return_value=block),
            ):
                kwargs = dict(
                    results_root=root / "results", artifacts_root=root / "artifacts", run_id="test1"
                )
                result = execute_study("FAKE", str(root / "lock.json"), zero, few, self.bank(), **kwargs)
                self.assertEqual(result["status"], "passed")
                self.assertTrue((root / "results/zero_shot/fixed_vtr/dev_n1500/test1/summary.tsv").is_file())
                with self.assertRaises(FileExistsError):
                    execute_study("FAKE", str(root / "lock.json"), zero, few, self.bank(), **kwargs)
                with patch("fakeddit_v3.study.MetaCLIPEncoder", side_effect=ValueError("test failure")):
                    with self.assertRaises(ValueError):
                        execute_study(
                            "FAKE",
                            str(root / "lock.json"),
                            zero,
                            few,
                            self.bank(),
                            **{**kwargs, "run_id": "failed"},
                        )
                self.assertEqual(read_json(root / "artifacts/failed/status.json")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
