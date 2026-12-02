import unittest

import numpy as np
import torch

from fakeddit_v3.encoding import unit
from fakeddit_v3.learned_relation import residual_state
from fakeddit_v3.pair_auxiliary import descriptor_interaction, fit_auxiliary, restore_auxiliary


class PairAuxiliaryTests(unittest.TestCase):
    def test_support_pair_targets_never_become_classification_labels_and_replay(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(11)
        v, t = [unit(rng.normal(size=(12, 8))) for _ in range(2)]
        y = np.tile(np.arange(2), 6)
        teacher = np.zeros((12, 2))
        groups = [str(i // 2) for i in range(12)]
        counts = []
        for mode in ["none", "source_pair", "random_target_control"]:
            m, audit = fit_auxiliary(
                v, t, y, teacher, groups, 11, mode=mode, regularization=0.1, rank=3, epochs=4
            )
            counts.append(sum(p.numel() for p in m.parameters()))
            for p in audit["permutations"]:
                self.assertTrue(all(groups[i] != groups[j] for i, j in enumerate(p)))
            self.assertEqual(sum(audit["pair_targets"]), 12)
            q = restore_auxiliary(dict(dim=8, classes=2, rank=3), residual_state(m))
            np.testing.assert_array_equal(q.predict(v, t), m.predict(v, t))
            np.testing.assert_allclose(q.predict(v[:1], t[:1]), q.predict(v, t)[:1], atol=1e-6)
            with self.assertRaises(TypeError):
                q.predict(v, t, labels=y)
        self.assertEqual(len(set(counts)), 1)

    def test_no_descriptor_variation_has_zero_interaction(self):
        rng = np.random.default_rng(23)
        v, t = [unit(rng.normal(size=(8, 4))) for _ in range(2)]
        ai, at = [unit(rng.normal(size=(6, 4)))[:, None, :].repeat(3, axis=1) for _ in range(2)]
        for task in ["2way", "6way"]:
            # Binary pooling also mixes the Fake classes, so remove that variation too.
            x, z = ai.copy(), at.copy()
            if task == "2way":
                x[1:] = x[1]
                z[1:] = z[1]
            delta = descriptor_interaction(v, t, x, z, task=task)
            np.testing.assert_allclose(delta, 0, atol=1e-7)
        at[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            descriptor_interaction(v, t, ai, at, task="6way")

    def test_auxiliary_training_is_deterministic(self):
        rng = np.random.default_rng(37)
        v, t = [unit(rng.normal(size=(12, 4))) for _ in range(2)]
        args = (v, t, np.tile(np.arange(6), 2), np.zeros((12, 6)), list(map(str, range(12))), 23)
        a, _ = fit_auxiliary(*args, mode="source_pair", regularization=0.1, rank=2, epochs=3)
        b, _ = fit_auxiliary(*args, mode="source_pair", regularization=0.1, rank=2, epochs=3)
        np.testing.assert_array_equal(a.predict(v, t), b.predict(v, t))


class PairAuxiliaryRunnerTests(unittest.TestCase):
    def test_changing_dev_labels_does_not_change_any_logits(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fakeddit_v3.common import seal_files, write_json
        from tools.try_pair_auxiliary import execute

        torch.set_num_threads(1)
        rng = np.random.default_rng(71)
        train = dict(
            v=unit(rng.normal(size=(12, 4))),
            t=unit(rng.normal(size=(12, 4))),
            labels=np.tile(np.arange(6), 2),
            ids=[f"t{i}" for i in range(12)],
            group_ids=[f"t{i}" for i in range(12)],
            cohort="cohort",
            fingerprint="train",
            backbone="fake",
        )
        dev = dict(
            v=unit(rng.normal(size=(12, 4))),
            t=unit(rng.normal(size=(12, 4))),
            labels=np.tile(np.arange(6), 2),
            ids=[f"d{i}" for i in range(12)],
            group_ids=[f"d{i}" for i in range(12)],
            cohort="cohort",
            fingerprint="dev",
            backbone="fake",
        )
        proto = {k: unit(rng.normal(size=(18, 4))).reshape(6, 3, 4) for k in ["image", "title"]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            study, source = root / "study", root / "source"
            study.mkdir()
            (source / "base").mkdir(parents=True)
            write_json(study / "bank.json", {})
            supports = {task: {"11": train["ids"]} for task in ["2way", "6way"]}
            write_json(
                source / "plan.json",
                dict(train_fingerprint="train", dev_fingerprint="dev", dev_ids=dev["ids"], support=supports),
            )
            training, scores = {}, {}
            for task, classes in [("2way", 2), ("6way", 6)]:
                name = f"{task}_11"
                base = dict(
                    weight=np.zeros((classes, 17)), bias=np.zeros(classes), classes=np.arange(classes)
                )
                np.savez_compressed(source / "base" / f"{name}.npz", **base)
                training[name] = dict(
                    ids=train["ids"], folds=[0, 1] * 6, oof_logits=np.zeros((12, classes)).tolist()
                )
                scores[f"baseline_{name}"] = np.zeros((12, classes))
            np.savez_compressed(source / "scores.npz", **scores)
            write_json(source / "support_training.json", training)
            seal_files(source)
            ref = root / "ref.json"
            write_json(ref, dict(study=str(study), dataset="fake", cohort="cohort", seeds=[11]))
            cfg = root / "config.json"
            write_json(
                cfg,
                dict(
                    reference_config=str(ref),
                    base_source=str(source),
                    seeds=[11],
                    tasks=["2way", "6way"],
                    few_modes=["none", "source_pair", "random_target_control"],
                    rank=2,
                    epochs=2,
                    lr=0.01,
                    regularization=[0.1],
                    auxiliary_weight=0.25,
                    zero_beta=30,
                    zero_correction_weight=0.25,
                    maximum_parameters=20000,
                    test_enabled=False,
                ),
            )

            def block(dataset, cache, split, **kwargs):
                return train if split == "train" else dev

            with (
                patch("tools.try_pair_auxiliary.feature_block", side_effect=block),
                patch("tools.try_pair_auxiliary.load_prototypes", return_value=proto),
            ):
                execute(cfg, root / "a")
                dev["labels"] = (dev["labels"] + 1) % 6
                execute(cfg, root / "b")
                with self.assertRaises(FileExistsError):
                    execute(cfg, root / "a")
            for filename in ["scores.npz", "swapped_scores.npz", "branches.npz"]:
                with (
                    np.load(root / "a" / filename, allow_pickle=False) as a,
                    np.load(root / "b" / filename, allow_pickle=False) as b,
                ):
                    self.assertEqual(a.files, b.files)
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
