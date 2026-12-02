import unittest

import numpy as np
import torch

from fakeddit_v3.adapter_cosine import AdapterClassifier, fit_adapter, restore_adapter
from fakeddit_v3.encoding import unit


class AdapterCosineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(11)
        self.v, self.t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        self.ai, self.at = [unit(rng.normal(size=(2, 8))) for _ in range(2)]

    def test_replay_contributions_batch_independence_and_label_blind_prediction(self):
        for mode in AdapterClassifier.MODES:
            m, audit = fit_adapter(
                self.v,
                self.t,
                np.tile([0, 1], 12),
                self.ai,
                self.at,
                11,
                mode=mode,
                rank=2,
                epochs=4,
                lr=0.01,
                weight_decay=0.01,
                scale=10,
            )
            state = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
            q = restore_adapter(audit["spec"], state)
            pred = q.predict(self.v, self.t)
            np.testing.assert_array_equal(pred["logits"], m.predict(self.v, self.t)["logits"])
            np.testing.assert_allclose(pred["contributions"].sum(1), pred["logits"], atol=1e-6)
            np.testing.assert_allclose(
                q.predict(self.v[:1], self.t[:1])["logits"], pred["logits"][:1], atol=2e-6
            )
            self.assertTrue(np.isfinite(pred["logits"]).all())
            self.assertGreater(audit["trainable_parameters"], 0)
            with self.assertRaises(TypeError):
                q.predict(self.v, self.t, labels=np.zeros(24))

    def test_control_is_additive_but_product_has_interaction(self):
        for mode in ["additive_cosine", "product_cosine"]:
            torch.manual_seed(71)
            m = AdapterClassifier(8, 2, 2, mode, 10).eval()
            a, b = self.v[:1], self.v[1:2]
            c, d = self.t[:1], self.t[1:2]

            def z(x, y, model=m):
                return model.predict(x, y)["logits"]

            interaction = z(a, c) - z(a, d) - z(b, c) + z(b, d)
            if mode == "additive_cosine":
                np.testing.assert_allclose(interaction, 0, atol=2e-6)
            else:
                self.assertGreater(float(np.abs(interaction).max()), 1e-3)

    def test_deterministic_fit_identity_initialization_and_bad_input(self):
        m = AdapterClassifier(8, 2, 2, "product_cosine", 10)
        a = torch.tensor(self.v, dtype=torch.float32)
        np.testing.assert_allclose(m.adapt(a, m.image_adapter).detach(), self.v, atol=1e-6)
        args = (self.v, self.t, np.tile([0, 1], 12), self.ai, self.at, 11)
        kw = dict(mode="product_cosine", rank=2, epochs=3, lr=0.01, weight_decay=0.01, scale=10)
        x, _ = fit_adapter(*args, **kw)
        y, _ = fit_adapter(*args, **kw)
        np.testing.assert_array_equal(
            x.predict(self.v, self.t)["logits"], y.predict(self.v, self.t)["logits"]
        )
        with self.assertRaises(ValueError):
            fit_adapter(self.v * 2, *args[1:], **kw)
        with self.assertRaises(ValueError):
            AdapterClassifier(8, 2, 2, "unknown", 10)


class AdapterRunnerTests(unittest.TestCase):
    def test_eval_labels_cannot_change_fit_predictions_and_replay_overwrite(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fakeddit_v3.common import digest, read_json, seal_files, write_json
        from tools.try_adapter_cosine import execute, review

        torch.set_num_threads(1)
        rng = np.random.default_rng(53)

        def block(prefix):
            return dict(
                v=unit(rng.normal(size=(12, 8))),
                t=unit(rng.normal(size=(12, 8))),
                ids=[f"{prefix}{i}" for i in range(12)],
                group_ids=[f"{prefix}{i}" for i in range(12)],
                labels=np.tile(np.arange(6), 2),
                cohort="cohort",
                fingerprint=prefix,
                backbone=digest({"name": "fake"}),
            )

        train, dev = block("train"), block("dev")
        proto = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        proto["metadata"] = dict(identity=dict(encoder={"name": "fake"}), fingerprint="proto")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, study = root / "source", root / "study"
            (source / "base").mkdir(parents=True)
            study.mkdir()
            write_json(study / "bank.json", {})
            support = {"2way": {"11": [train["ids"][i] for i in [0, 6, 1, 7]]}, "6way": {"11": train["ids"]}}
            write_json(
                source / "plan.json",
                dict(train_fingerprint="train", dev_fingerprint="dev", dev_ids=dev["ids"], support=support),
            )
            baseline = {}
            for task, c in [("2way", 2), ("6way", 6)]:
                np.savez_compressed(
                    source / "base" / f"{task}_11.npz",
                    weight=np.zeros((c, 33)),
                    bias=np.zeros(c),
                    classes=np.arange(c),
                )
                baseline[f"baseline_{task}_11"] = np.zeros((12, c))
            np.savez_compressed(source / "scores.npz", **baseline)
            seal_files(source)
            write_json(
                root / "ref.json",
                dict(study=str(study), dataset="fake", cohort="cohort", quota=2, seeds=[11]),
            )
            config = dict(
                reference_config=str(root / "ref.json"),
                base_source=str(source),
                tasks=["2way", "6way"],
                seeds=[11],
                quota=2,
                modes=sorted(AdapterClassifier.MODES),
                rank=2,
                epochs=2,
                lr=0.01,
                weight_decay=[0.01],
                scale=10,
                maximum_parameters=10000,
                bootstrap_repeats=2,
                test_enabled=False,
                promotion=dict(minimum_mean_gain=0.01, required_seed_wins=1, maximum_recall_drop=0.03),
            )
            write_json(root / "config.json", config)

            def load(dataset, cache, split, **kwargs):
                self.assertIn(split, ["train", "dev"])
                if split == "dev":
                    self.assertEqual(kwargs["role"], "dev_model")
                return train if split == "train" else dev

            with (
                patch("tools.try_adapter_cosine.feature_block", side_effect=load),
                patch("tools.try_adapter_cosine.load_prototypes", return_value=proto),
            ):
                execute(root / "config.json", root / "a")
                self.assertEqual(review(root / "a")["head_replays"], 8)
                with self.assertRaises(FileExistsError):
                    execute(root / "config.json", root / "a")
                dev["labels"] = (dev["labels"] + 1) % 6
                execute(root / "config.json", root / "b")
                for filename in ["scores.npz", "branches.npz", "swapped_scores.npz"]:
                    with np.load(root / "a" / filename) as a, np.load(root / "b" / filename) as b:
                        for key in a.files:
                            np.testing.assert_array_equal(a[key], b[key])
                self.assertNotEqual(
                    read_json(root / "a" / "truth.json"), read_json(root / "b" / "truth.json")
                )
                proto["metadata"]["identity"]["encoder"] = {"name": "wrong"}
                with self.assertRaises(ValueError):
                    execute(root / "config.json", root / "wrong_encoder")
                config["test_enabled"] = True
                write_json(root / "config.json", config)
                with self.assertRaises(ValueError):
                    execute(root / "config.json", root / "c")
