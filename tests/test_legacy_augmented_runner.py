import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import group_anchors
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.common import read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.graph_reference import fit_graph, predict_graph
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import paired_space
from tools.try_legacy_augmented import execute


class LegacyAugmentedRunnerTests(unittest.TestCase):
    def test_complete_runner_prepare_replay_and_evaluation_label_independence(self):
        rng = np.random.default_rng(114)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            train = dict(
                ids=[f"train{i}" for i in range(36)],
                group_ids=[f"tg{i}" for i in range(36)],
                labels=np.arange(36) % 6,
                v=unit(rng.normal(size=(36, 8))),
                t=unit(rng.normal(size=(36, 8))),
                cohort="synthetic-cohort",
                backbone="synthetic-backbone",
                fingerprint="synthetic-train",
            )
            dev = dict(
                ids=[f"dev{i}" for i in range(12)],
                group_ids=[f"dg{i}" for i in range(12)],
                labels=np.arange(12) % 6,
                v=unit(rng.normal(size=(12, 8))),
                t=unit(rng.normal(size=(12, 8))),
                cohort=train["cohort"],
                backbone=train["backbone"],
                fingerprint="synthetic-dev",
            )
            encoder = dict(
                checkpoint_sha256="FAKE",
                tokenizer_files={"FAKE": "FAKE"},
                model_config_sha256="FAKE",
                context_length=77,
                dtype="torch.float32",
            )
            cfg = read_json(Path(__file__).parents[1] / "configs/fakeddit_v3/legacy_augmented_v1.json")
            cfg.update(
                support_seeds=[11],
                quota=2,
                grouping_seeds=[0, 1],
                stata=dict(batch_size=7, max_iter=1, neighbors=3, correction_weight=0.25),
                graph=dict(k=2, gamma=5.0, alpha=0.3),
                reference_config=str(root / "ref.json"),
            )
            study = root / "study"
            for split in ["train", "dev"]:
                (study / (split + "_cache")).mkdir(parents=True)
                write_json(study / (split + "_cache") / "metadata.json", dict(identity=dict(encoder=encoder)))
            write_json(study / "bank.json", {})
            write_json(root / "ref.json", dict(seeds=[11], study=str(study), dataset="SYNTHETIC"))
            for key in ["prepared", "prompt_source", "baseline", "graph_baseline"]:
                path = root / key
                path.mkdir()
                cfg[key] = str(path)
            support = {
                "2way": {"11": ["train0", "train6", "train1", "train7"]},
                "6way": {"11": train["ids"][:12]},
            }
            write_json(
                root / "prepared" / "plan.json",
                dict(dev_ids=dev["ids"], cohort=dev["cohort"], support=support),
            )
            seal_files(root / "prepared")
            prompts, texts, vectors = [], [], []
            for task in ["2way", "6way"]:
                count = 2 if task == "2way" else 6
                for family, seed in [("dclip", None)] + [("waffle", i) for i in range(7)]:
                    bank = {}
                    for c in range(count):
                        text = f"{task}_{family}_{seed}_{c}"
                        bank[str(c)] = [text]
                        texts.append(text)
                        vectors.append(rng.normal(size=8))
                    prompts.append(dict(task=task, method=family, seed=seed, labels=list(bank), prompts=bank))
            write_json(
                root / "prompt_source" / "plan.json",
                dict(trials=prompts, texts=texts, cohort=dev["cohort"], test_enabled=False),
            )
            write_json(root / "prompt_source" / "encoder.json", encoder)
            np.savez_compressed(root / "prompt_source" / "text_features.npz", vectors=unit(vectors))
            seal_files(root / "prompt_source")
            proto = {
                name: np.repeat(unit(rng.normal(size=(6, 8)))[:, None, :], 3, axis=1)
                for name in ["image", "title"]
            }
            current = [unit(proto[name].mean(1)) for name in ["image", "title"]]
            base, graph = {}, {}
            for task in cfg["tasks"]:
                ai, at = current if task == "6way" else map(group_anchors, current)
                x, a = paired_space(train["v"], train["t"], ai, at)
                q, _ = paired_space(dev["v"], dev["t"], ai, at)
                base[f"zero_{task}_center"] = np.asarray(q, float) @ np.asarray(a, float).T
                graph[f"meta_{task}_paired_vt"] = predict_graph(fit_graph(x, a, **cfg["graph"]), q)
                ids = support[task]["11"]
                ix = [train["ids"].index(k) for k in ids]
                y = train["labels"][ix] if task == "6way" else (train["labels"][ix] > 0).astype(int)
                head = fit_semantic_covariance(train["v"][ix], train["t"][ix], y, cfg["C"][task], ai, at)
                base[f"few_{task}_center_11"] = predict_affine(
                    head, probe_features(dev["v"], dev["t"], "vtr_raw")
                )
            for key, values in [("baseline", base), ("graph_baseline", graph)]:
                np.savez_compressed(root / key / "scores.npz", **values)
                write_json(root / key / "truth.json", dict(ids=dev["ids"]))
                seal_files(root / key)
            write_json(root / "config.json", cfg)
            with (
                patch(
                    "tools.try_legacy_augmented.feature_block",
                    side_effect=lambda _d, _p, s, **_k: train if s == "train" else dev,
                ),
                patch("tools.try_legacy_augmented.load_prototypes", return_value=proto),
            ):
                with patch(
                    "tools.try_legacy_augmented.fit_semantic_covariance",
                    side_effect=AssertionError("prepare must not fit"),
                ):
                    execute(root / "config.json", root / "prepared_only", prepare_only=True)
                self.assertEqual(read_json(root / "prepared_only" / "status.json")["heads_fitted"], 0)
                execute(root / "config.json", root / "first")
                dev["labels"] = (dev["labels"] + 1) % 6
                execute(root / "config.json", root / "changed_labels")
            verify_files(root / "first")
            self.assertEqual(read_json(root / "first" / "status.json")["heads_fitted"], 32)
            with (
                np.load(root / "first" / "scores.npz", allow_pickle=False) as one,
                np.load(root / "changed_labels" / "scores.npz", allow_pickle=False) as two,
            ):
                self.assertEqual(one.files, two.files)
                for key in one.files:
                    np.testing.assert_array_equal(one[key], two[key])
