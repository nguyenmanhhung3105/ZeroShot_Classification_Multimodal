import unittest

import numpy as np

from tools.diagnose_bottleneck import error_partition, execute, finish_review, paired_comparison


class BottleneckTests(unittest.TestCase):
    def test_paired_seed_bootstrap_identity_sign_and_groups(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        a = np.eye(2)[y][None].repeat(2, axis=0)
        b = np.eye(2)[1 - y][None].repeat(2, axis=0)
        groups = ["a", "a", "b", "b", "c", "c"]
        result = paired_comparison(y, a, b, groups, repeats=8)
        self.assertEqual(result["mean_gain"], -1)
        self.assertEqual(result["paired_group_bootstrap_ci95"], [-1, -1])
        self.assertEqual(result["paired_error_counts"][0]["meta_right_openai_wrong"], 6)
        self.assertEqual(paired_comparison(y, a, a, groups, 8)["paired_group_bootstrap_ci95"], [0, 0])
        with self.assertRaises(ValueError):
            paired_comparison(y, a, b[:, :3], groups)

    def test_hard_errors_and_oracle_coverage_are_distinct(self):
        y = np.array([0, 1, 0])
        a = np.array([[1, 1, 1], [1, 1, 1]])
        b = np.array([[1, 0, 0], [1, 1, 0]])
        all_a = np.r_[a, [[0, 1, 1]]]
        masks = error_partition(y, a, b, all_a, b)
        np.testing.assert_array_equal(masks["primary_both_always_wrong"], [True, False, False])
        np.testing.assert_array_equal(masks["all_fixed_heads_wrong"], [False, False, False])
        np.testing.assert_array_equal(
            masks["meta_primary_hard_recovered_by_other_meta_head"], [True, False, False]
        )

    def test_artifact_identity_blinded_packet_unblind_and_overwrite(self):
        import tempfile
        from pathlib import Path

        from fakeddit_v3.binary import binary_metrics
        from fakeddit_v3.common import file_hash, read_json, seal_files, write_json
        from fakeddit_v3.evaluation import metrics

        seeds = [11, 23, 37, 53, 71]
        y = np.tile(np.arange(6), 2)
        ids = [f"d{i}" for i in range(12)]
        support = {task: {str(seed): ["support"] for seed in seeds} for task in ["2way", "6way"]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, groups, prepared = [root / n for n in ["source", "groups", "prepared"]]
            for p in [source, groups, prepared]:
                p.mkdir()
            plan = dict(
                dev_ids=ids,
                cohort="synthetic",
                dev_fingerprint="fp",
                test_opened=False,
                support=support,
                config=dict(seeds=seeds),
            )
            write_json(source / "plan.json", plan)
            write_json(source / "truth.json", dict(ids=ids, dev_labels=y.tolist()))
            write_json(groups / "plan.json", dict(**plan, dev_groups=ids))
            write_json(prepared / "plan.json", plan)
            write_json(
                prepared / "inputs.json",
                [
                    dict(
                        id=i,
                        text="a valid synthetic title here",
                        image=str(root / f"{i}.jpg"),
                        image_sha256="fake",
                    )
                    for i in ids
                ],
            )
            scores, rows = {}, []
            for task in ["2way", "6way"]:
                labels = y if task == "6way" else (y > 0).astype(int)
                c = 100 if task == "6way" else 1
                fn = metrics if task == "6way" else binary_metrics
                for backbone in ["metaclip2", "openai_clip_l14"]:
                    for mode in ["weighted_vt", "vt_raw", "vtr_raw", "semantic_covariance"]:
                        for seed in [None] if mode == "weighted_vt" else seeds:
                            key = (
                                f"{backbone}_zero_{task}_{mode}"
                                if seed is None
                                else f"{backbone}_few_{task}_{mode}_C{c}_seed{seed}"
                            )
                            scores[key] = np.eye(6 if task == "6way" else 2)[labels]
                            row = dict(
                                key=key,
                                task=task,
                                regime="zero_shot" if seed is None else "few_shot",
                                metrics=fn(labels, labels),
                            )
                            if seed is not None:
                                row.update(seed=seed, support_ids=["support"])
                            rows.append(row)
            np.savez_compressed(source / "scores.npz", **scores)
            write_json(source / "runs.json", rows)
            for p in [source, groups, prepared]:
                seal_files(p)
            dest = root / "diagnosis"
            result = execute(source, groups, prepared, dest, repeats=2)
            self.assertEqual(result["metric_replays"], 64)
            packet = read_json(dest / "review_packet.json")["samples"]
            self.assertEqual(len(packet), 12)
            self.assertTrue(all(set(r) == {"code", "title", "image", "image_sha256"} for r in packet))
            with self.assertRaises(FileExistsError):
                execute(source, groups, prepared, dest, repeats=2)
            observations = root / "observations"
            observations.mkdir()
            notes = dict(
                independent_human_ground_truth=False,
                classification_accuracy_not_claimed=True,
                source_packet_sha256=file_hash(dest / "review_packet.json"),
                notes=[dict(code=r["code"], observation="Synthetic uncertain assessment") for r in packet],
            )
            write_json(observations / "observations.json", notes)
            seal_files(observations)
            self.assertEqual(finish_review(dest, observations, root / "joined")["label_changes"], 0)
            notes["source_packet_sha256"] = "wrong"
            write_json(observations / "observations.json", notes)
            seal_files(observations)
            with self.assertRaises(ValueError):
                finish_review(dest, observations, root / "wrong")
            bad = read_json(groups / "plan.json")
            bad["dev_ids"] = list(reversed(ids))
            write_json(groups / "plan.json", bad)
            seal_files(groups)
            with self.assertRaises(ValueError):
                execute(source, groups, prepared, root / "bad", repeats=2)
