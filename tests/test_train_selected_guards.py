import unittest

import numpy as np

from tools.run_train_selected import validate_support


class TrainSelectionGuards(unittest.TestCase):
    def block(self):
        ids = [str(i) for i in range(384)]
        return dict(ids=ids, group_ids=ids.copy(), labels=np.repeat(np.arange(6), 64), split="train")

    def test_rejects_duplicate_ids_even_when_class_quota_is_unchanged(self):
        tr = self.block()
        ids = tr["ids"].copy()
        ids[0] = ids[1]
        with self.assertRaises(ValueError):
            validate_support(tr, {str(s): ids for s in [11, 23, 37, 53, 71]})

    def test_rejects_same_group_under_two_different_ids(self):
        tr = self.block()
        tr["group_ids"][0] = tr["group_ids"][1]
        with self.assertRaises(ValueError):
            validate_support(tr, {str(s): tr["ids"] for s in [11, 23, 37, 53, 71]})

    def test_only_five_seeds_official_train_and_full_six_source_quota(self):
        tr = self.block()
        support = {str(s): tr["ids"] for s in [11, 23, 37, 53, 71]}
        validate_support(tr, support)
        with self.assertRaises(ValueError):
            validate_support(tr, {"11": tr["ids"]})
        tr["split"] = "dev"
        with self.assertRaises(ValueError):
            validate_support(tr, support)
