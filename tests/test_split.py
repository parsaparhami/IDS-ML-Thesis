"""Synthetic tests for train/validation/test splitting."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from split import audit_overlap, group_split, random_stratified_split


class TestSplits(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.repeat([0, 1, 2], 1000), 1)
        self.groups = np.repeat(np.arange(1000), 3)

    def test_group_split_has_zero_overlap(self):
        split = group_split(self.y, self.groups, seed=17)
        self.assertEqual(audit_overlap(self.groups, split), {
            "train_test": 0, "train_val": 0, "val_test": 0
        })

    def test_random_split_can_overlap_groups(self):
        split = random_stratified_split(self.y, seed=17, groups=self.groups)
        self.assertGreater(sum(audit_overlap(self.groups, split).values()), 0)

    def test_splits_are_disjoint_and_cover_all_rows(self):
        for split in (group_split(self.y, self.groups, 17),
                      random_stratified_split(self.y, 17, self.groups)):
            combined = np.concatenate(list(split.values()))
            self.assertEqual(len(combined), len(self.y))
            self.assertEqual(set(combined), set(range(len(self.y))))
            self.assertEqual(len(np.unique(combined)), len(self.y))
            for indices in split.values():
                self.assertEqual(indices.dtype.kind, "i")

    def test_same_seed_is_repeatable(self):
        for splitter in (group_split, lambda y, g, seed: random_stratified_split(y, seed, g)):
            first = splitter(self.y, self.groups, 42)
            second = splitter(self.y, self.groups, 42)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])

    def test_audit_overlap_hand_example(self):
        groups = np.array(["a", "b", "b", "c", "a", "d"])
        split = {"train": np.array([0, 1]), "val": np.array([2, 3]), "test": np.array([4, 5])}
        self.assertEqual(audit_overlap(groups, split), {
            "train_test": 1, "train_val": 1, "val_test": 0
        })

    def test_bad_lengths_raise(self):
        with self.assertRaises(ValueError):
            random_stratified_split(self.y, 1, self.groups[:-1])
        with self.assertRaises(ValueError):
            group_split(self.y, self.groups[:-1], 1)

    def test_non_1d_inputs_raise(self):
        with self.assertRaises(ValueError):
            random_stratified_split(self.y.reshape(-1, 1), 1)
        with self.assertRaises(ValueError):
            group_split(self.y, self.groups.reshape(-1, 1), 1)


if __name__ == "__main__":
    unittest.main()
