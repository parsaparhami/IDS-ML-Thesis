"""Synthetic tests for population preparation and split caching."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from splitcache import build_population, get_split
from split import audit_overlap


def sample_data(n_groups=300):
    groups = np.repeat(np.arange(n_groups), 4)
    y = pd.Series(np.tile(["BENIGN", "ATTACK", "BENIGN", "ATTACK"], n_groups))
    X = pd.DataFrame({
        "Destination Port": np.repeat(np.arange(n_groups) % 4, 4),
        "signal": np.tile([0, 1, 0, 1], n_groups),
        "other": np.repeat(np.arange(n_groups), 4),
    })
    return X, y, pd.Series(groups)


class TestSplitCache(unittest.TestCase):
    def test_port_selection_and_label_aware_dedup(self):
        X = pd.DataFrame({"Destination Port": [80, 443, 80], "f": [1, 1, 1]})
        y = pd.Series(["BENIGN", "BENIGN", "ATTACK"])
        groups = pd.Series(["a", "b", "c"])
        kept = build_population(X, y, groups, "removed", "included", None, 1)
        self.assertEqual(len(kept[1]), 3)
        self.assertEqual(kept[1].tolist(), ["BENIGN", "BENIGN", "ATTACK"])
        dropped = build_population(X, y, groups, "removed", "dropped", None, 1)
        self.assertEqual(len(dropped[1]), 2)
        self.assertNotIn("Destination Port", dropped[0].columns)

    def test_port_changes_duplicate_retention(self):
        X = pd.DataFrame({"Destination Port": [80, 443, 80], "f": [1, 1, 2]})
        y = pd.Series([0, 0, 1])
        groups = pd.Series(["a", "b", "c"])
        included = build_population(X, y, groups, "removed", "included", None, 1)
        dropped = build_population(X, y, groups, "removed", "dropped", None, 1)
        self.assertEqual(len(included[1]), 3)
        self.assertEqual(len(dropped[1]), 2)

    def test_alignment_and_seeded_subsample(self):
        X, y, groups = sample_data()
        first = build_population(X, y, groups, "removed", "included", 400, 7)
        again = build_population(X, y, groups, "removed", "included", 400, 7)
        other = build_population(X, y, groups, "removed", "included", 400, 8)
        self.assertEqual(len(first[0]), len(first[1]))
        pd.testing.assert_frame_equal(first[0], again[0])
        pd.testing.assert_series_equal(first[1], again[1])
        self.assertFalse(first[0].equals(other[0]))
        self.assertEqual(first[3]["rows_after_subsample"], 400)

    def test_cache_reuse_and_key_separation(self):
        X, y, groups = sample_data()
        population = build_population(X, y, groups, "kept", "included", None, 3)
        with tempfile.TemporaryDirectory() as directory:
            fields = {"duplicates": "kept", "port": "included", "split": "group", "seed": 3, "subsample": None}
            original = get_split(population, "group", 3, directory, fields)
            cached = get_split(population, "group", 3, directory, fields)
            for key in original:
                np.testing.assert_array_equal(original[key], cached[key])
            get_split(population, "group", 3, directory, {**fields, "port": "dropped"})
            self.assertEqual(len(list(Path(directory).glob("*.npz"))), 2)
            changed = build_population(X.assign(other=X.other + 1), y, groups, "kept", "included", None, 3)
            with self.assertRaises(ValueError):
                get_split(changed, "group", 3, directory, fields)

    def test_corrupt_and_out_of_range_indices_raise(self):
        X, y, groups = sample_data()
        population = build_population(X, y, groups, "kept", "included", None, 4)
        fields = {"duplicates": "kept", "port": "included", "split": "group", "seed": 4, "subsample": None}
        with tempfile.TemporaryDirectory() as directory:
            split = get_split(population, "group", 4, directory, fields)
            cache_path = next(Path(directory).glob("*.npz"))
            split["train"][0] = len(y) + 10
            np.savez_compressed(cache_path, **split)
            with self.assertRaises(ValueError):
                get_split(population, "group", 4, directory, fields)

    def test_group_zero_overlap_random_nonzero_overlap(self):
        X, y, groups = sample_data(300)
        population = build_population(X, y, groups, "kept", "included", None, 8)
        with tempfile.TemporaryDirectory() as directory:
            key = {"duplicates": "kept", "port": "included", "split": "group", "seed": 8, "subsample": None}
            grouped = get_split(population, "group", 8, directory, key)
            self.assertEqual(sum(audit_overlap(groups, grouped).values()), 0)
            key["split"] = "random"
            random = get_split(population, "random", 8, directory, key)
            self.assertGreater(sum(audit_overlap(groups, random).values()), 0)

    def test_population_change_same_key_rejects_cached_fingerprint(self):
        X, y, groups = sample_data()
        original = build_population(X, y, groups, "kept", "included", None, 9)
        fields = {"duplicates": "kept", "port": "included", "split": "group", "seed": 9, "subsample": None}
        with tempfile.TemporaryDirectory() as directory:
            get_split(original, "group", 9, directory, fields)
            changed = build_population(X.assign(signal=X.signal + 1), y, groups,
                                       "kept", "included", None, 9)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                get_split(changed, "group", 9, directory, fields)


if __name__ == "__main__":
    unittest.main()
