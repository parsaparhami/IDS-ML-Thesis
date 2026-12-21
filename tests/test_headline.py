"""Synthetic tests for the headline design: common test set, cell pools, splits and runs."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import explain
import headline
from headline import (CELLS, build_cell_pool, digest, group_overlap, make_test_set, row_hashes,
                      run_cell_model, split_pool, validate_resume)


def make_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "Destination Port": rng.integers(0, 4, n).astype("float32"),
        "f0": (rng.integers(-3, 4, n) / 2).astype("float32"),
        "f1": (rng.integers(-3, 4, n) / 2).astype("float32"),
        "f2": (rng.integers(-3, 4, n) / 2).astype("float32"),
    })
    labels = np.where(X["f0"] + X["f1"] > 1.0, "DoS", "BENIGN").astype(object)
    labels[(X["f2"] > 1.2).to_numpy()] = "Scan"
    codes = pd.factorize(pd.Series(labels))[0]
    groups = rng.integers(0, 350, n)
    binary = (labels != "BENIGN").astype(int)
    return X, codes, groups, binary


class TestHeadline(unittest.TestCase):
    def setUp(self):
        self.X, self.codes, self.groups, self.binary = make_data()
        self.hash_port = row_hashes(self.X, self.codes, False)
        self.hash_no_port = row_hashes(self.X, self.codes, True)
        self.test_idx = make_test_set(self.codes, self.groups, self.hash_no_port, seed=1)

    def hashes_for(self, cell):
        return self.hash_no_port if cell["destination_port"] == "dropped" else self.hash_port

    def test_test_set_is_unique_group_holdout_and_deterministic(self):
        self.assertEqual(len(np.unique(self.hash_no_port[self.test_idx])), len(self.test_idx))
        unique_rows = len(np.unique(self.hash_no_port))
        self.assertAlmostEqual(len(self.test_idx) / unique_rows, 0.2, delta=0.08)
        again = make_test_set(self.codes, self.groups, self.hash_no_port, seed=1)
        other = make_test_set(self.codes, self.groups, self.hash_no_port, seed=2)
        np.testing.assert_array_equal(self.test_idx, again)
        self.assertFalse(np.array_equal(self.test_idx, other))

    def test_pools_never_contain_rows_from_test_groups(self):
        test_groups = set(self.groups[self.test_idx])
        for cell in CELLS.values():
            pool = build_cell_pool(cell, self.groups, self.hashes_for(cell), self.test_idx)
            self.assertFalse(set(self.groups[pool]) & test_groups)

    def test_duplicates_removed_pools_have_no_copies_of_test_rows_or_internal_duplicates(self):
        for name in ("C1", "C4"):
            cell = CELLS[name]
            hashes = self.hashes_for(cell)
            pool = build_cell_pool(cell, self.groups, hashes, self.test_idx)
            self.assertEqual(len(np.unique(hashes[pool])), len(pool))
            self.assertFalse(np.isin(hashes[pool], hashes[self.test_idx]).any())

    def test_duplicates_kept_pool_keeps_copies(self):
        cell = CELLS["C0"]
        pool = build_cell_pool(cell, self.groups, self.hash_port, self.test_idx)
        self.assertTrue(np.isin(self.hash_port[pool], self.hash_port[self.test_idx]).any())
        self.assertLess(len(np.unique(self.hash_port[pool])), len(pool))

    def test_split_pool_group_has_no_overlap_random_has_some(self):
        pool = build_cell_pool(CELLS["C0"], self.groups, self.hash_port, self.test_idx)
        train, val = split_pool(pool, self.codes, self.groups, "group", seed=3)
        self.assertEqual(group_overlap(self.groups, train, val), 0)
        train_r, val_r = split_pool(pool, self.codes, self.groups, "random", seed=3)
        self.assertGreater(group_overlap(self.groups, train_r, val_r), 0)
        self.assertAlmostEqual(len(val_r) / len(pool), 0.25, delta=0.02)
        np.testing.assert_array_equal(np.sort(np.concatenate([train_r, val_r])), np.sort(pool))
        again = split_pool(pool, self.codes, self.groups, "random", seed=3)
        np.testing.assert_array_equal(again[0], train_r)

    def run_cell(self, cell_name, model_name, seed=3):
        cell = CELLS[cell_name]
        pool = build_cell_pool(cell, self.groups, self.hashes_for(cell), self.test_idx)
        train, val = split_pool(pool, self.codes, self.groups, cell["split"], seed)
        explain_pos = explain.stratified_sample_indices(self.binary[self.test_idx], 40, seed)
        settings = {"n_estimators": 10, "class_weight": "balanced", "background_n": 20, "explain_n": 40,
                    "clusters_path": str(PROJECT_DIR / "no_such_clusters.csv")}
        return run_cell_model(self.X, self.binary, self.groups, cell_name, model_name, self.test_idx,
                              explain_pos, train, val, seed, settings, len(pool)), train

    def test_cells_share_test_set_and_explained_rows_and_never_train_on_test_groups(self):
        (first, _), train_first = self.run_cell("C0", "rf")
        (second, _), _ = self.run_cell("C4", "rf")
        json.dumps(first)
        self.assertEqual(first["test_set_digest"], second["test_set_digest"])
        self.assertEqual(first["explained_digest"], second["explained_digest"])
        self.assertEqual(first["overlap_groups"]["train_test"], 0)
        self.assertEqual(second["overlap_groups"]["train_test"], 0)
        self.assertEqual(first["n_features"], 4)
        self.assertEqual(second["n_features"], 3)
        self.assertTrue(set(first["background_row_ids"]).issubset(set(train_first)))

    def test_xgboost_weight_comes_from_training_labels(self):
        (result, ranking), train = self.run_cell("C2", "xgb")
        labels = self.binary[train]
        expected = float((labels == 0).sum() / (labels == 1).sum())
        self.assertAlmostEqual(result["model_params"]["scale_pos_weight"], expected)
        self.assertEqual(len(ranking), 3)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            self.run_cell("C0", "mlp")

    def test_validate_resume(self):
        expected = {"cell": "C0", "model": "rf", "seed": 0, "test_set_digest": "a", "settings": {"x": 1}}
        self.assertTrue(validate_resume(dict(expected), expected))
        changed = {**expected, "test_set_digest": "b"}
        with self.assertRaises(ValueError):
            validate_resume(changed, expected)
        self.assertFalse(validate_resume(changed, expected, overwrite=True))


if __name__ == "__main__":
    unittest.main()