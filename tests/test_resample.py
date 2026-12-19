"""Synthetic tests for SMOTE oversampling of training rows."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from resample import smote_resample


def make_data(n_benign=300, n_attack=40):
    rng = np.random.default_rng(0)
    benign = rng.normal(0.0, 1.0, size=(n_benign, 3))
    attack = rng.normal(3.0, 1.0, size=(n_attack, 3))
    X = pd.DataFrame(np.vstack([benign, attack]) * [1.0, 1000.0, 1.0], columns=["a", "b", "flag"])
    X["flag"] = (X["flag"] > 1.5).astype(float)
    X = X.astype("float32")
    y = np.array([0] * n_benign + [1] * n_attack)
    return X, y


class TestSmote(unittest.TestCase):
    def test_classes_are_balanced_and_real_rows_are_unchanged(self):
        X, y = make_data()
        resampled, labels, info = smote_resample(X, y, seed=1)
        self.assertEqual(int((labels == 0).sum()), int((labels == 1).sum()))
        self.assertEqual(info["synthetic_rows"], 260)
        self.assertEqual(info["final_rows"], len(resampled))
        pd.testing.assert_frame_equal(resampled.iloc[:len(X)], X.reset_index(drop=True))
        np.testing.assert_array_equal(labels[:len(y)], y)
        self.assertTrue((labels[len(y):] == 1).all())

    def test_columns_dtypes_and_same_seed_are_preserved(self):
        X, y = make_data()
        first, _, _ = smote_resample(X, y, seed=3)
        second, _, _ = smote_resample(X, y, seed=3)
        third, _, _ = smote_resample(X, y, seed=4)
        self.assertEqual(list(first.columns), list(X.columns))
        self.assertTrue((first.dtypes == X.dtypes).all())
        pd.testing.assert_frame_equal(first, second)
        self.assertFalse(first.equals(third))

    def test_synthetic_rows_lie_inside_the_attack_region(self):
        X, y = make_data()
        resampled, labels, _ = smote_resample(X, y, seed=1)
        real_attack = X[y == 1]
        synthetic = resampled.iloc[len(X):]
        for column in ("a", "b"):
            self.assertGreaterEqual(synthetic[column].min(), real_attack[column].min() - 1e-3)
            self.assertLessEqual(synthetic[column].max(), real_attack[column].max() + 1e-3)

    def test_info_is_json_safe(self):
        X, y = make_data()
        _, _, info = smote_resample(X, y, seed=1)
        json.dumps(info)
        self.assertEqual(info["original_benign"], 300)
        self.assertEqual(info["original_attack"], 40)

    def test_bad_inputs_raise(self):
        X, y = make_data()
        with self.assertRaises(ValueError):
            smote_resample(X, y[:-1], seed=1)
        with self.assertRaises(ValueError):
            smote_resample(X, np.where(y == 1, 2, 0), seed=1)
        with self.assertRaises(ValueError):
            smote_resample(X.iloc[:303], y[:303], seed=1)  # only 3 attack rows


if __name__ == "__main__":
    unittest.main()