"""Tests for the cluster ablation helpers."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from ablation import ablated_columns, fit_and_score, loss_summary


def make_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"]).astype("float32")
    y = (X["a"] + 0.5 * X["b"] > 0.3).astype(int).to_numpy()
    return X, y


class TestAblation(unittest.TestCase):
    def setUp(self):
        self.clusters = pd.DataFrame({"feature": ["a", "b", "c", "d"],
                                      "cluster": ["C01", "C01", "C02", "C03"]})

    def test_ablated_columns_removes_the_whole_cluster(self):
        kept, removed = ablated_columns(["a", "b", "c", "d"], self.clusters, "C01")
        self.assertEqual(kept, ["c", "d"])
        self.assertEqual(removed, ["a", "b"])

    def test_ablated_columns_errors(self):
        with self.assertRaises(ValueError):
            ablated_columns(["a", "b", "c", "d"], self.clusters, "C99")
        with self.assertRaises(ValueError):
            ablated_columns(["c", "d"], self.clusters, "C01")
        with self.assertRaises(ValueError):
            ablated_columns(["a", "b"], self.clusters, "C01")

    def test_removing_the_informative_cluster_lowers_the_score(self):
        X, y = make_frame()
        train, test = np.arange(300), np.arange(300, 400)
        settings = {"n_estimators": 20, "class_weight": "balanced"}
        for model in ("rf", "xgb"):
            full, _ = fit_and_score(X, y, ["a", "b", "c", "d"], train, test, model, 0, settings)
            without, _ = fit_and_score(X, y, ["c", "d"], train, test, model, 0, settings)
            self.assertGreater(full["macro_f1"], without["macro_f1"] + 0.1)

    def test_unknown_model_raises(self):
        X, y = make_frame()
        with self.assertRaises(ValueError):
            fit_and_score(X, y, ["a"], np.arange(300), np.arange(300, 400), "mlp", 0, {})

    def test_loss_summary_decision(self):
        small = loss_summary([0.01, 0.02, 0.0, 0.03, 0.01], 0.06, n_boot=500)
        large = loss_summary([0.2, 0.3, 0.25, 0.1, 0.2], 0.06, n_boot=500)
        self.assertTrue(small["criterion_ii_holds"])
        self.assertFalse(large["criterion_ii_holds"])


if __name__ == "__main__":
    unittest.main()