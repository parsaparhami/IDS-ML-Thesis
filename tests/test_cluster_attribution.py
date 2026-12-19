"""Tests for exact cluster attribution and its use in a sweep run."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import sweep
from feature_clusters import cluster_attribution, cluster_ranking


class TestClusterAttribution(unittest.TestCase):
    def setUp(self):
        self.clusters = pd.DataFrame({"feature": ["a", "b", "c"], "cluster": ["C01", "C01", "C02"]})
        self.names = ["a", "b", "c"]

    def as_dict(self, table):
        return dict(zip(table["feature"], table["mean_abs_shap"]))

    def test_opposite_signed_members_cancel_but_the_sum_of_means_does_not(self):
        values = np.array([[0.2, -0.2, 0.1], [0.3, -0.3, -0.1]])
        exact = self.as_dict(cluster_attribution(values, self.names, self.clusters))
        ranking = pd.DataFrame({"feature": self.names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        approximate = self.as_dict(cluster_ranking(ranking, self.clusters))
        self.assertAlmostEqual(exact["C01"], 0.0)
        self.assertAlmostEqual(approximate["C01"], 0.5)
        self.assertAlmostEqual(exact["C02"], 0.1)

    def test_same_direction_members_match_the_sum_of_means(self):
        values = np.array([[0.2, 0.1, 0.1], [0.4, 0.3, 0.1]])
        exact = self.as_dict(cluster_attribution(values, self.names, self.clusters))
        self.assertAlmostEqual(exact["C01"], 0.5)

    def test_port_is_its_own_cluster_and_ranks_are_sorted(self):
        clusters = pd.DataFrame({"feature": ["a", "b"], "cluster": ["C01", "C02"]})
        values = np.array([[0.1, 0.1, 0.5]])
        table = cluster_attribution(values, ["a", "b", "Destination Port"], clusters)
        self.assertEqual(table["feature"].tolist(), ["Destination Port", "C01", "C02"])
        self.assertEqual(table["rank"].tolist(), [1, 2, 3])

    def test_invalid_inputs_raise(self):
        good = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            cluster_attribution(good, ["a", "b", "zzz"], self.clusters)
        with self.assertRaises(ValueError):
            cluster_attribution(np.zeros((2, 2)), self.names, self.clusters)
        with self.assertRaises(ValueError):
            cluster_attribution(np.array([[np.nan, 0.0, 0.0]]), self.names, self.clusters)

    def test_run_one_stores_exact_cluster_attribution(self):
        rng = np.random.default_rng(12)
        values = rng.normal(size=(240, 5))
        X = pd.DataFrame(values, columns=[f"f{i}" for i in range(5)])
        y = pd.Series(np.where(values[:, 0] > 0, "ATTACK", "BENIGN"))
        groups = pd.Series(np.arange(240))
        train, val, test = np.split(np.arange(240), [144, 192])
        split = {"train": train, "val": val, "test": test}
        population = (X, y, groups, {"rows_before": 240, "rows_after_duplicate_removal": 240,
                                     "rows_after_subsample": 240, "n_features": 5,
                                     "fingerprint": "synthetic"})
        run = {"name": "x", "duplicates": "kept", "destination_port": "included", "split": "group",
               "imbalance": "class_weights", "model": "rf"}
        settings = {"n_estimators": 10, "class_weight": "balanced", "background_n": 10, "explain_n": 20}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clusters.csv"
            pd.DataFrame({"feature": ["f0", "f1", "f2", "f3", "f4"],
                          "cluster": ["C01", "C01", "C02", "C03", "C03"]}).to_csv(path, index=False)
            result, _ = sweep.run_one(population, split, run, 4, {**settings, "clusters_path": str(path)})
            json.dumps(result)
            self.assertEqual(set(result["cluster_attribution"]), {"C01", "C02", "C03"})
            missing, _ = sweep.run_one(population, split, run, 4,
                                       {**settings, "clusters_path": str(Path(folder) / "none.csv")})
            self.assertIsNone(missing["cluster_attribution"])


if __name__ == "__main__":
    unittest.main()