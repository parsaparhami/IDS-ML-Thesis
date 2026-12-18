"""Synthetic tests for feature clustering and cluster-level rankings."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from feature_clusters import cluster_features, cluster_ranking


def make_features():
    rng = np.random.default_rng(0)
    base = rng.normal(size=2000)
    return pd.DataFrame({
        "a": base,
        "b": rng.normal(size=2000),
        "a_twin": base + rng.normal(scale=0.01, size=2000),
        "a_negative": -base,
        "constant": np.ones(2000),
    })


class TestFeatureClusters(unittest.TestCase):
    def test_correlated_features_share_a_cluster(self):
        table = cluster_features(make_features(), threshold=0.10)
        mapping = dict(zip(table["feature"], table["cluster"]))
        self.assertEqual(mapping["a"], mapping["a_twin"])
        self.assertEqual(mapping["a"], mapping["a_negative"])
        self.assertNotEqual(mapping["a"], mapping["b"])
        self.assertNotEqual(mapping["constant"], mapping["a"])
        self.assertNotEqual(mapping["constant"], mapping["b"])

    def test_cluster_numbers_follow_column_order(self):
        table = cluster_features(make_features(), threshold=0.10)
        self.assertEqual(table["cluster"].iloc[0], "C01")
        self.assertEqual(table["cluster"].iloc[1], "C02")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            cluster_features(make_features(), threshold=0.0)
        with self.assertRaises(ValueError):
            cluster_features(make_features()[["a"]])

    def test_cluster_ranking_sums_member_importance(self):
        clusters = pd.DataFrame({"feature": ["a", "a_twin", "b"], "cluster": ["C01", "C01", "C02"]})
        ranking = pd.DataFrame({"feature": ["b", "a", "a_twin"], "mean_abs_shap": [0.4, 0.3, 0.2]})
        result = cluster_ranking(ranking, clusters)
        self.assertEqual(result["feature"].tolist(), ["C01", "C02"])
        self.assertAlmostEqual(result["mean_abs_shap"].iloc[0], 0.5)
        self.assertEqual(result["rank"].tolist(), [1, 2])

    def test_destination_port_is_its_own_cluster_and_ties_are_alphabetical(self):
        clusters = pd.DataFrame({"feature": ["a", "b"], "cluster": ["C01", "C02"]})
        ranking = pd.DataFrame({"feature": ["Destination Port", "b", "a"],
                                "mean_abs_shap": [0.5, 0.5, 0.5]})
        result = cluster_ranking(ranking, clusters)
        self.assertEqual(result["feature"].tolist(), ["C01", "C02", "Destination Port"])

    def test_unknown_feature_raises(self):
        clusters = pd.DataFrame({"feature": ["a"], "cluster": ["C01"]})
        ranking = pd.DataFrame({"feature": ["a", "zzz"], "mean_abs_shap": [0.1, 0.2]})
        with self.assertRaises(ValueError):
            cluster_ranking(ranking, clusters)


if __name__ == "__main__":
    unittest.main()