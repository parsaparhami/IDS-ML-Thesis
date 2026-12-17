"""Tests for pairwise SHAP ranking stability."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from stability import pairwise_stability, summarize


def ranking(order):
    order = list(order)
    return pd.DataFrame({
        "feature": [f"f{i}" for i in order],
        "mean_abs_shap": np.arange(len(order), 0, -1, dtype=float),
        "rank": np.arange(1, len(order) + 1),
    })


class TestStability(unittest.TestCase):
    def test_identical_rankings(self):
        pairs = pairwise_stability([ranking(range(20)), ranking(range(20))])
        self.assertEqual(pairs.loc[0, "spearman"], 1.0)
        self.assertEqual(pairs.loc[0, "kendall"], 1.0)
        self.assertEqual(pairs.loc[0, "top_k_jaccard"], 1.0)

    def test_reversed_ranking(self):
        pairs = pairwise_stability([ranking(range(20)), ranking(reversed(range(20)))])
        self.assertEqual(pairs.loc[0, "spearman"], -1.0)
        self.assertEqual(pairs.loc[0, "kendall"], -1.0)
        self.assertEqual(pairs.loc[0, "top_k_jaccard"], 0.0)

    def test_hand_calculated_top_three_jaccard(self):
        first = ranking(range(5))
        second = ranking([1, 2, 3, 0, 4])
        pair = pairwise_stability([first, second], top_k=3)
        self.assertEqual(pair.loc[0, "top_k_jaccard"], 0.5)

    def test_ten_runs_make_45_pairs(self):
        pairs = pairwise_stability([ranking(range(20)) for _ in range(10)])
        self.assertEqual(len(pairs), 45)

    def test_invalid_rankings_raise(self):
        with self.assertRaises(ValueError):
            pairwise_stability([ranking(range(3)), ranking(range(1, 4))])
        duplicate = ranking(range(3))
        duplicate.loc[1, "feature"] = duplicate.loc[0, "feature"]
        with self.assertRaises(ValueError):
            pairwise_stability([duplicate])
        with self.assertRaises(ValueError):
            pairwise_stability([ranking(range(3))], top_k=0)

    def test_summarize_uses_sample_standard_deviation(self):
        pairs = pd.DataFrame({
            "spearman": [0.0, 1.0], "kendall": [0.0, 1.0],
            "top_k_jaccard": [0.0, 1.0],
        })
        summary = summarize(pairs)
        self.assertAlmostEqual(summary["spearman"]["std"], np.sqrt(0.5))
        self.assertEqual(summary["kendall"]["p5"], 0.05)


if __name__ == "__main__":
    unittest.main()
