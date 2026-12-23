"""Tests for the headline analysis functions."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from headline_analysis import (bootstrap_equivalence, cluster_ranking_from_attribution, holm_adjust,
                               permutation_test, rank_drop_table, similarity_matrix,
                               similarity_measures)


def table(values):
    frame = pd.DataFrame({"feature": list(values), "mean_abs_shap": list(values.values())})
    frame = frame.sort_values(["mean_abs_shap", "feature"], ascending=[False, True]).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame


class TestHeadlineAnalysis(unittest.TestCase):
    def test_cluster_ranking_orders_by_value_then_name(self):
        result = cluster_ranking_from_attribution({"C02": 0.2, "C01": 0.2, "C03": 0.5})
        self.assertEqual(result["feature"].tolist(), ["C03", "C01", "C02"])
        self.assertEqual(result["rank"].tolist(), [1, 2, 3])

    def test_identical_and_reversed_rankings(self):
        values = {f"F{i:02d}": float(30 - i) for i in range(30)}
        reversed_values = {name: 30.0 - value for name, value in values.items()}
        same = similarity_measures(table(values), table(values))
        self.assertAlmostEqual(same["spearman"], 1.0)
        self.assertAlmostEqual(same["jaccard10"], 1.0)
        self.assertAlmostEqual(same["weighted_tau"], 1.0)
        opposite = similarity_measures(table(values), table(reversed_values))
        self.assertAlmostEqual(opposite["spearman"], -1.0)
        self.assertAlmostEqual(opposite["jaccard10"], 0.0)
        self.assertLess(opposite["weighted_tau"], 0.0)

    def test_destination_port_is_ignored_when_only_one_side_has_it(self):
        values = {f"F{i:02d}": float(20 - i) for i in range(20)}
        with_port = {**values, "Destination Port": 100.0}
        result = similarity_measures(table(with_port), table(values))
        self.assertAlmostEqual(result["spearman"], 1.0)

    def test_permutation_test_detects_separated_groups_but_not_random_ones(self):
        rng = np.random.default_rng(0)
        labels = np.array([0] * 8 + [1] * 8)
        separated = np.where(labels[:, None] == labels[None, :], 0.9, 0.1) + rng.normal(0, 0.01, (16, 16))
        separated = (separated + separated.T) / 2
        result = permutation_test(separated, labels, n_perm=2000, seed=1)
        self.assertLess(result["p_value"], 0.01)
        self.assertGreater(result["difference"], 0.7)
        noise = rng.normal(0.5, 0.05, (16, 16))
        noise = (noise + noise.T) / 2
        self.assertGreater(permutation_test(noise, labels, n_perm=2000, seed=1)["p_value"], 0.05)

    def test_similarity_matrix_is_symmetric_with_unit_diagonal(self):
        rankings = [table({f"F{i}": float(np.random.default_rng(s).random()) for i in range(12)})
                    for s in range(4)]
        matrix = similarity_matrix(rankings, "spearman")
        np.testing.assert_allclose(matrix, matrix.T)
        np.testing.assert_allclose(np.diag(matrix), 1.0)

    def test_holm_adjust_matches_hand_computation(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])

    def test_bootstrap_equivalence(self):
        self.assertTrue(bootstrap_equivalence([0.01] * 10, margin=0.06)["tied"])
        self.assertFalse(bootstrap_equivalence([0.1] * 10, margin=0.06)["tied"])
        wide = bootstrap_equivalence([0.2, -0.2, 0.15, -0.1, 0.0, 0.05, -0.15, 0.1, -0.05, 0.0], margin=0.06)
        self.assertFalse(wide["tied"])

    def test_rank_drop_table_flags_only_large_drops(self):
        names = [f"F{i:02d}" for i in range(30)]
        conventional = [table({name: float(30 - i) for i, name in enumerate(names)}) for _ in range(3)]
        moved = {name: float(30 - i) for i, name in enumerate(names)}
        moved["F00"] = 0.0
        controlled = [table(moved) for _ in range(3)]
        result = rank_drop_table(conventional, controlled, threshold=12)
        flagged = result[result["meets_criterion_i"]]["feature"].tolist()
        self.assertEqual(flagged, ["F00"])
        self.assertEqual(float(result.iloc[0]["rank_drop"]), 29.0)


if __name__ == "__main__":
    unittest.main()