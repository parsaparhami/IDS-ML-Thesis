"""Synthetic tests for matched-pair SHAP ranking comparison."""

import itertools
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from factor_effects import common_feature_rankings, matched_pairs, pair_similarity


def make_runs(seeds=(0,), models=("rf",)):
    runs = []
    for seed in seeds:
        for model in models:
            for dup, port, split in itertools.product(
                    ("kept", "removed"), ("included", "dropped"), ("random", "group")):
                runs.append({"duplicates": dup, "destination_port": port, "split": split,
                             "imbalance": "class_weights", "model": model, "seed": seed,
                             "name": f"{dup}_{port}_{split}_{model}"})
    return runs


def table(values):
    return pd.DataFrame({"feature": list(values), "mean_abs_shap": list(values.values())})


class TestFactorEffects(unittest.TestCase):
    def test_twelve_pairs_each_differing_in_one_factor(self):
        pairs = matched_pairs(make_runs())
        self.assertEqual(len(pairs), 12)
        for factor in ("duplicates", "destination_port", "split"):
            self.assertEqual(sum(p[0] == factor for p in pairs), 4)
        conventional = {"duplicates": "kept", "destination_port": "included", "split": "random"}
        controlled = {"duplicates": "removed", "destination_port": "dropped", "split": "group"}
        for factor, conv, ctrl in pairs:
            differing = [k for k in conventional if conv[k] != ctrl[k]]
            self.assertEqual(differing, [factor])
            self.assertEqual(conv[factor], conventional[factor])
            self.assertEqual(ctrl[factor], controlled[factor])

    def test_different_seeds_or_models_never_pair(self):
        pairs = matched_pairs(make_runs(seeds=(0, 1), models=("rf", "xgb")))
        self.assertEqual(len(pairs), 48)
        for _, conv, ctrl in pairs:
            self.assertEqual(conv["seed"], ctrl["seed"])
            self.assertEqual(conv["model"], ctrl["model"])

    def test_identical_run_settings_raise(self):
        runs = make_runs()
        runs.append(dict(runs[0]))
        with self.assertRaises(ValueError):
            matched_pairs(runs)

    def test_destination_port_is_dropped_from_the_ranking_that_has_it(self):
        with_port = table({"A": 3.0, "Destination Port": 2.0, "B": 1.0, "C": 0.5})
        without = table({"A": 2.0, "B": 1.5, "C": 0.1})
        a, b = common_feature_rankings(with_port, without)
        self.assertEqual(set(a["feature"]), {"A", "B", "C"})
        self.assertEqual(set(a["feature"]), set(b["feature"]))
        self.assertEqual(a["rank"].tolist(), [1, 2, 3])
        self.assertEqual(b["rank"].tolist(), [1, 2, 3])

    def test_ties_get_identical_ranks_regardless_of_row_order(self):
        first = table({"B": 1.0, "A": 1.0, "C": 0.5})
        second = table({"A": 1.0, "B": 1.0, "C": 0.5})
        a, b = common_feature_rankings(first, second)
        self.assertEqual(dict(zip(a["feature"], a["rank"])), dict(zip(b["feature"], b["rank"])))
        self.assertEqual(dict(zip(a["feature"], a["rank"])), {"A": 1, "B": 2, "C": 3})

    def test_mismatched_feature_sets_raise(self):
        with self.assertRaises(ValueError):
            common_feature_rankings(table({"A": 1.0, "B": 0.5}), table({"A": 1.0, "C": 0.5}))

    def test_identical_rankings_are_perfectly_similar(self):
        values = {f"F{i}": float(20 - i) for i in range(20)}
        result = pair_similarity(table(values), table(values))
        self.assertAlmostEqual(result["spearman"], 1.0)
        self.assertAlmostEqual(result["kendall"], 1.0)
        self.assertAlmostEqual(result["top10_jaccard"], 1.0)


if __name__ == "__main__":
    unittest.main()