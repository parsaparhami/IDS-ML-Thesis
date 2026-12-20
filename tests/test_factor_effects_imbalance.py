"""Matched pairs when both imbalance levels are present."""

import itertools
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from factor_effects import FACTORS, matched_pairs


def make_runs():
    runs = []
    for dup, port, split, imbalance in itertools.product(
            ("kept", "removed"), ("included", "dropped"), ("random", "group"),
            ("class_weights", "smote")):
        runs.append({"duplicates": dup, "destination_port": port, "split": split,
                     "imbalance": imbalance, "model": "rf", "seed": 0,
                     "name": f"{dup}_{port}_{split}_{imbalance}"})
    return runs


class TestImbalancePairs(unittest.TestCase):
    def test_sixteen_cells_give_thirty_two_pairs_eight_per_factor(self):
        pairs = matched_pairs(make_runs())
        self.assertEqual(len(pairs), 32)
        for factor in FACTORS:
            self.assertEqual(sum(item[0] == factor for item in pairs), 8)

    def test_imbalance_pairs_differ_only_in_imbalance(self):
        for factor, conventional, controlled in matched_pairs(make_runs()):
            differing = [name for name in FACTORS if conventional[name] != controlled[name]]
            self.assertEqual(differing, [factor])
            if factor == "imbalance":
                self.assertEqual(conventional["imbalance"], "class_weights")
                self.assertEqual(controlled["imbalance"], "smote")


if __name__ == "__main__":
    unittest.main()