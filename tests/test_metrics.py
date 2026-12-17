"""Tests for binary and multiclass metric helpers."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from metrics import binarize_labels, compute_metrics, fpr_at_tpr, macro_f1_multiclass


class TestMetrics(unittest.TestCase):
    def test_binarize_labels(self):
        np.testing.assert_array_equal(
            binarize_labels(["BENIGN", " benign ", "DoS Hulk", "Attack"]),
            [0, 0, 1, 1],
        )

    def test_fpr_at_tpr_hand_example(self):
        self.assertEqual(fpr_at_tpr([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.5)

    def test_perfect_binary_metrics(self):
        metrics = compute_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["fpr_at_tpr95"], 0.0)

    def test_confusion_matrix_counts(self):
        metrics = compute_metrics([0, 0, 0, 1, 1, 1], [0, 1, 0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9, 0.3, 0.7])
        self.assertEqual(metrics["confusion_matrix"], [[2, 1], [1, 2]])

    def test_json_serializable(self):
        metrics = compute_metrics([0, 1], [0, 1], [0.1, 0.9])
        json.dumps(metrics)

    def test_multiclass_macro_f1_differs_after_binary_collapse(self):
        truth = [0, 1, 2, 0, 1, 2]
        prediction = [0, 2, 1, 0, 1, 1]
        multiclass = macro_f1_multiclass(truth, prediction, labels=[0, 1, 2])
        binary = compute_metrics(
            [0, 1, 1, 0, 1, 1],
            [0, 1, 1, 0, 1, 1],
            [0.1, 0.8, 0.7, 0.2, 0.9, 0.6],
        )["macro_f1"]
        self.assertNotEqual(multiclass, binary)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0], [0.1, 0.9])
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0, 2], [0.1, 0.9])
        with self.assertRaises(ValueError):
            compute_metrics([0, 1], [0, 1], [0.1, np.nan])
        with self.assertRaises(ValueError):
            fpr_at_tpr([0, 1], [0.1, 0.9], target_tpr=0)


if __name__ == "__main__":
    unittest.main()
