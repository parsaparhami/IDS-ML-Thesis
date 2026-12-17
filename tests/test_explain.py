"""Synthetic tests for SHAP explanation helpers."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from explain import (
    draw_background,
    mean_abs_shap_ranking,
    shap_values_attack,
    stratified_sample_indices,
)


class TestExplain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        features = rng.normal(size=(600, 5))
        labels = (features[:, 0] + rng.normal(scale=0.25, size=600) > 0).astype(int)
        cls.X = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(5)])
        cls.y = labels
        cls.model = RandomForestClassifier(n_estimators=10, max_depth=4, random_state=8)
        cls.model.fit(cls.X, cls.y)

    def test_shap_values_shape_and_additivity(self):
        background = self.X.iloc[:80]
        explained = self.X.iloc[100:120]
        values, expected = shap_values_attack(self.model, background, explained)
        self.assertEqual(values.shape, (20, 5))
        class_one = list(self.model.classes_).index(1)
        np.testing.assert_allclose(
            values.sum(axis=1) + expected,
            self.model.predict_proba(explained)[:, class_one], atol=1e-6,
        )

    def test_class_one_position_is_used(self):
        reversed_labels = 1 - self.y
        model = RandomForestClassifier(n_estimators=10, max_depth=4, random_state=8)
        model.fit(self.X, reversed_labels)
        self.assertEqual(list(model.classes_), [0, 1])
        explained = self.X.iloc[150:170]
        values, expected = shap_values_attack(model, self.X.iloc[:80], explained)
        position = list(model.classes_).index(1)
        np.testing.assert_allclose(values.sum(axis=1) + expected,
                                   model.predict_proba(explained)[:, position], atol=1e-6)

    def test_ranking_and_stable_ties(self):
        values = np.array([[5, 0, 1, 0, 0], [-5, 0, -1, 0, 0]], dtype=float)
        ranking = mean_abs_shap_ranking(values, list("abcde"))
        self.assertEqual(ranking.feature.tolist(), ["a", "c", "b", "d", "e"])
        self.assertEqual(ranking.sort_values("rank")["rank"].tolist(), [1, 2, 3, 4, 5])

    def test_sampling_repeatability_and_stratification(self):
        labels = np.repeat([0, 1, 2], 200)
        np.testing.assert_array_equal(stratified_sample_indices(labels,  ninety := 90, 2),
                                      stratified_sample_indices(labels, ninety, 2))
        self.assertFalse(np.array_equal(stratified_sample_indices(labels, 90, 2),
                                        stratified_sample_indices(labels, 90, 3)))
        sample = stratified_sample_indices(labels, 90, 2)
        self.assertTrue(np.all(np.diff(sample) >= 0))
        self.assertEqual(np.bincount(labels[sample]).tolist(), [30, 30, 30])
        first = draw_background(self.X, 30, 2)
        second = draw_background(self.X, 30, 2)
        pd.testing.assert_frame_equal(first, second)
        self.assertFalse(draw_background(self.X, 30, 2).equals(draw_background(self.X, 30, 3)))

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            stratified_sample_indices([], 1, 0)
        with self.assertRaises(ValueError):
            stratified_sample_indices([0, 1], 0, 0)
        with self.assertRaises(ValueError):
            stratified_sample_indices([0, 0, 0, 1], 2, 0)
        with self.assertRaises(ValueError):
            draw_background(self.X, 0, 0)
        with self.assertRaises(ValueError):
            draw_background(self.X.iloc[:0], 1, 0)
        with self.assertRaises(ValueError):
            shap_values_attack(self.model, self.X, self.X.rename(columns={"feature_0": "x"}))
        with self.assertRaises(ValueError):
            shap_values_attack(self.model, self.X.iloc[:0], self.X.iloc[:1])
        with self.assertRaises(ValueError):
            mean_abs_shap_ranking(np.ones((2, 2)), ["a"])
        with self.assertRaises(ValueError):
            mean_abs_shap_ranking(np.array([[np.nan]]), ["a"])
        with self.assertRaises(ValueError):
            mean_abs_shap_ranking(np.ones((2, 2)), ["a", "a"])
        model_without_one = RandomForestClassifier(n_estimators=2, random_state=1)
        model_without_one.fit(self.X.iloc[:10], np.zeros(10, dtype=int))
        with self.assertRaises(ValueError):
            shap_values_attack(model_without_one, self.X.iloc[:5], self.X.iloc[5:7])


if __name__ == "__main__":
    unittest.main()
