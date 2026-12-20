"""Tests for the XGBoost arm: SHAP additivity on the installed libraries and sweep wiring."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import explain
import sweep


def make_population(attack_threshold=1.0):
    rng = np.random.default_rng(12)
    values = rng.normal(size=(600, 5))
    X = pd.DataFrame(values, columns=[f"f{i}" for i in range(5)])
    y = pd.Series(np.where(values[:, 0] + 0.3 * values[:, 1] > attack_threshold, "ATTACK", "BENIGN"))
    groups = pd.Series(np.arange(600))
    train, val, test = np.split(np.arange(600), [360, 480])
    split = {"train": train, "val": val, "test": test}
    population = (X, y, groups, {"rows_before": 600, "rows_after_duplicate_removal": 600,
                                 "rows_after_subsample": 600, "n_features": 5, "fingerprint": "synthetic"})
    return population, split


class TestXgbSweep(unittest.TestCase):
    def setUp(self):
        self.population, self.split = make_population()
        self.settings = {"n_estimators": 10, "class_weight": "balanced",
                         "background_n": 20, "explain_n": 40}
        self.run = {"name": "x", "duplicates": "kept", "destination_port": "included",
                    "split": "group", "imbalance": "class_weights", "model": "xgb"}

    def test_shap_values_add_up_to_the_probability_on_the_installed_libraries(self):
        X, y, _, _ = self.population
        labels = (y == "ATTACK").astype(int).to_numpy()
        model = XGBClassifier(n_estimators=40, max_depth=4, random_state=0, n_jobs=2,
                              scale_pos_weight=3.0, eval_metric="logloss")
        model.fit(X.iloc[:360], labels[:360])
        background = X.iloc[:40]
        explained = X.iloc[360:420]
        values, expected = explain.shap_values_attack(model, background, explained)
        reconstructed = values.sum(axis=1) + expected
        probability = model.predict_proba(explained)[:, 1]
        self.assertLess(float(np.abs(reconstructed - probability).max()), 1e-6)

    def test_class_weight_arm_derives_scale_pos_weight_from_training_labels(self):
        result, ranking = sweep.run_one(self.population, self.split, self.run, 3, self.settings)
        json.dumps(result)
        train_labels = (self.population[1].iloc[self.split["train"]] == "ATTACK").to_numpy()
        expected = float((~train_labels).sum() / train_labels.sum())
        self.assertAlmostEqual(result["model_params"]["scale_pos_weight"], expected)
        self.assertIsNone(result["smote"])
        self.assertTrue(set(result["background_indices"]).issubset(set(self.split["train"])))
        self.assertTrue(set(result["explanation_indices"]).issubset(set(self.split["val"])))
        self.assertEqual(len(ranking), 5)

    def test_smote_arm_uses_weight_one_and_synthetic_rows(self):
        run = {**self.run, "imbalance": "smote"}
        result, _ = sweep.run_one(self.population, self.split, run, 3, self.settings)
        self.assertEqual(result["model_params"]["scale_pos_weight"], 1.0)
        self.assertGreater(result["smote"]["synthetic_rows"], 0)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            sweep.run_one(self.population, self.split, {**self.run, "model": "mlp"}, 3, self.settings)


if __name__ == "__main__":
    unittest.main()