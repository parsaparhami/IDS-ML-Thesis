"""Synthetic tests for one factorial sweep run."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import sweep


class TestSweep(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        values = rng.normal(size=(240, 5))
        labels = np.where(values[:, 0] > 0, "ATTACK", "BENIGN")
        self.X = pd.DataFrame(values, columns=[f"f{i}" for i in range(5)])
        self.y = pd.Series(labels)
        self.groups = pd.Series(np.arange(len(labels)))
        train, val, test = np.split(np.arange(len(labels)), [144, 192])
        self.split = {"train": train, "val": val, "test": test}
        self.population = (self.X, self.y, self.groups, {
            "rows_before": 240, "rows_after_duplicate_removal": 240,
            "rows_after_subsample": 240, "n_features": 5, "fingerprint": "synthetic",
        })
        self.run = {
            "name": "dup_kept_port_included_group_class_weights_rf",
            "duplicates": "kept", "destination_port": "included", "split": "group",
            "imbalance": "class_weights", "model": "rf",
        }
        self.settings = {"n_estimators": 10, "class_weight": "balanced",
                         "background_n": 10, "explain_n": 20}

    def test_run_one_returns_serializable_result_and_sample_provenance(self):
        result, ranking = sweep.run_one(self.population, self.split, self.run, 4, self.settings)
        json.dumps(result)
        self.assertTrue({"name", "seed", "population", "overlap", "metrics", "fit_seconds",
                         "shap_seconds", "inference_seconds", "versions"}.issubset(result))
        self.assertTrue(set(result["background_indices"]).issubset(set(self.split["train"])))
        self.assertTrue(set(result["explanation_indices"]).issubset(set(self.split["val"])))
        self.assertEqual(len(ranking), 5)

    def test_model_fits_training_rows_only(self):
        original = sweep.RandomForestClassifier
        captured = {}

        class Spy:
            def __init__(self, **kwargs):
                self.model = original(**kwargs)
                self.classes_ = None

            def fit(self, X, y):
                captured["index"] = list(X.index)
                self.model.fit(X, y)
                self.classes_ = self.model.classes_
                return self

            def predict(self, X):
                return self.model.predict(X)

            def predict_proba(self, X):
                return self.model.predict_proba(X)

        with patch.object(sweep, "RandomForestClassifier", Spy):
            with patch.object(sweep.explain, "shap_values_attack",
                              return_value=(np.zeros((20, 5)), 0.5)):
                sweep.run_one(self.population, self.split, self.run, 4, self.settings)
        self.assertEqual(captured["index"], list(self.split["train"]))

    def test_xgboost_is_not_implemented_yet(self):
        run = {**self.run, "model": "xgb"}
        with self.assertRaises(NotImplementedError):
            sweep.run_one(self.population, self.split, run, 4, self.settings)

    def test_smote_run_trains_on_resampled_rows_but_explains_real_rows(self):
        imbalanced = pd.Series(np.where(self.X["f0"] > 1.0, "ATTACK", "BENIGN"))
        population = (self.X, imbalanced, self.groups, self.population[3])
        run = {**self.run, "imbalance": "smote", "name": "dup_kept_port_included_group_smote_rf"}
        with patch.object(sweep.explain, "draw_background",
                          wraps=sweep.explain.draw_background) as spy_background:
            result, ranking = sweep.run_one(population, self.split, run, 4, self.settings)
        json.dumps(result)
        info = result["smote"]
        self.assertGreater(info["synthetic_rows"], 0)
        self.assertEqual(info["original_rows"], len(self.split["train"]))
        self.assertEqual(info["final_rows"], info["original_rows"] + info["synthetic_rows"])
        self.assertTrue(set(result["background_indices"]).issubset(set(self.split["train"])))
        self.assertTrue(set(result["explanation_indices"]).issubset(set(self.split["val"])))
        self.assertEqual(len(spy_background.call_args.args[0]), len(self.split["train"]))
        self.assertEqual(len(ranking), 5)

    def test_class_weight_run_has_no_smote_info(self):
        result, _ = sweep.run_one(self.population, self.split, self.run, 4, self.settings)
        self.assertIsNone(result["smote"])

    def test_resume_metadata_match_and_mismatch(self):
        expected = {key: self.run[key] for key in self.run}
        expected.update(seed=4, population=self.population[3], settings=self.settings)
        self.assertTrue(sweep.validate_resume(expected, expected))
        changed = {**expected, "settings": {**self.settings, "explain_n": 21}}
        with self.assertRaises(ValueError):
            sweep.validate_resume(changed, expected)
        self.assertFalse(sweep.validate_resume(changed, expected, overwrite=True))


if __name__ == "__main__":
    unittest.main()
