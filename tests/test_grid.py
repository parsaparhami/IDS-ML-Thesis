"""Synthetic tests for factorial grid expansion."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from grid import expand_grid, load_grid, select_runs


class TestGrid(unittest.TestCase):
    def setUp(self):
        self.grid = {
            "factors": {
                "duplicates": ["kept", "removed"],
                "destination_port": ["included", "dropped"],
                "split": ["random", "group"],
                "imbalance": ["class_weights", "smote"],
            },
            "models": ["rf", "xgb"], "seeds": [0, 1, 2], "subsample": 500,
        }

    def test_expansion_count_and_stable_unique_names(self):
        runs = expand_grid(self.grid)
        names = [run["name"] for run in runs]
        self.assertEqual(len(runs), 32)
        self.assertEqual(len(set(names)), 32)
        self.assertIn("dup_kept_port_included_random_class_weights_rf", names)

    def test_bad_levels_raise(self):
        bad = {**self.grid, "factors": {**self.grid["factors"], "split": ["random"]}}
        with self.assertRaises(ValueError):
            expand_grid(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.yaml"
            path.write_text("factors: {}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_grid(path)

    def test_select_runs_filters(self):
        runs = expand_grid(self.grid)
        chosen = select_runs(runs, models="rf", imbalance="smote")
        self.assertEqual(len(chosen), 8)
        self.assertTrue(all(run["model"] == "rf" and run["imbalance"] == "smote" for run in chosen))


if __name__ == "__main__":
    unittest.main()
