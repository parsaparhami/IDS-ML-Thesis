"""Load and expand the factorial experiment grid."""

from itertools import product
from pathlib import Path

import yaml


EXPECTED = {
    "duplicates": {"kept", "removed"},
    "destination_port": {"included", "dropped"},
    "split": {"random", "group"},
    "imbalance": {"class_weights", "smote"},
}


def _validate_grid(grid):
    if not isinstance(grid, dict) or not isinstance(grid.get("factors"), dict):
        raise ValueError("Grid must define a factors mapping")
    for factor, allowed in EXPECTED.items():
        values = grid["factors"].get(factor)
        if not isinstance(values, list) or set(values) != allowed or len(values) != len(allowed):
            raise ValueError(f"Invalid levels for factor {factor}: expected {sorted(allowed)}")
    if set(grid.get("models", [])) != {"rf", "xgb"} or len(grid["models"]) != 2:
        raise ValueError("models must contain rf and xgb exactly once")
    if not grid.get("seeds") or any(not isinstance(seed, int) for seed in grid["seeds"]):
        raise ValueError("seeds must be a non-empty list of integers")


def load_grid(path):
    """Load a YAML grid and validate its factor/model/seed levels."""
    with Path(path).open(encoding="utf-8") as stream:
        grid = yaml.safe_load(stream)
    _validate_grid(grid)
    return grid


def expand_grid(grid):
    """Expand factorial settings into uniquely named model-run dictionaries."""
    _validate_grid(grid)
    factors = grid["factors"]
    runs = []
    for duplicates, port, split, imbalance, model in product(
        factors["duplicates"], factors["destination_port"], factors["split"],
        factors["imbalance"], grid["models"],
    ):
        name = f"dup_{duplicates}_port_{port}_{split}_{imbalance}_{model}"
        runs.append({
            "name": name, "duplicates": duplicates, "destination_port": port,
            "split": split, "imbalance": imbalance, "model": model,
            "seeds": list(grid["seeds"]), "subsample": grid.get("subsample"),
            "shap": dict(grid.get("shap", {})),
            "rf": dict(grid.get("rf", {})),
        })
    return runs


def select_runs(runs, models=None, imbalance=None):
    """Filter run dictionaries by optional model and imbalance choices."""
    selected = list(runs)
    if models is not None:
        model_set = {models} if isinstance(models, str) else set(models)
        selected = [run for run in selected if run["model"] in model_set]
    if imbalance is not None:
        imbalance_set = {imbalance} if isinstance(imbalance, str) else set(imbalance)
        selected = [run for run in selected if run["imbalance"] in imbalance_set]
    return selected
