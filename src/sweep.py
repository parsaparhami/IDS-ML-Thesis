"""Execute one supported factorial sweep run."""

import platform
import time

import numpy as np
import pandas as pd
import sklearn
import shap
from sklearn.ensemble import RandomForestClassifier

import explain
import metrics
from split import audit_overlap


def run_one(population, split, run, seed, settings):
    """Fit, evaluate, and explain one RF class-weight run without touching test rows."""
    if run["imbalance"] == "smote":
        raise NotImplementedError("SMOTE not implemented yet")
    if run["model"] == "xgb":
        raise NotImplementedError("XGBoost not implemented yet")
    if run["model"] != "rf":
        raise ValueError(f"Unsupported model: {run['model']}")
    X, y, groups, info = population
    binary_y = metrics.binarize_labels(y)
    train_idx, val_idx = split["train"], split["val"]
    model = RandomForestClassifier(
        n_estimators=settings["n_estimators"],
        class_weight=settings["class_weight"], n_jobs=-1, random_state=seed,
    )
    started = time.perf_counter()
    model.fit(X.iloc[train_idx], binary_y[train_idx])
    fit_seconds = time.perf_counter() - started
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Expected model classes [0, 1], got {list(model.classes_)}")

    started = time.perf_counter()
    y_pred = model.predict(X.iloc[val_idx])
    y_score = model.predict_proba(X.iloc[val_idx])[:, 1]
    run_metrics = metrics.compute_metrics(binary_y[val_idx], y_pred, y_score)
    inference_seconds = time.perf_counter() - started

    X_train = X.iloc[train_idx]
    background = explain.draw_background(X_train, settings["background_n"], seed)
    bg_positions = [int(i) for i in background.index]
    X_val = X.iloc[val_idx]
    val_binary = binary_y[val_idx]
    selected = explain.stratified_sample_indices(val_binary, settings["explain_n"], seed)
    X_explain = X_val.iloc[selected]
    explain_positions = [int(i) for i in X_explain.index]
    started = time.perf_counter()
    shap_values, expected_value = explain.shap_values_attack(model, background, X_explain)
    shap_seconds = time.perf_counter() - started
    ranking = explain.mean_abs_shap_ranking(shap_values, list(X_explain.columns))

    overlap = audit_overlap(groups, split)
    result = {
        "name": run["name"], "duplicates": run["duplicates"],
        "destination_port": run["destination_port"], "split": run["split"],
        "imbalance": run["imbalance"], "model": run["model"], "seed": int(seed),
        "population": {key: info[key] for key in (
            "rows_before", "rows_after_duplicate_removal", "rows_after_subsample",
            "n_features", "fingerprint",
        )},
        "train_size": int(len(train_idx)), "val_size": int(len(val_idx)),
        "test_size": int(len(split["test"])), "overlap": overlap,
        "metrics": run_metrics, "background_n": int(len(background)),
        "explain_n": int(len(X_explain)), "background_indices": bg_positions,
        "explanation_indices": explain_positions,
        "fit_seconds": float(fit_seconds), "inference_seconds": float(inference_seconds),
        "shap_seconds": float(shap_seconds), "expected_value": float(expected_value),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "shap": shap.__version__},
    }
    return result, ranking


def validate_resume(existing, expected, overwrite=False):
    """Accept only matching run identity/settings, unless overwrite is enabled."""
    fields = ("name", "duplicates", "destination_port", "split", "imbalance",
              "model", "seed", "population", "settings")
    if all(existing.get(field) == expected.get(field) for field in fields):
        return True
    if overwrite:
        return False
    raise ValueError("Existing sweep result does not match current run settings")
