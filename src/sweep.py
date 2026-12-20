"""Execute one supported factorial sweep run."""

import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import explain
import metrics
from feature_clusters import PORT, cluster_attribution
from resample import smote_resample
from split import audit_overlap

XGB_DEFAULTS = {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1, "tree_method": "hist"}
DEFAULT_CLUSTERS = Path(__file__).resolve().parent.parent / "results" / "analysis" / "feature_clusters.csv"


def _exact_cluster_attribution(shap_values, feature_names, settings):
    """Exact cluster attribution as a dict, or None when no matching cluster table exists."""
    path = Path(settings.get("clusters_path", DEFAULT_CLUSTERS))
    if not path.exists():
        return None
    clusters = pd.read_csv(path)
    known = set(clusters["feature"]) | {PORT}
    if not any(name in known for name in feature_names):
        return None
    table = cluster_attribution(shap_values, feature_names, clusters)
    return {row.feature: float(row.mean_abs_shap) for row in table.itertuples()}


def run_one(population, split, run, seed, settings):
    """Fit, evaluate, and explain one RF class-weight run without touching test rows."""
    if run["model"] not in ("rf", "xgb"):
        raise ValueError(f"Unsupported model: {run['model']}")
    X, y, groups, info = population
    binary_y = metrics.binarize_labels(y)
    train_idx, val_idx = split["train"], split["val"]
    X_train_real = X.iloc[train_idx]
    y_train_real = binary_y[train_idx]
    smote_info = None
    if run["imbalance"] == "smote":
        X_fit, y_fit, smote_info = smote_resample(X_train_real, y_train_real, seed)
        class_weight, positive_weight = None, 1.0
    else:
        X_fit, y_fit, class_weight = X_train_real, y_train_real, settings["class_weight"]
        positive_weight = float((y_train_real == 0).sum() / (y_train_real == 1).sum())
    if run["model"] == "rf":
        model = RandomForestClassifier(
            n_estimators=settings["n_estimators"],
            class_weight=class_weight, n_jobs=-1, random_state=seed,
        )
        model_params = {"n_estimators": int(settings["n_estimators"]), "class_weight": class_weight}
    else:
        params = {**XGB_DEFAULTS, **settings.get("xgb", {})}
        model = XGBClassifier(**params, scale_pos_weight=positive_weight, n_jobs=-1,
                              random_state=seed, eval_metric="logloss")
        model_params = {**params, "scale_pos_weight": positive_weight}
    started = time.perf_counter()
    model.fit(X_fit, y_fit)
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
    cluster_exact = _exact_cluster_attribution(shap_values, list(X_explain.columns), settings)

    overlap = audit_overlap(groups, split)
    result = {
        "name": run["name"], "duplicates": run["duplicates"],
        "destination_port": run["destination_port"], "split": run["split"],
        "imbalance": run["imbalance"], "model": run["model"], "seed": int(seed),
        "smote": smote_info,
        "model_params": model_params,
        "cluster_attribution": cluster_exact,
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