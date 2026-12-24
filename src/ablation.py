"""Cluster ablation for artefact criterion (ii): retrain the fully controlled cell without a cluster."""

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import metrics
from headline_analysis import bootstrap_equivalence
from sweep import XGB_DEFAULTS


def ablated_columns(columns, clusters, cluster_id):
    """Columns without the members of one cluster; clusters is a table with feature and cluster."""
    members = set(clusters.loc[clusters["cluster"] == cluster_id, "feature"])
    if not members:
        raise ValueError(f"Unknown cluster {cluster_id}")
    removed = [c for c in columns if c in members]
    if not removed:
        raise ValueError(f"Cluster {cluster_id} has no features among the model columns")
    kept = [c for c in columns if c not in members]
    if not kept:
        raise ValueError("Ablation would remove every feature")
    return kept, removed


def fit_and_score(X, y_binary, columns, train_idx, test_idx, model_name, seed, settings):
    """Fit one model on the training rows and score it on T (no explanations)."""
    if model_name not in ("rf", "xgb"):
        raise ValueError(f"Unsupported model: {model_name}")
    positions = [X.columns.get_loc(c) for c in columns]
    X_train, y_train = X.iloc[train_idx, positions], y_binary[train_idx]
    X_test, y_test = X.iloc[test_idx, positions], y_binary[test_idx]
    if model_name == "rf":
        model = RandomForestClassifier(n_estimators=settings["n_estimators"],
                                       class_weight=settings["class_weight"], n_jobs=-1,
                                       random_state=seed)
    else:
        weight = float((y_train == 0).sum() / (y_train == 1).sum())
        model = XGBClassifier(**{**XGB_DEFAULTS, **settings.get("xgb", {})}, scale_pos_weight=weight,
                              n_jobs=-1, random_state=seed, eval_metric="logloss")
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    scores = metrics.compute_metrics(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    return scores, fit_seconds


def loss_summary(losses_pp, margin_pp, n_boot=10000):
    """Mean macro-F1 loss (percentage points) with a 90% bootstrap interval; (ii) holds if mean < margin."""
    result = bootstrap_equivalence(np.asarray(losses_pp, dtype=float), margin_pp, n_boot=n_boot)
    return {"mean_loss_pp": result["mean"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
            "n": result["n"], "criterion_ii_holds": bool(result["mean"] < margin_pp)}