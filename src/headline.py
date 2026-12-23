"""Headline design (pre-registration Amendment 5): common leakage-free test set per seed, five cells."""

import hashlib
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

import explain
import metrics
from sweep import XGB_DEFAULTS, _exact_cluster_attribution

PORT = "Destination Port"
CELLS = {
    "C0": {"duplicates": "kept", "destination_port": "included", "split": "random"},
    "C1": {"duplicates": "removed", "destination_port": "included", "split": "random"},
    "C2": {"duplicates": "kept", "destination_port": "dropped", "split": "random"},
    "C3": {"duplicates": "kept", "destination_port": "included", "split": "group"},
    "C4": {"duplicates": "removed", "destination_port": "dropped", "split": "group"},
    "C5": {"duplicates": "removed", "destination_port": "included", "split": "group"},
}


def row_hashes(X, y_codes, drop_port):
    """64-bit hash of every row's features (optionally without the port) and label."""
    frame = X.drop(columns=[PORT]) if drop_port and PORT in X.columns else X
    feature_hash = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    label_hash = pd.util.hash_pandas_object(pd.Series(np.asarray(y_codes)), index=False).to_numpy()
    with np.errstate(over="ignore"):
        return feature_hash ^ (label_hash * np.uint64(1099511628211))


def stratification_labels(codes, min_count=4):
    """Class codes for stratification; classes with fewer than min_count rows are merged."""
    codes = np.asarray(codes).copy()
    values, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    rare = counts[inverse] < min_count
    if rare.any():
        codes[rare] = -1
        if rare.sum() < 2:
            codes[rare] = values[np.argmax(counts)]
    return codes


def make_test_set(y_codes, groups_codes, hashes_no_port, seed, fraction=0.2):
    """Common test set T: group holdout of the population deduplicated without the port."""
    base = np.flatnonzero(~pd.Series(hashes_no_port).duplicated().to_numpy())
    splitter = StratifiedGroupKFold(n_splits=int(round(1 / fraction)), shuffle=True, random_state=seed)
    labels = stratification_labels(np.asarray(y_codes)[base])
    _, test_local = next(splitter.split(base, labels, np.asarray(groups_codes)[base]))
    return np.sort(base[test_local])


def build_cell_pool(cell, groups_codes, hashes_cell, test_idx):
    """Rows available to a cell: outside T's groups; duplicates removed also drops copies of T rows."""
    groups_codes = np.asarray(groups_codes)
    mask = ~np.isin(groups_codes, np.unique(groups_codes[test_idx]))
    if cell["duplicates"] == "removed":
        mask &= ~np.isin(hashes_cell, hashes_cell[test_idx])
        idx = np.flatnonzero(mask)
        return idx[~pd.Series(hashes_cell[idx]).duplicated().to_numpy()]
    return np.flatnonzero(mask)


def split_pool(pool_idx, y_codes, groups_codes, kind, seed, val_fraction=0.25):
    """Train/validation split of a cell's pool by the cell's own protocol (original row ids)."""
    labels = stratification_labels(np.asarray(y_codes)[pool_idx])
    if kind == "random":
        train_local, val_local = train_test_split(
            np.arange(len(pool_idx)), test_size=val_fraction, stratify=labels, random_state=seed)
    elif kind == "group":
        splitter = StratifiedGroupKFold(n_splits=int(round(1 / val_fraction)), shuffle=True,
                                        random_state=seed)
        train_local, val_local = next(splitter.split(pool_idx, labels, np.asarray(groups_codes)[pool_idx]))
    else:
        raise ValueError("kind must be 'random' or 'group'")
    return np.sort(pool_idx[train_local]), np.sort(pool_idx[val_local])


def group_overlap(groups_codes, first, second):
    groups_codes = np.asarray(groups_codes)
    return int(len(np.intersect1d(np.unique(groups_codes[first]), np.unique(groups_codes[second]))))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run_cell_model(X, y_binary, groups_codes, cell_name, model_name, test_idx, explain_pos,
                   train_idx, val_idx, seed, settings, pool_size):
    """Fit one model of one cell, score it on its validation set and on T, explain rows of T."""
    cell = CELLS[cell_name]
    if model_name not in ("rf", "xgb"):
        raise ValueError(f"Unsupported model: {model_name}")
    columns = [c for c in X.columns if not (cell["destination_port"] == "dropped" and c == PORT)]
    positions = [X.columns.get_loc(c) for c in columns]
    X_train = X.iloc[train_idx, positions]
    y_train = y_binary[train_idx]
    X_val, y_val = X.iloc[val_idx, positions], y_binary[val_idx]
    X_test, y_test = X.iloc[test_idx, positions], y_binary[test_idx]
    positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    if model_name == "rf":
        model = RandomForestClassifier(n_estimators=settings["n_estimators"],
                                       class_weight=settings["class_weight"], n_jobs=-1,
                                       random_state=seed)
        params = {"n_estimators": int(settings["n_estimators"]), "class_weight": settings["class_weight"]}
    else:
        params = {**XGB_DEFAULTS, **settings.get("xgb", {})}
        model = XGBClassifier(**params, scale_pos_weight=positive_weight, n_jobs=-1,
                              random_state=seed, eval_metric="logloss")
        params = {**params, "scale_pos_weight": positive_weight}
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Expected model classes [0, 1], got {list(model.classes_)}")

    started = time.perf_counter()
    scores = {}
    for name, features, labels in (("val", X_val, y_val), ("test", X_test, y_test)):
        scores[name] = metrics.compute_metrics(labels, model.predict(features),
                                               model.predict_proba(features)[:, 1])
    evaluation_seconds = time.perf_counter() - started

    background = explain.draw_background(X_train, settings["background_n"], seed)
    X_explain = X_test.iloc[explain_pos]
    started = time.perf_counter()
    shap_values, expected_value = explain.shap_values_attack(model, background, X_explain)
    shap_seconds = time.perf_counter() - started
    ranking = explain.mean_abs_shap_ranking(shap_values, columns)
    cluster_exact = _exact_cluster_attribution(shap_values, columns, settings)
    explained_ids = np.asarray(test_idx)[explain_pos]
    result = {
        "cell": cell_name, **cell, "model": model_name, "seed": int(seed),
        "n_features": len(columns), "pool_rows": int(pool_size),
        "train_size": int(len(train_idx)), "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "overlap_groups": {"train_val": group_overlap(groups_codes, train_idx, val_idx),
                           "train_test": group_overlap(groups_codes, train_idx, test_idx),
                           "val_test": group_overlap(groups_codes, val_idx, test_idx)},
        "metrics_test": scores["test"], "metrics_val": scores["val"],
        "test_set_digest": digest(test_idx), "explained_digest": digest(explained_ids),
        "explained_n": int(len(explained_ids)), "background_n": int(len(background)),
        "background_row_ids": [int(i) for i in background.index],
        "model_params": params, "cluster_attribution": cluster_exact,
        "fit_seconds": float(fit_seconds), "evaluation_seconds": float(evaluation_seconds),
        "shap_seconds": float(shap_seconds), "expected_value": float(expected_value),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "shap": shap.__version__},
    }
    return result, ranking


def validate_resume(existing, expected, overwrite=False):
    """Accept an existing headline result only if identity, settings and test set match."""
    fields = ("cell", "duplicates", "destination_port", "split", "model", "seed", "test_set_digest",
              "settings")
    if all(existing.get(field) == expected.get(field) for field in fields):
        return True
    if overwrite:
        return False
    raise ValueError("Existing headline result does not match the current settings")
