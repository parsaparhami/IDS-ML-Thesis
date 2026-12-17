"""Sampling and SHAP explanation helpers for intrusion classifiers."""

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split


def stratified_sample_indices(labels, n, seed) -> np.ndarray:
    """Return sorted positional indices for a deterministic stratified sample."""
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if n < 1:
        raise ValueError("n must be at least 1")
    if n >= len(values):
        return np.arange(len(values), dtype=int)
    try:
        selected, _ = train_test_split(
            np.arange(len(values)), train_size=n, stratify=values,
            random_state=seed,
        )
    except ValueError as error:
        raise ValueError(f"Stratified sampling is impossible: {error}") from error
    return np.sort(selected.astype(int))


def draw_background(X_train: pd.DataFrame, n: int, seed) -> pd.DataFrame:
    """Return a deterministic copy of up to n training rows, sampled without replacement."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if len(X_train) == 0:
        raise ValueError("X_train must not be empty")
    if n >= len(X_train):
        return X_train.copy()
    return X_train.sample(n=n, replace=False, random_state=seed).copy()


def shap_values_attack(model, background: pd.DataFrame, X_explain: pd.DataFrame):
    """Return class-1 SHAP values and expected value for an interventional tree explanation."""
    if background.empty or X_explain.empty:
        raise ValueError("background and X_explain must be non-empty")
    if list(background.columns) != list(X_explain.columns):
        raise ValueError("background and X_explain must have identical ordered columns")
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain label 1")
    class_index = classes.index(1)
    explainer = shap.TreeExplainer(
        model, data=background, feature_perturbation="interventional",
        model_output="probability",
    )
    raw_values = explainer.shap_values(X_explain)
    if isinstance(raw_values, list):
        if class_index >= len(raw_values):
            raise ValueError("SHAP returned too few per-class value arrays")
        values = np.asarray(raw_values[class_index])
    else:
        values = np.asarray(raw_values)
        if values.ndim == 3:
            if values.shape[2] <= class_index:
                raise ValueError("SHAP returned too few class values")
            values = values[:, :, class_index]
        elif values.ndim != 2:
            raise ValueError(f"Unexpected SHAP values shape: {values.shape}")
    if values.ndim != 2 or values.shape != (len(X_explain), len(X_explain.columns)):
        raise ValueError(f"Unexpected class-1 SHAP values shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("SHAP values contain non-finite values")

    expected = np.asarray(explainer.expected_value)
    if expected.ndim == 0:
        expected_value = float(expected)
    elif expected.ndim == 1 and class_index < len(expected):
        expected_value = float(expected[class_index])
    else:
        raise ValueError(f"Unexpected SHAP expected value shape: {expected.shape}")
    if not np.isfinite(expected_value):
        raise ValueError("SHAP expected value is non-finite")
    return values, expected_value


def mean_abs_shap_ranking(shap_values, feature_names) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value, preserving feature order for ties."""
    values = np.asarray(shap_values)
    names = list(feature_names)
    if values.ndim != 2:
        raise ValueError("shap_values must be two-dimensional")
    if values.shape[1] != len(names):
        raise ValueError("SHAP width must match feature_names length")
    if not np.isfinite(values).all():
        raise ValueError("shap_values must contain only finite values")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must not contain duplicates")
    importance = np.mean(np.abs(values), axis=0)
    order = np.argsort(-importance, kind="stable")
    return pd.DataFrame({
        "feature": [names[index] for index in order],
        "mean_abs_shap": [float(importance[index]) for index in order],
        "rank": np.arange(1, len(names) + 1, dtype=int),
    })
