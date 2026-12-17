"""Evaluation metrics for binary and multiclass intrusion detection."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_curve,
)


def binarize_labels(y) -> np.ndarray:
    """Map BENIGN labels to 0 and every other label to 1."""
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y must be one-dimensional")
    return np.asarray([
        0 if str(label).strip().casefold() == "benign" else 1
        for label in labels
    ], dtype=int)


def _validate_binary(y_true, y_pred=None, y_score=None):
    truth = np.asarray(y_true)
    if truth.ndim != 1:
        raise ValueError("y_true must be one-dimensional")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    prediction = None if y_pred is None else np.asarray(y_pred)
    if prediction is not None:
        if prediction.ndim != 1 or len(prediction) != len(truth):
            raise ValueError("y_pred must be one-dimensional and match y_true length")
        if not np.isin(prediction, [0, 1]).all():
            raise ValueError("y_pred must contain only 0 and 1")
    score = None if y_score is None else np.asarray(y_score)
    if score is not None:
        if score.ndim != 1 or len(score) != len(truth):
            raise ValueError("y_score must be one-dimensional and match y_true length")
        try:
            score = score.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("y_score must be numeric") from error
        if not np.isfinite(score).all():
            raise ValueError("y_score must contain only finite values")
    return truth, prediction, score


def fpr_at_tpr(y_true, y_score, target_tpr=0.95) -> float:
    """Return the lowest FPR reaching target TPR from the ROC curve."""
    if not 0 < target_tpr <= 1:
        raise ValueError("target_tpr must be in (0, 1]")
    truth, _, score = _validate_binary(y_true, y_score=y_score)
    if not np.any(truth == 1) or not np.any(truth == 0):
        raise ValueError("y_true must contain at least one positive and one negative")
    false_positive_rate, true_positive_rate, _ = roc_curve(truth, score, drop_intermediate=False)
    return float(false_positive_rate[true_positive_rate >= target_tpr].min())


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """Compute JSON-safe binary metrics. Average Precision is not trapezoidal PR-AUC."""
    truth, prediction, score = _validate_binary(y_true, y_pred, y_score)
    if not np.any(truth == 1) or not np.any(truth == 0):
        raise ValueError("y_true must contain at least one positive and one negative")
    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    return {
        "macro_f1": float(f1_score(truth, prediction, average="macro", labels=[0, 1], zero_division=0)),
        "average_precision": float(average_precision_score(truth, score)),
        "fpr_at_tpr95": fpr_at_tpr(truth, score, target_tpr=0.95),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def macro_f1_multiclass(y_true, y_pred, labels) -> float:
    """Return macro-F1 over the explicitly supplied class labels."""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.ndim != 1 or prediction.ndim != 1 or len(truth) != len(prediction):
        raise ValueError("y_true and y_pred must be one-dimensional and equal length")
    return float(f1_score(truth, prediction, average="macro", labels=list(labels), zero_division=0))
