"""SMOTE oversampling of the training rows (binary labels), shared by every model."""

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler


def smote_resample(X_train, y_train, seed, k_neighbors=5):
    """Balance benign (0) and attack (1) training rows with SMOTE.

    Neighbours are searched in standardized space (scaler fitted on these training rows only);
    the synthetic rows are converted back to the original units and appended after the unchanged
    real rows. Fractional values in flag or count columns are kept as generated, not rounded.
    Returns (X_resampled, y_resampled, info) with X_resampled keeping the columns and dtypes of
    X_train.
    """
    labels = np.asarray(y_train)
    if labels.ndim != 1 or len(labels) != len(X_train):
        raise ValueError("y_train must be one-dimensional and match X_train")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_train must contain only 0 and 1")
    counts = {0: int((labels == 0).sum()), 1: int((labels == 1).sum())}
    minority = min(counts, key=counts.get)
    if counts[minority] <= k_neighbors:
        raise ValueError(f"Minority class has only {counts[minority]} rows; need more than {k_neighbors}")
    started = time.perf_counter()
    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train)
    sampler = SMOTE(sampling_strategy="auto", k_neighbors=k_neighbors, random_state=seed)
    scaled_resampled, y_resampled = sampler.fit_resample(scaled, labels)
    n_real = len(labels)
    if not np.array_equal(scaled_resampled[:n_real], scaled):
        raise RuntimeError("SMOTE did not keep the real rows first and unchanged")
    synthetic = scaler.inverse_transform(scaled_resampled[n_real:])
    synthetic = pd.DataFrame(synthetic, columns=X_train.columns).astype(X_train.dtypes.to_dict())
    X_resampled = pd.concat([X_train.reset_index(drop=True), synthetic], ignore_index=True)
    info = {
        "original_rows": int(n_real), "original_benign": counts[0], "original_attack": counts[1],
        "synthetic_rows": int(len(synthetic)), "final_rows": int(len(X_resampled)),
        "k_neighbors": int(k_neighbors), "smote_seconds": float(time.perf_counter() - started),
    }
    return X_resampled, np.asarray(y_resampled), info