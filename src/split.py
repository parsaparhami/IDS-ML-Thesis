"""Train, validation, and test splitting utilities."""

import logging

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


LOGGER = logging.getLogger(__name__)


def _validate(y, groups=None):
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if groups is not None:
        group_values = np.asarray(groups, dtype=object)
        if group_values.ndim != 1:
            raise ValueError("groups must be one-dimensional")
        if len(labels) != len(group_values):
            raise ValueError("y and groups must have the same length")
    return labels, None if groups is None else group_values


def audit_overlap(groups, split):
    """Return distinct group counts shared by each pair of split sets."""
    group_values = np.asarray(groups, dtype=object)
    if group_values.ndim != 1:
        raise ValueError("groups must be one-dimensional")
    sets = {name: set(group_values[split[name]].tolist()) for name in ("train", "val", "test")}
    return {
        "train_test": len(sets["train"] & sets["test"]),
        "train_val": len(sets["train"] & sets["val"]),
        "val_test": len(sets["val"] & sets["test"]),
    }


def random_stratified_split(y, seed, groups=None):
    """Return approximate 60/20/20 stratified row-index splits."""
    labels, group_values = _validate(y, groups)
    indices = np.arange(len(labels))
    remainder, test = train_test_split(
        indices, test_size=0.20, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        remainder, test_size=0.25, random_state=seed, stratify=labels[remainder]
    )
    split = {"train": train, "val": val, "test": test}
    if group_values is not None:
        LOGGER.info("Random split group overlap: %s", audit_overlap(group_values, split))
    return split


def group_split(y, groups, seed):
    """Return approximate 60/20/20 stratified group row-index splits."""
    labels, group_values = _validate(y, groups)
    indices = np.arange(len(labels))
    test_train = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    )
    remainder, test = next(test_train.split(indices, labels, group_values))
    validation_train = StratifiedGroupKFold(
        n_splits=4, shuffle=True, random_state=seed
    )
    train_local, val_local = next(
        validation_train.split(remainder, labels[remainder], group_values[remainder])
    )
    split = {
        "train": remainder[train_local],
        "val": remainder[val_local],
        "test": test,
    }
    overlap = audit_overlap(group_values, split)
    if any(overlap.values()):
        raise ValueError(f"Group overlap detected: {overlap}")
    return split
