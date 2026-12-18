"""Population preparation and validated split-index caching."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from split import audit_overlap, group_split, random_stratified_split


def _fingerprint(X, y, groups):
    digest = hashlib.sha256()
    digest.update(json.dumps([str(name) for name in X.columns], ensure_ascii=False).encode())
    for frame in (X, pd.DataFrame({"label": np.asarray(y)}),
                  pd.DataFrame({"group": list(np.asarray(groups, dtype=object))})):
        hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        digest.update(hashed.tobytes())
    return digest.hexdigest()


def build_population(X, y, groups, duplicates, destination_port, subsample, seed):
    """Apply feature choice, duplicate policy, then aligned stratified subsampling."""
    if duplicates not in {"kept", "removed"}:
        raise ValueError("duplicates must be 'kept' or 'removed'")
    if destination_port not in {"included", "dropped"}:
        raise ValueError("destination_port must be 'included' or 'dropped'")
    X, y, groups = X.copy(), y.copy(), groups.copy()
    rows_before = len(y)
    if len(X) != len(y) or len(groups) != len(y):
        raise ValueError("X, y, and groups must have equal row counts")
    if destination_port == "dropped":
        if "Destination Port" not in X.columns:
            raise ValueError("Destination Port is required to apply the dropped-port condition")
        X = X.drop(columns=["Destination Port"])
    if duplicates == "removed":
        key = X.copy()
        key["__duplicate_label__"] = np.asarray(y)
        keep = ~key.duplicated(keep="first").to_numpy()
        X, y, groups = (part.iloc[keep].reset_index(drop=True) for part in (X, y, groups))
    rows_after_duplicates = len(y)
    if subsample is not None:
        if subsample < 1 or subsample > len(y):
            raise ValueError("subsample must be between 1 and available rows")
        selected, _ = train_test_split(
            np.arange(len(y)), train_size=subsample, stratify=y, random_state=seed
        )
        X, y, groups = (part.iloc[selected].reset_index(drop=True) for part in (X, y, groups))
    info = {
        "rows_before": int(rows_before),
        "rows_after_duplicate_removal": int(rows_after_duplicates),
        "rows_after_subsample": int(len(y)),
        "n_features": int(X.shape[1]),
        "fingerprint": _fingerprint(X, y, groups),
    }
    return X, y, groups, info


def _validate_indices(split, groups, split_kind):
    n_rows = len(groups)
    names = ("train", "val", "test")
    indices = []
    for name in names:
        values = np.asarray(split[name])
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Cached {name} indices must be a 1-D integer array")
        if ((values < 0) | (values >= n_rows)).any():
            raise ValueError(f"Cached {name} indices are out of range")
        if len(np.unique(values)) != len(values):
            raise ValueError(f"Cached {name} indices contain duplicates")
        indices.append(values)
    combined = np.concatenate(indices)
    if len(combined) != n_rows or len(np.unique(combined)) != n_rows:
        raise ValueError("Split partitions must be disjoint and cover every row")
    overlap = audit_overlap(groups, split)
    if split_kind == "group" and any(overlap.values()):
        raise ValueError(f"Group split contains group overlap: {overlap}")
    return overlap


def get_split(population, split_kind, seed, cache_dir, key_fields, overwrite=False):
    """Return validated split indices, creating or reusing a metadata-checked cache."""
    X, y, groups, info = population
    if split_kind not in {"group", "random"}:
        raise ValueError("split_kind must be 'group' or 'random'")
    key = dict(key_fields)
    key.setdefault("split", split_kind)
    key.setdefault("seed", int(seed))
    filename = "_".join(f"{field}-{key[field]}" for field in sorted(key))
    cache_dir = Path(cache_dir)
    npz_path = cache_dir / f"{filename}.npz"
    json_path = cache_dir / f"{filename}.json"
    expected = {
        "key_fields": key, "fingerprint": info["fingerprint"],
        "partition_sizes": None, "overlap": None,
        "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
    }
    existing = npz_path.exists() or json_path.exists()
    if existing and not overwrite:
        if not (npz_path.exists() and json_path.exists()):
            raise ValueError("Incomplete split cache; use overwrite=True to replace it")
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        for field in ("key_fields", "fingerprint", "numpy_version", "sklearn_version"):
            if metadata.get(field) != expected[field]:
                raise ValueError(f"Split cache metadata mismatch: {field}")
        try:
            with np.load(npz_path, allow_pickle=False) as stored:
                split = {name: stored[name] for name in ("train", "val", "test")}
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"Invalid split cache file: {error}") from error
        overlap = _validate_indices(split, groups, split_kind)
        actual_meta = {
            **expected,
            "partition_sizes": {name: int(len(split[name])) for name in split},
            "overlap": overlap,
        }
        if metadata != actual_meta:
            raise ValueError("Split cache metadata does not match cached indices")
        return split

    if split_kind == "group":
        split = group_split(y, groups, seed)
    else:
        split = random_stratified_split(y, seed, groups)
    overlap = _validate_indices(split, groups, split_kind)
    metadata = {
        **expected,
        "partition_sizes": {name: int(len(split[name])) for name in split},
        "overlap": overlap,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **split)
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return split
