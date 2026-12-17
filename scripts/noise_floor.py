"""Measure within-configuration SHAP ranking stability."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
import explain
import metrics
from split import audit_overlap, group_split
from stability import pairwise_stability, summarize


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/ref_rf_group.yaml"))
    parser.add_argument("--subsample", type=int, default=500000)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--background-n", type=int, default=100)
    parser.add_argument("--explain-n", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path("results/noise_floor"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def fingerprint(labels, groups):
    digest = hashlib.sha256()
    for array in (np.asarray(labels), np.asarray(groups, dtype=object)):
        digest.update(pd.util.hash_pandas_object(pd.Series(list(array)), index=False).to_numpy().tobytes())
    return digest.hexdigest()


def json_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    args = arguments()
    config_path = args.config if args.config.is_absolute() else PROJECT_DIR / args.config
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_DIR / args.out_dir
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("model") != "random_forest":
        raise ValueError("Config must describe a random_forest model")
    if config.get("split") != "group":
        raise ValueError("Noise floor requires the configured group split")
    if args.repeats < 2:
        raise ValueError("repeats must be at least 2 to summarize pairwise variation")

    print("Loading data")
    X, y, groups = data.load(
        PROJECT_DIR / "data" / "processed" / "identified_flows.parquet",
        include_destination_port=config["include_destination_port"],
    )
    if config.get("remove_duplicates", False):
        duplicate_frame = X.copy()
        duplicate_frame["__label_for_duplicate_check__"] = y.to_numpy()
        keep = ~duplicate_frame.duplicated(keep="first").to_numpy()
        X, y, groups = (part.iloc[keep].reset_index(drop=True) for part in (X, y, groups))
    rows_after_duplicates = len(y)

    if args.subsample > len(y):
        raise ValueError(f"Requested subsample {args.subsample} exceeds {len(y)} available rows")
    selected, _ = train_test_split(
        np.arange(len(y)), train_size=args.subsample, stratify=y,
        random_state=args.split_seed,
    )
    X, y, groups = (part.iloc[selected].reset_index(drop=True) for part in (X, y, groups))
    sampled_labels = metrics.binarize_labels(y)
    split_fingerprint = fingerprint(sampled_labels, groups)

    print("Creating or validating cached group split")
    split = group_split(y, groups, args.split_seed)
    overlap = audit_overlap(groups, split)
    if any(overlap.values()):
        raise ValueError(f"Cached split cannot have group overlap: {overlap}")
    sizes = {part: int(len(indices)) for part, indices in split.items()}
    split_meta = {
        "config_name": config["name"], "config": config,
        "split_seed": args.split_seed, "requested_subsample_size": args.subsample,
        "actual_subsample_size": int(len(y)), "rows_after_duplicate_removal": rows_after_duplicates,
        "partition_sizes": sizes, "fingerprint": split_fingerprint,
    }
    split_path = out_dir / "split_indices.npz"
    meta_path = out_dir / "split_meta.json"
    if split_path.exists() or meta_path.exists():
        if not (split_path.exists() and meta_path.exists()):
            if not args.overwrite:
                raise ValueError("Incomplete split cache; rerun with --overwrite to replace it")
        else:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if old_meta != split_meta and not args.overwrite:
                raise ValueError("Split cache settings or data fingerprint differ; use --overwrite")
            if old_meta == split_meta:
                with np.load(split_path) as saved:
                    split = {part: saved[part].astype(int) for part in ("train", "val", "test")}
    if not split_path.exists() or not meta_path.exists() or args.overwrite or not split_path.exists():
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(split_path, **split)
        json_write(meta_path, split_meta)
    all_indices = []
    for part in ("train", "val", "test"):
        indices = split[part]
        if indices.ndim != 1 or ((indices < 0) | (indices >= len(y))).any():
            raise ValueError(f"Invalid cached indices in {part}")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate cached indices in {part}")
        all_indices.extend(indices.tolist())
    if len(all_indices) != len(y) or len(set(all_indices)) != len(y):
        raise ValueError("Cached partitions must be disjoint and cover every sampled row")
    overlap = audit_overlap(groups, split)
    if any(overlap.values()):
        raise ValueError(f"Cached split has group overlap: {overlap}")

    train_idx, val_idx = split["train"], split["val"]
    X_train, binary_train = X.iloc[train_idx], sampled_labels[train_idx]
    X_val, binary_val = X.iloc[val_idx], sampled_labels[val_idx]
    fixed_bg = explain.draw_background(X_train, args.background_n, args.split_seed)
    fixed_exp_idx = explain.stratified_sample_indices(binary_val, args.explain_n, args.split_seed)
    fixed_exp = X_val.iloc[fixed_exp_idx]

    reference = RandomForestClassifier(
        n_estimators=config["n_estimators"], class_weight=config["class_weight"],
        n_jobs=-1, random_state=args.split_seed,
    )
    reference.fit(X_train, binary_train)
    if list(reference.classes_) != [0, 1]:
        raise ValueError(f"Expected model classes [0, 1], got {list(reference.classes_)}")

    specs = [
        ("a_training_seed", "training", "fixed"),
        ("b_background", "reference", "background_varies"),
        ("c_explanation", "reference", "explanation_varies"),
    ]
    timings = {}
    for source, model_mode, sample_mode in specs:
        source_dir = out_dir / source
        source_dir.mkdir(parents=True, exist_ok=True)
        for repeat in range(args.repeats):
            model_seed = 100 + repeat if model_mode == "training" else args.split_seed
            bg_seed = 200 + repeat if sample_mode == "background_varies" else args.split_seed
            exp_seed = 300 + repeat if sample_mode == "explanation_varies" else args.split_seed
            csv_path = source_dir / f"run_{repeat}.csv"
            sidecar_path = source_dir / f"run_{repeat}.json"
            run_settings = {
                "source": source, "r": repeat, "model_seed": model_seed,
                "background_seed": bg_seed, "explain_seed": exp_seed,
                "config": config, "split_fingerprint": split_fingerprint,
                "background_n": args.background_n, "explain_n": args.explain_n,
                "model_output": "probability", "feature_perturbation": "interventional",
            }
            if csv_path.exists() and sidecar_path.exists() and not args.overwrite:
                saved = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if any(saved.get(key) != value for key, value in run_settings.items()):
                    raise ValueError(f"Run settings changed for {csv_path}; use --overwrite")
                timings[f"{source}/run_{repeat}"] = {
                    key: saved[key] for key in (
                        "fit_seconds", "background_sampling_seconds",
                        "explanation_sampling_seconds", "shap_seconds",
                    )
                }
                print(f"{source} run {repeat}: reusing matching completed run")
                continue
            if (csv_path.exists() or sidecar_path.exists()) and not args.overwrite:
                raise ValueError(f"Incomplete existing run {source}/{repeat}; use --overwrite")

            fit_seconds = background_seconds = explanation_seconds = 0.0
            if model_mode == "training":
                model = RandomForestClassifier(
                    n_estimators=config["n_estimators"], class_weight=config["class_weight"],
                    n_jobs=-1, random_state=model_seed,
                )
                started = time.perf_counter()
                model.fit(X_train, binary_train)
                fit_seconds = time.perf_counter() - started
            else:
                model = reference
            if sample_mode == "background_varies":
                started = time.perf_counter()
                background = explain.draw_background(X_train, args.background_n, bg_seed)
                background_seconds = time.perf_counter() - started
            else:
                background = fixed_bg
            if sample_mode == "explanation_varies":
                started = time.perf_counter()
                exp_idx = explain.stratified_sample_indices(binary_val, args.explain_n, exp_seed)
                X_explain = X_val.iloc[exp_idx]
                explanation_seconds = time.perf_counter() - started
            else:
                X_explain = fixed_exp
            started = time.perf_counter()
            values, expected_value = explain.shap_values_attack(model, background, X_explain)
            shap_seconds = time.perf_counter() - started
            ranking = explain.mean_abs_shap_ranking(values, list(X_explain.columns))
            ranking.to_csv(csv_path, index=False)
            run_meta = {
                **run_settings,
                "actual_background_n": int(len(background)),
                "actual_explanation_n": int(len(X_explain)),
                "expected_value": float(expected_value),
                "fit_seconds": float(fit_seconds),
                "background_sampling_seconds": float(background_seconds),
                "explanation_sampling_seconds": float(explanation_seconds),
                "shap_seconds": float(shap_seconds),
            }
            json_write(sidecar_path, run_meta)
            timings[f"{source}/run_{repeat}"] = {
                key: run_meta[key] for key in (
                    "fit_seconds", "background_sampling_seconds",
                    "explanation_sampling_seconds", "shap_seconds",
                )
            }
            print(f"{source} run {repeat}: {time.perf_counter() - started:.2f}s total")

        expected_paths = [source_dir / f"run_{repeat}.csv" for repeat in range(args.repeats)]
        sidecars = [source_dir / f"run_{repeat}.json" for repeat in range(args.repeats)]
        if all(path.exists() for path in expected_paths + sidecars):
            rankings = [pd.read_csv(path) for path in expected_paths]
            pairs = pairwise_stability(rankings)
            pairs.to_csv(out_dir / f"{source}_pairs.csv", index=False)
            timings[source] = summarize(pairs)

    summary = {
        "settings": {
            "config": config, "split_seed": args.split_seed,
            "requested_subsample_size": args.subsample, "actual_subsample_size": int(len(y)),
            "background_n": int(len(fixed_bg)), "explain_n": int(len(fixed_exp)),
            "repeats": args.repeats, "split_fingerprint": split_fingerprint,
        },
        "sources": {}, "timings_seconds": timings,
    }
    for source, _, _ in specs:
        pair_path = out_dir / f"{source}_pairs.csv"
        if pair_path.exists():
            summary["sources"][source] = summarize(pd.read_csv(pair_path))
    json_write(out_dir / "summary.json", summary)
    print("Source              Spearman mean   Kendall mean   Top-k Jaccard mean")
    for source, measures in summary["sources"].items():
        print(f"{source:<20} {measures['spearman']['mean']:.4f}          "
              f"{measures['kendall']['mean']:.4f}          {measures['top_k_jaccard']['mean']:.4f}")


if __name__ == "__main__":
    main()
