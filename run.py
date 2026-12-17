"""Run one configured binary random-forest reference experiment."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
import metrics
from split import audit_overlap, group_split, random_stratified_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--subsample", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--background-n", type=int, default=100)
    parser.add_argument("--explain-n", type=int, default=1000)
    parser.add_argument("--background-seed", type=int)
    parser.add_argument("--explain-seed", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_DIR / args.config
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Config must contain a YAML mapping")
    if config.get("model") != "random_forest":
        raise ValueError("Only model: random_forest is supported")
    if config.get("split") not in {"group", "random"}:
        raise ValueError("split must be 'group' or 'random'")

    requested_subsample = args.subsample if args.subsample is not None else config.get("subsample_rows")
    name = config["name"]
    suffix = f"_sub{requested_subsample}" if requested_subsample is not None else ""
    output_path = PROJECT_DIR / "results" / "runs" / f"{name}_seed{args.seed}{suffix}.json"
    ranking_path = output_path.with_name(f"{output_path.stem}_shap_ranking.csv")
    if args.explain and not args.overwrite:
        existing = [path for path in (output_path, ranking_path) if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing output: {existing[0]}")

    print("Loading processed identified-flow data...")
    X, y, groups = data.load(
        PROJECT_DIR / "data" / "processed" / "identified_flows.parquet",
        include_destination_port=config["include_destination_port"],
    )

    rows_before_duplicates = len(y)
    rows_after_duplicates = rows_before_duplicates
    if config.get("remove_duplicates", False):
        label_column = "__label_for_duplicate_check__"
        duplicate_frame = X.copy()
        duplicate_frame[label_column] = y.to_numpy()
        keep_mask = ~duplicate_frame.duplicated(keep="first").to_numpy()
        X = X.iloc[keep_mask].reset_index(drop=True)
        y = y.iloc[keep_mask].reset_index(drop=True)
        groups = groups.iloc[keep_mask].reset_index(drop=True)
        rows_after_duplicates = len(y)
    print(f"Duplicate handling: {rows_before_duplicates:,} -> {rows_after_duplicates:,} rows")

    actual_subsample = None
    if requested_subsample is not None:
        if requested_subsample > len(y):
            raise ValueError(f"Requested subsample {requested_subsample} exceeds {len(y)} available rows")
        selected, _ = train_test_split(
            np.arange(len(y)), train_size=requested_subsample, stratify=y,
            random_state=args.seed,
        )
        X = X.iloc[selected].reset_index(drop=True)
        y = y.iloc[selected].reset_index(drop=True)
        groups = groups.iloc[selected].reset_index(drop=True)
        actual_subsample = len(selected)
    print(f"Subsample: requested={requested_subsample}, actual={actual_subsample}")

    print(f"Creating {config['split']} split...")
    if config["split"] == "group":
        split_indices = group_split(y, groups, args.seed)
    else:
        split_indices = random_stratified_split(y, args.seed, groups)
    overlap = audit_overlap(groups, split_indices)
    print(f"Group overlap: {overlap}")

    binary_y = metrics.binarize_labels(y)
    print("Fitting random forest on training rows...")
    model = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        class_weight=config["class_weight"],
        n_jobs=-1,
        random_state=args.seed,
    )
    train_indices = split_indices["train"]
    fit_started = time.perf_counter()
    model.fit(X.iloc[train_indices], binary_y[train_indices])
    fit_seconds = time.perf_counter() - fit_started
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Expected model classes [0, 1], got {list(model.classes_)}")

    print("Evaluating validation rows...")
    val_indices = split_indices["val"]
    inference_started = time.perf_counter()
    y_pred = model.predict(X.iloc[val_indices])
    y_score = model.predict_proba(X.iloc[val_indices])[:, 1]
    validation_metrics = metrics.compute_metrics(binary_y[val_indices], y_pred, y_score)
    inference_seconds = time.perf_counter() - inference_started

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing result: {output_path}")
    result = {
        "config": config,
        "seed": args.seed,
        "requested_subsample_rows": requested_subsample,
        "actual_subsample_rows": actual_subsample,
        "rows_before_duplicate_removal": rows_before_duplicates,
        "rows_after_duplicate_removal": rows_after_duplicates,
        "n_features": int(X.shape[1]),
        "include_destination_port": bool(config["include_destination_port"]),
        "train_size": int(len(split_indices["train"])),
        "val_size": int(len(split_indices["val"])),
        "test_size": int(len(split_indices["test"])),
        "overlap": overlap,
        "metrics": validation_metrics,
        "fit_seconds": float(fit_seconds),
        "inference_seconds": float(inference_seconds),
    }

    if args.explain:
        import explain

        background_seed = args.seed if args.background_seed is None else args.background_seed
        explain_seed = args.seed if args.explain_seed is None else args.explain_seed
        print("Preparing SHAP background from training rows only...")
        X_train = X.iloc[split_indices["train"]]
        background = explain.draw_background(X_train, args.background_n, background_seed)
        print("Selecting stratified explanations from validation rows only...")
        X_val = X.iloc[val_indices]
        y_val = binary_y[val_indices]
        explain_indices = explain.stratified_sample_indices(y_val, args.explain_n, explain_seed)
        X_explain = X_val.iloc[explain_indices]
        y_explain = y_val[explain_indices]
        print("Computing validation SHAP values...")
        shap_started = time.perf_counter()
        shap_values, expected_value = explain.shap_values_attack(model, background, X_explain)
        shap_seconds = time.perf_counter() - shap_started
        ranking = explain.mean_abs_shap_ranking(shap_values, list(X_explain.columns))
        ranking.to_csv(ranking_path, index=False)
        top_ten = ranking.head(10)
        result["shap"] = {
            "background_n": int(len(background)),
            "explain_n": int(len(X_explain)),
            "background_seed": int(background_seed),
            "explain_seed": int(explain_seed),
            "shap_seconds": float(shap_seconds),
            "expected_value": float(expected_value),
            "model_output": "probability",
            "top_10_features": [
                {"feature": row.feature, "mean_abs_shap": float(row.mean_abs_shap)}
                for row in top_ten.itertuples(index=False)
            ],
        }
        print("Top 5 SHAP features:")
        for row in ranking.head(5).itertuples(index=False):
            print(f"{row.feature}: {row.mean_abs_shap:.8f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Complete: validation macro-F1={validation_metrics['macro_f1']:.4f}; saved {output_path}")


if __name__ == "__main__":
    main()
