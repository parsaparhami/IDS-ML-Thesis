"""Run the headline cells (pre-registration Amendment 5): a common test set T per seed, RF and XGBoost."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
import explain
import metrics
from headline import (CELLS, build_cell_pool, digest, make_test_set, row_hashes, run_cell_model,
                      split_pool, stratification_labels, validate_resume)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", default=list(CELLS))
    parser.add_argument("--models", nargs="+", default=["rf", "xgb"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--subsample", type=int, default=None, help="pilot only: random stratified row subsample")
    parser.add_argument("--background-n", type=int, default=100)
    parser.add_argument("--explain-n", type=int, default=5000)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("results/headline"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_summary(runs_dir, out_dir):
    rows = []
    for path in sorted(runs_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "cell": run["cell"], "model": run["model"], "seed": run["seed"],
            "duplicates": run["duplicates"], "destination_port": run["destination_port"],
            "split": run["split"], "macro_f1_test": run["metrics_test"]["macro_f1"],
            "average_precision_test": run["metrics_test"]["average_precision"],
            "fpr_at_tpr95_test": run["metrics_test"]["fpr_at_tpr95"],
            "macro_f1_val": run["metrics_val"]["macro_f1"], "pool_rows": run["pool_rows"],
            "train_size": run["train_size"], "val_size": run["val_size"], "test_size": run["test_size"],
            "overlap_train_val": run["overlap_groups"]["train_val"],
            "overlap_train_test": run["overlap_groups"]["train_test"],
            "fit_seconds": run["fit_seconds"], "shap_seconds": run["shap_seconds"],
        })
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)


def main():
    args = arguments()
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_DIR / args.out_dir
    runs_dir, tests_dir = out_dir / "runs", out_dir / "tests"
    runs_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)
    for cell_name in args.cells:
        if cell_name not in CELLS:
            raise ValueError(f"Unknown cell {cell_name}; choose from {list(CELLS)}")

    print("Loading data once...")
    X, y, groups = data.load(PROJECT_DIR / "data" / "processed" / "identified_flows.parquet",
                             include_destination_port=True)
    if args.subsample:
        codes = pd.factorize(y)[0]
        keep, _ = train_test_split(np.arange(len(y)), train_size=args.subsample,
                                   stratify=stratification_labels(codes), random_state=0)
        keep = np.sort(keep)
        X, y, groups = (part.iloc[keep].reset_index(drop=True) for part in (X, y, groups))
    y_codes = pd.factorize(y)[0]
    y_binary = metrics.binarize_labels(y)
    groups_codes = pd.factorize(groups)[0]
    hashes = {False: row_hashes(X, y_codes, False), True: row_hashes(X, y_codes, True)}
    population_key = hashlib.sha256(hashes[True].tobytes() + groups_codes.tobytes()).hexdigest()[:12]
    settings = {"n_estimators": args.n_estimators, "class_weight": "balanced",
                "background_n": args.background_n, "explain_n": args.explain_n,
                "subsample": args.subsample}
    total = len(args.seeds) * len(args.cells) * len(args.models)
    finished = 0
    started = time.perf_counter()

    for seed in args.seeds:
        cache = tests_dir / f"test_seed{seed}_{population_key}.npz"
        if cache.exists():
            test_idx = np.load(cache)["test_idx"]
        else:
            print(f"seed {seed}: building the common test set T...")
            test_idx = make_test_set(y_codes, groups_codes, hashes[True], seed)
            np.savez_compressed(cache, test_idx=test_idx)
        explain_pos = explain.stratified_sample_indices(y_binary[test_idx], args.explain_n, seed)
        test_digest = digest(test_idx)
        for cell_name in args.cells:
            cell = CELLS[cell_name]
            pending = []
            for model_name in args.models:
                path = runs_dir / f"{cell_name}_{model_name}_seed{seed}.json"
                expected = {"cell": cell_name, **cell, "model": model_name, "seed": seed,
                            "test_set_digest": test_digest, "settings": settings}
                if path.exists() and not args.overwrite:
                    if validate_resume(json.loads(path.read_text(encoding="utf-8")), expected):
                        finished += 1
                        print(f"[{finished}/{total}] {cell_name} {model_name} seed {seed}: reusing finished run")
                        continue
                pending.append(model_name)
            if not pending:
                continue
            drop_port = cell["destination_port"] == "dropped"
            pool = build_cell_pool(cell, groups_codes, hashes[drop_port], test_idx)
            train_idx, val_idx = split_pool(pool, y_codes, groups_codes, cell["split"], seed)
            for model_name in pending:
                result, ranking = run_cell_model(X, y_binary, groups_codes, cell_name, model_name,
                                                 test_idx, explain_pos, train_idx, val_idx, seed,
                                                 settings, len(pool))
                result["settings"] = settings
                stem = runs_dir / f"{cell_name}_{model_name}_seed{seed}"
                Path(f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                ranking.to_csv(f"{stem}_shap.csv", index=False)
                finished += 1
                print(f"[{finished}/{total}] {cell_name} {model_name} seed {seed}: "
                      f"{time.perf_counter() - started:.1f}s elapsed, test macro-F1 "
                      f"{result['metrics_test']['macro_f1']:.4f}")
    write_summary(runs_dir, out_dir)
    print(f"Done. Summary: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()