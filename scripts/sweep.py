"""Run and resume the supported factorial RF sweep."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
from grid import expand_grid, load_grid, select_runs
from splitcache import build_population, get_split
from sweep import run_one, validate_resume


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=Path, default=Path("configs/grid.yaml"))
    parser.add_argument("--models", nargs="+", default=["rf"])
    parser.add_argument("--imbalance", nargs="+", default=["class_weights"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--subsample", type=int)
    parser.add_argument("--background-n", type=int)
    parser.add_argument("--explain-n", type=int)
    parser.add_argument("--out-dir", type=Path, default=Path("results/sweep"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    grid_path = args.grid if args.grid.is_absolute() else PROJECT_DIR / args.grid
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_DIR / args.out_dir
    grid = load_grid(grid_path)
    runs = select_runs(expand_grid(grid), args.models, args.imbalance)
    seeds = grid["seeds"] if args.seeds is None else args.seeds
    if any(seed not in grid["seeds"] for seed in seeds):
        raise ValueError("Requested seeds must be present in the grid")
    subsample = grid.get("subsample") if args.subsample is None else args.subsample
    background_n = grid["shap"]["background_n"] if args.background_n is None else args.background_n
    explain_n = grid["shap"]["explain_n"] if args.explain_n is None else args.explain_n
    settings = {"background_n": background_n, "explain_n": explain_n, **grid["rf"]}
    print("Loading data once...")
    X_all, y_all, groups_all = data.load(include_destination_port=True)
    total = len(runs) * len(seeds)
    done = 0
    started_all = time.perf_counter()
    result_dir = out_dir / "runs"
    result_dir.mkdir(parents=True, exist_ok=True)

    combos = sorted({(run["duplicates"], run["destination_port"]) for run in runs})
    for seed in seeds:
        for duplicates, port in combos:
            population = build_population(
                X_all, y_all, groups_all, duplicates, port, subsample, seed
            )
            combo_runs = [run for run in runs if run["duplicates"] == duplicates
                          and run["destination_port"] == port and run["seeds"]]
            for split_kind in sorted({run["split"] for run in combo_runs}):
                relevant = [run for run in combo_runs if run["split"] == split_kind]
                key = {"duplicates": duplicates, "destination_port": port,
                       "split": split_kind, "seed": seed, "subsample": subsample}
                split = get_split(population, split_kind, seed, out_dir / "splits", key,
                                  overwrite=args.overwrite)
                for run in relevant:
                    run_settings = {**settings, "subsample": subsample}
                    name = f"{run['name']}_seed{seed}"
                    json_path = result_dir / f"{name}.json"
                    csv_path = result_dir / f"{name}_shap.csv"
                    expected = {**{field: run[field] for field in (
                        "name", "duplicates", "destination_port", "split", "imbalance", "model"
                    )}, "seed": seed, "population": population[3], "settings": run_settings}
                    if json_path.exists() and csv_path.exists() and not args.overwrite:
                        existing = json.loads(json_path.read_text(encoding="utf-8"))
                        if not validate_resume(existing, expected):
                            raise ValueError(f"Resume metadata mismatch: {json_path}")
                        result = existing
                    else:
                        if (json_path.exists() or csv_path.exists()) and not args.overwrite:
                            raise ValueError(f"Incomplete result pair for {name}; use --overwrite")
                        result, ranking = run_one(population, split, run, seed, settings)
                        result["settings"] = run_settings
                        json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                        ranking.to_csv(csv_path, index=False)
                    done += 1
                    print(f"[{done}/{total}] {name}: {time.perf_counter() - started_all:.1f}s elapsed")
            del population
            gc.collect()
    rows = []
    for path in sorted(result_dir.glob("*_seed*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "name": result["name"], "duplicates": result["duplicates"],
            "destination_port": result["destination_port"], "split": result["split"],
            "imbalance": result["imbalance"], "model": result["model"],
            "seed": result["seed"], "macro_f1": result["metrics"]["macro_f1"],
            "average_precision": result["metrics"]["average_precision"],
            "fpr_at_tpr95": result["metrics"]["fpr_at_tpr95"],
            "train_size": result["train_size"], "val_size": result["val_size"],
            "overlap_train_test": result["overlap"]["train_test"],
            "fit_seconds": result["fit_seconds"], "shap_seconds": result["shap_seconds"],
        })
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
