"""Compare SHAP rankings of matched factorial runs (reads saved results only)."""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from factor_effects import FACTORS, PORT, matched_pairs, pair_similarity

RUN_DIR = PROJECT_DIR / "results" / "sweep" / "runs"
NOISE_FLOOR = PROJECT_DIR / "results" / "noise_floor" / "summary.json"
OUT_DIR = PROJECT_DIR / "results" / "analysis"


def load_runs():
    runs, rankings = [], {}
    for path in sorted(RUN_DIR.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        for key in (*FACTORS, "imbalance", "model", "seed", "name", "metrics"):
            if key not in run:
                raise KeyError(f"{path.name} is missing '{key}'")
        csv_path = RUN_DIR / f"{run['name']}_seed{run['seed']}_shap.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing ranking file for {path.name}: {csv_path.name}")
        ranking = pd.read_csv(csv_path)
        if not {"feature", "mean_abs_shap", "rank"}.issubset(ranking.columns):
            raise ValueError(f"{csv_path.name} must have feature, mean_abs_shap and rank columns")
        runs.append(run)
        rankings[(run["name"], run["seed"])] = ranking
    if not runs:
        raise FileNotFoundError(f"No run files found in {RUN_DIR}")
    return runs, rankings


def noise_floor_minimums():
    summary = json.loads(NOISE_FLOOR.read_text(encoding="utf-8"))
    try:
        source = summary["sources"]["a_training_seed"]
        return float(source["spearman"]["min"]), float(source["top_k_jaccard"]["min"])
    except KeyError as error:
        raise KeyError(f"Noise-floor summary is missing key {error}") from error


def main():
    runs, rankings = load_runs()
    spearman_min, jaccard_min = noise_floor_minimums()
    pairs = matched_pairs(runs)
    expected_per_factor = len(runs) // 2
    for factor in FACTORS:
        count = sum(item[0] == factor for item in pairs)
        if count != expected_per_factor:
            raise ValueError(f"Expected {expected_per_factor} pairs for {factor}, found {count}")
    print(f"{len(runs)} runs, {len(pairs)} matched pairs; noise-floor minimums: "
          f"Spearman {spearman_min:.4f}, top-10 Jaccard {jaccard_min:.4f}")

    rows = []
    for factor, conventional, controlled in pairs:
        similarity = pair_similarity(rankings[(conventional["name"], conventional["seed"])],
                                     rankings[(controlled["name"], controlled["seed"])])
        others = [name for name in FACTORS if name != factor]
        rows.append({
            "factor": factor,
            "seed": conventional["seed"],
            "other_levels": ", ".join(f"{name}={conventional[name]}" for name in others),
            "conventional_run": conventional["name"],
            "controlled_run": controlled["name"],
            "delta_macro_f1_pp": (controlled["metrics"]["macro_f1"]
                                  - conventional["metrics"]["macro_f1"]) * 100,
            **similarity,
            "below_noise_floor": bool(similarity["spearman"] < spearman_min
                                      or similarity["top10_jaccard"] < jaccard_min),
        })
    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "factor_pairs.csv", index=False)
    summary = table.groupby("factor").agg(
        pairs=("seed", "size"),
        delta_f1_mean=("delta_macro_f1_pp", "mean"), delta_f1_min=("delta_macro_f1_pp", "min"),
        delta_f1_max=("delta_macro_f1_pp", "max"),
        spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
        kendall_mean=("kendall", "mean"), kendall_min=("kendall", "min"),
        jaccard_mean=("top10_jaccard", "mean"), jaccard_min=("top10_jaccard", "min"),
        below_noise_floor=("below_noise_floor", "sum"),
    ).reindex(list(FACTORS))
    summary.to_csv(OUT_DIR / "factor_summary.csv")
    print("\nSummary per factor (controlled vs conventional; delta in macro-F1 percentage points):")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nNote: differences in macro-F1 are descriptive only: the two runs of a pair can score "
          "different validation rows, so they do not isolate the causal effect of a factor.")

    print(f"\n'{PORT}' in port-included cells (average over seeds):")
    port_rows = []
    for run in runs:
        if run["destination_port"] != "included":
            continue
        ranking = rankings[(run["name"], run["seed"])]
        match = ranking[ranking["feature"] == PORT]
        if match.empty:
            raise ValueError(f"{PORT} missing from the ranking of {run['name']}")
        port_rows.append({"duplicates": run["duplicates"], "split": run["split"],
                          "model": run["model"], "imbalance": run["imbalance"],
                          "rank": float(match["rank"].iloc[0]),
                          "mean_abs_shap": float(match["mean_abs_shap"].iloc[0])})
    print(pd.DataFrame(port_rows).groupby(["duplicates", "split", "model", "imbalance"])
          [["rank", "mean_abs_shap"]].mean().to_string(float_format=lambda value: f"{value:.4f}"))

    seed_zero = [run for run in runs if run["seed"] == 0]
    if len(seed_zero) != 8:
        print(f"\nWarning: expected 8 seed-0 runs, found {len(seed_zero)}")
    print("\nTop 5 features per cell (seed 0):")
    for run in seed_zero:
        top = rankings[(run["name"], 0)].nsmallest(5, "rank")["feature"].tolist()
        print(f"{run['name']}: {', '.join(top)}")
    print("\nFrozen thresholds (reminder only, not used here): N = 12 ranks, X = 0.06 percentage points.")


if __name__ == "__main__":
    main()