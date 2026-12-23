"""Headline analysis (Amendment 5): performance on T, equivalence for H2, explanation shift for H1,
artefact criterion (i). Reads saved results only."""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from headline_analysis import (MEASURES, bootstrap_equivalence, holm_adjust, load_runs,
                               permutation_test, rank_drop_table, similarity_matrices)

MARGIN_PP = 0.06
THRESHOLD_N = 12
CONFIRMATORY = [("rf", "C0", "C4"), ("xgb", "C0", "C4"), ("rf", "C0", "C1"), ("xgb", "C0", "C1")]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/headline"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/headline_analysis"))
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--n-boot", type=int, default=10000)
    return parser.parse_args()


def resolve(path):
    return path if path.is_absolute() else PROJECT_DIR / path


def show(frame, digits=4):
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.{digits}f}"))


def performance(runs):
    rows = []
    for run in runs:
        rows.append({"model": run["model"], "cell": run["cell"], "seed": run["seed"],
                     "f1_test": run["metrics_test"]["macro_f1"] * 100,
                     "f1_val": run["metrics_val"]["macro_f1"] * 100,
                     "ap_test": run["metrics_test"]["average_precision"],
                     "fpr95_test": run["metrics_test"]["fpr_at_tpr95"]})
    return pd.DataFrame(rows)


def main():
    args = arguments()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(resolve(args.results_dir) / "runs")
    per_run = performance(runs)
    models = sorted(per_run["model"].unique())
    cells = sorted(per_run["cell"].unique())
    print(f"{len(runs)} runs; models {models}; cells {cells}; seeds {sorted(int(s) for s in per_run['seed'].unique())}")

    summary = per_run.groupby(["model", "cell"]).agg(
        seeds=("seed", "size"), f1_test_mean=("f1_test", "mean"), f1_test_sd=("f1_test", "std"),
        f1_val_mean=("f1_val", "mean"), ap_test_mean=("ap_test", "mean"),
        fpr95_test_mean=("fpr95_test", "mean")).reset_index()
    summary["val_minus_test_pp"] = summary["f1_val_mean"] - summary["f1_test_mean"]
    summary.to_csv(out_dir / "performance_summary.csv", index=False)
    print("\n1. Performance on the common test set T (macro-F1 in percent) and in-protocol validation:")
    show(summary)

    rows = []
    for model in models:
        base = per_run[(per_run["model"] == model) & (per_run["cell"] == "C0")].set_index("seed")
        for cell in cells:
            if cell == "C0":
                continue
            other = per_run[(per_run["model"] == model) & (per_run["cell"] == cell)].set_index("seed")
            seeds = sorted(set(base.index) & set(other.index))
            if len(seeds) < 2:
                continue
            diff = (other.loc[seeds, "f1_test"] - base.loc[seeds, "f1_test"]).to_numpy()
            result = bootstrap_equivalence(diff, MARGIN_PP, n_boot=args.n_boot)
            rows.append({"model": model, "cell_vs_C0": cell, **result, "margin_pp": MARGIN_PP,
                         "mean_diff_ap": float((other.loc[seeds, "ap_test"] - base.loc[seeds, "ap_test"]).mean()),
                         "mean_diff_fpr95": float((other.loc[seeds, "fpr95_test"] - base.loc[seeds, "fpr95_test"]).mean())})
    equivalence = pd.DataFrame(rows)
    equivalence.to_csv(out_dir / "equivalence.csv", index=False)
    print(f"\n2. H2 equivalence on T: paired macro-F1 difference (cell minus C0, percentage points), "
          f"90% bootstrap interval, tied if inside +/-{MARGIN_PP}:")
    show(equivalence)

    tests, within = [], []
    for model in models:
        model_runs = [run for run in runs if run["model"] == model]
        for level in ("cluster", "feature"):
            key = "cluster_ranking" if level == "cluster" else "feature_ranking"
            if any(run[key] is None for run in model_runs):
                print(f"\nWarning: {model} {level} level skipped (missing rankings)")
                continue
            matrices = similarity_matrices([run[key] for run in model_runs])
            cell_of = np.array([run["cell"] for run in model_runs])
            for measure in MEASURES:
                for cell in sorted(set(cell_of)):
                    idx = np.flatnonzero(cell_of == cell)
                    values = matrices[measure][np.ix_(idx, idx)][np.triu_indices(len(idx), k=1)]
                    if len(values):
                        within.append({"model": model, "level": level, "measure": measure, "cell": cell,
                                       "pairs": len(values), "mean": values.mean(), "min": values.min(),
                                       "p5": np.quantile(values, 0.05)})
                for cell_a, cell_b in combinations(sorted(set(cell_of)), 2):
                    idx = np.flatnonzero((cell_of == cell_a) | (cell_of == cell_b))
                    labels = (cell_of[idx] == cell_b).astype(int)
                    if labels.sum() < 2 or (1 - labels).sum() < 2:
                        continue
                    result = permutation_test(matrices[measure][np.ix_(idx, idx)], labels,
                                              n_perm=args.n_perm, seed=0)
                    tests.append({"model": model, "level": level, "measure": measure,
                                  "cell_a": cell_a, "cell_b": cell_b, **result})
    pd.DataFrame(within).to_csv(out_dir / "within_cell_similarity.csv", index=False)
    explanation = pd.DataFrame(tests)
    explanation.to_csv(out_dir / "explanation_tests.csv", index=False)

    print("\n3a. Within-cell similarity across seeds (cluster level, Spearman) = the noise floor per cell:")
    show(pd.DataFrame(within).query("level == 'cluster' and measure == 'spearman'")
         [["model", "cell", "pairs", "mean", "min", "p5"]])
    print("\n3b. Confirmatory tests (cluster-level Spearman, permutation test, Holm over 4 tests):")
    selected = []
    for model, cell_a, cell_b in CONFIRMATORY:
        match = explanation[(explanation["model"] == model) & (explanation["level"] == "cluster")
                            & (explanation["measure"] == "spearman") & (explanation["cell_a"] == cell_a)
                            & (explanation["cell_b"] == cell_b)]
        if match.empty:
            print(f"  missing: {model} {cell_a} vs {cell_b}")
            continue
        selected.append(match.iloc[0])
    if selected:
        confirmatory = pd.DataFrame(selected)
        confirmatory["p_holm"] = holm_adjust(confirmatory["p_value"])
        confirmatory["significant_0.05"] = confirmatory["p_holm"] < 0.05
        confirmatory.to_csv(out_dir / "confirmatory.csv", index=False)
        show(confirmatory[["model", "cell_a", "cell_b", "within_mean", "cross_mean", "difference",
                           "p_value", "p_holm", "significant_0.05"]])
    print("\n3c. All cell pairs, cluster level (exploratory; unadjusted p-values):")
    show(explanation.query("level == 'cluster' and measure == 'spearman'")
         [["model", "cell_a", "cell_b", "within_mean", "cross_mean", "difference", "p_value"]])

    clusters_path = PROJECT_DIR / "results" / "analysis" / "feature_clusters.csv"
    cluster_of = dict(pd.read_csv(clusters_path).values) if clusters_path.exists() else {}
    print(f"\n4. Artefact criterion (i): mean rank in C4 minus mean rank in C0 over seeds (port excluded), "
          f"threshold N = {THRESHOLD_N}:")
    for model in models:
        first = [run["feature_ranking"] for run in runs if run["model"] == model and run["cell"] == "C0"]
        second = [run["feature_ranking"] for run in runs if run["model"] == model and run["cell"] == "C4"]
        if not first or not second:
            continue
        table = rank_drop_table(first, second, THRESHOLD_N)
        table["cluster"] = table["feature"].map(cluster_of)
        table.to_csv(out_dir / f"artefact_candidates_{model}.csv", index=False)
        flagged = table[table["meets_criterion_i"]]
        print(f"\n{model}: {len(flagged)} feature(s) meet criterion (i); top 8 rank drops:")
        show(table.head(8), digits=2)

    print("\n5. Destination Port (Amendment 2 rule: criterion (ii) = macro-F1 change from port included to "
          "dropped with all other controls applied):")
    for model in models:
        mean_f1 = summary[summary["model"] == model].set_index("cell")["f1_test_mean"]
        if "C5" in mean_f1 and "C4" in mean_f1:
            print(f"  {model}: C4 (port dropped) minus C5 (port included) = "
                  f"{mean_f1['C4'] - mean_f1['C5']:.4f} pp (criterion (ii) holds if |change| < {MARGIN_PP})")
        else:
            print(f"  {model}: cell C5 (duplicates removed, port included, group split) not run yet; "
                  f"descriptive only: C2 minus C0 = {mean_f1.get('C2', np.nan) - mean_f1.get('C0', np.nan):.4f} pp")
    print(f"\nFiles written to {out_dir}")


if __name__ == "__main__":
    main()