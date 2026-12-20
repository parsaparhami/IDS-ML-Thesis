"""Per-model summary of the matched-pair comparisons (reads the saved pair tables only)."""

from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "analysis"
FACTORS = ["duplicates", "destination_port", "split", "imbalance"]


def with_model(table):
    table = table.copy()
    table["model"] = table["conventional_run"].str.rsplit("_", n=1).str[-1]
    return table


def summarize(table, flag_column, with_delta):
    columns = {
        "pairs": ("seed", "size"),
        "spearman_mean": ("spearman", "mean"), "spearman_min": ("spearman", "min"),
        "jaccard_mean": ("top10_jaccard", "mean"), "jaccard_min": ("top10_jaccard", "min"),
        "below_noise_floor": (flag_column, "sum"),
    }
    if with_delta:
        columns = {"delta_f1_mean": ("delta_macro_f1_pp", "mean"), **columns}
    result = table.groupby(["model", "factor"]).agg(**columns)
    order = pd.MultiIndex.from_product([sorted(table["model"].unique()), FACTORS],
                                       names=["model", "factor"])
    return result.reindex(order)


features = with_model(pd.read_csv(OUT_DIR / "factor_pairs.csv"))
clusters = with_model(pd.read_csv(OUT_DIR / "cluster_pairs.csv"))
feature_summary = summarize(features, "below_noise_floor", True)
cluster_summary = summarize(clusters, "below_cluster_noise_floor", False)
feature_summary.to_csv(OUT_DIR / "model_feature_summary.csv")
cluster_summary.to_csv(OUT_DIR / "model_cluster_summary.csv")
show = lambda value: f"{value:.4f}"
print("Feature level, per model (delta in macro-F1 percentage points; floor = Random Forest training-seed floor):")
print(feature_summary.to_string(float_format=show))
print("\nCluster level, per model:")
print(cluster_summary.to_string(float_format=show))
print("\nNote: the noise floor was measured with Random Forest only; XGBoost with these fixed settings has "
      "no training-seed randomness, so its own noise floor still has to be measured.")