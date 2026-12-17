"""Pairwise comparisons and summaries for SHAP feature rankings."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


RANKING_COLUMNS = ("spearman", "kendall", "top_k_jaccard")


def pairwise_stability(rankings, top_k=10) -> pd.DataFrame:
    """Compute pairwise rank correlations and top-k Jaccard similarity."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    rankings = list(rankings)
    if not rankings:
        return pd.DataFrame(columns=["run_a", "run_b", *RANKING_COLUMNS])
    expected = None
    aligned = []
    top_sets = []
    for run_index, ranking in enumerate(rankings):
        required = {"feature", "mean_abs_shap", "rank"}
        if not required.issubset(ranking.columns):
            raise ValueError("Each ranking must contain feature, mean_abs_shap, and rank")
        names = ranking["feature"].tolist()
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique within each ranking")
        current = set(names)
        if expected is None:
            expected = current
            feature_order = names
        elif current != expected:
            raise ValueError("All rankings must contain identical feature sets")
        if not np.isfinite(ranking["rank"].to_numpy(dtype=float)).all():
            raise ValueError("Ranks must be finite")
        if not np.isfinite(ranking["mean_abs_shap"].to_numpy(dtype=float)).all():
            raise ValueError("Mean absolute SHAP values must be finite")
        aligned.append(ranking.set_index("feature").loc[feature_order, "rank"].to_numpy(dtype=float))
        top_sets.append(set(ranking.nsmallest(top_k, "rank")["feature"]))

    rows = []
    for first in range(len(rankings)):
        for second in range(first + 1, len(rankings)):
            union = top_sets[first] | top_sets[second]
            rows.append({
                "run_a": first,
                "run_b": second,
                "spearman": float(spearmanr(aligned[first], aligned[second]).statistic),
                "kendall": float(kendalltau(aligned[first], aligned[second]).statistic),
                "top_k_jaccard": float(len(top_sets[first] & top_sets[second]) / len(union)) if union else 1.0,
            })
    return pd.DataFrame(rows, columns=["run_a", "run_b", *RANKING_COLUMNS])


def summarize(pairs) -> dict:
    """Summarize pairwise measures using sample standard deviation."""
    result = {}
    for column in RANKING_COLUMNS:
        values = np.asarray(pairs[column], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} values must be finite")
        result[column] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "p5": float(np.percentile(values, 5)),
        }
    return result
