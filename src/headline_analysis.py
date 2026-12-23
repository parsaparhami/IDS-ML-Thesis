"""Analysis of the headline runs (pre-registration Amendment 5): equivalence, explanation shift, criterion."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, weightedtau

from factor_effects import PORT, common_feature_rankings

MEASURES = ("spearman", "jaccard10", "weighted_tau")


def cluster_ranking_from_attribution(attribution):
    """Ranking table (feature = cluster name, mean_abs_shap, rank) from a stored cluster attribution."""
    rows = sorted(attribution.items(), key=lambda item: (-float(item[1]), item[0]))
    return pd.DataFrame({"feature": [name for name, _ in rows],
                         "mean_abs_shap": [float(value) for _, value in rows],
                         "rank": np.arange(1, len(rows) + 1)})


def load_runs(runs_dir):
    """Load every headline result with its feature ranking and (if stored) cluster ranking."""
    runs = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        csv_path = path.with_name(path.stem + "_shap.csv")
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing ranking file for {path.name}")
        run["feature_ranking"] = pd.read_csv(csv_path)
        attribution = run.get("cluster_attribution")
        run["cluster_ranking"] = cluster_ranking_from_attribution(attribution) if attribution else None
        runs.append(run)
    if not runs:
        raise FileNotFoundError(f"No headline results in {runs_dir}")
    return runs


def similarity_measures(rank_a, rank_b, top_k=10):
    """Spearman (on ranks), top-k Jaccard and weighted Kendall tau (on scores), on common features."""
    a, b = common_feature_rankings(rank_a, rank_b)
    b = b.set_index("feature").loc[a["feature"]].reset_index()
    top_a, top_b = set(a.nsmallest(top_k, "rank")["feature"]), set(b.nsmallest(top_k, "rank")["feature"])
    return {
        "spearman": float(spearmanr(a["rank"], b["rank"]).statistic),
        "jaccard10": float(len(top_a & top_b) / len(top_a | top_b)),
        "weighted_tau": float(weightedtau(a["mean_abs_shap"], b["mean_abs_shap"]).statistic),
    }


def similarity_matrix(rankings, measure):
    """Symmetric matrix of a similarity measure between all pairs of rankings (diagonal = 1)."""
    size = len(rankings)
    matrix = np.ones((size, size))
    for i, j in combinations(range(size), 2):
        matrix[i, j] = matrix[j, i] = similarity_measures(rankings[i], rankings[j])[measure]
    return matrix


def permutation_test(matrix, labels, n_perm=10000, seed=0):
    """Is within-group similarity larger than cross-group similarity? Labels are shuffled."""
    matrix = np.asarray(matrix, dtype=float)
    labels = np.asarray(labels)
    rows, cols = np.triu_indices(len(labels), k=1)
    values = matrix[rows, cols]

    def statistic(assignment):
        same = assignment[rows] == assignment[cols]
        return float(values[same].mean() - values[~same].mean())

    observed = statistic(labels)
    rng = np.random.default_rng(seed)
    count = sum(statistic(rng.permutation(labels)) >= observed - 1e-12 for _ in range(n_perm))
    same = labels[rows] == labels[cols]
    return {"within_mean": float(values[same].mean()), "cross_mean": float(values[~same].mean()),
            "difference": observed, "p_value": float((1 + count) / (1 + n_perm))}


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, in the original order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def bootstrap_equivalence(differences, margin, n_boot=10000, seed=0, level=0.90):
    """Paired differences are 'tied' if the bootstrap interval of their mean lies inside +/- margin."""
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(differences, size=(n_boot, len(differences)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(differences.mean()), "ci_low": float(low), "ci_high": float(high),
            "tied": bool(low > -margin and high < margin), "n": int(len(differences))}


def rank_drop_table(tables_conventional, tables_controlled, threshold):
    """Mean rank per feature over seeds in two cells (port excluded, re-ranked per run) and the drop."""
    def mean_ranks(tables):
        reranked = []
        for table in tables:
            kept = table[table["feature"] != PORT]
            order = kept.sort_values(["mean_abs_shap", "feature"], ascending=[False, True])
            reranked.append(pd.Series(np.arange(1, len(order) + 1), index=order["feature"]))
        return pd.concat(reranked, axis=1).mean(axis=1)
    first, second = mean_ranks(tables_conventional), mean_ranks(tables_controlled)
    table = pd.DataFrame({"mean_rank_conventional": first, "mean_rank_controlled": second}).dropna()
    table["rank_drop"] = table["mean_rank_controlled"] - table["mean_rank_conventional"]
    table["meets_criterion_i"] = table["rank_drop"] > threshold
    return table.sort_values("rank_drop", ascending=False).rename_axis("feature").reset_index()


def similarity_matrices(rankings):
    """All three similarity matrices at once (each pair is computed only once)."""
    size = len(rankings)
    matrices = {name: np.ones((size, size)) for name in MEASURES}
    for i, j in combinations(range(size), 2):
        values = similarity_measures(rankings[i], rankings[j])
        for name in MEASURES:
            matrices[name][i, j] = matrices[name][j, i] = values[name]
    return matrices