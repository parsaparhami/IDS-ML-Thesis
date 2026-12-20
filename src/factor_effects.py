"""Matched-pair comparison of SHAP rankings across factorial configurations."""

import numpy as np
import pandas as pd

from stability import pairwise_stability

FACTORS = ("duplicates", "destination_port", "split", "imbalance")
CONVENTIONAL = {"duplicates": "kept", "destination_port": "included", "split": "random",
                "imbalance": "class_weights"}
CONTROLLED = {"duplicates": "removed", "destination_port": "dropped", "split": "group",
              "imbalance": "smote"}
PORT = "Destination Port"


def matched_pairs(runs):
    """Return (factor, conventional_run, controlled_run) for runs differing in exactly one factor."""
    runs = list(runs)
    keys = [(r["duplicates"], r["destination_port"], r["split"],
             r["imbalance"], r["model"], r["seed"]) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("Two runs share identical settings")
    pairs = []
    for factor in FACTORS:
        others = [name for name in FACTORS if name != factor]
        groups = {}
        for run in runs:
            ident = (run["seed"], run["model"], *(run[name] for name in others))
            groups.setdefault(ident, {})[run[factor]] = run
        for levels in groups.values():
            if CONVENTIONAL[factor] in levels and CONTROLLED[factor] in levels:
                pairs.append((factor, levels[CONVENTIONAL[factor]], levels[CONTROLLED[factor]]))
    return pairs


def _rerank(frame):
    ordered = frame.sort_values(["mean_abs_shap", "feature"], ascending=[False, True],
                                kind="mergesort").reset_index(drop=True)
    return pd.DataFrame({
        "feature": ordered["feature"].to_numpy(),
        "mean_abs_shap": ordered["mean_abs_shap"].to_numpy(dtype=float),
        "rank": np.arange(1, len(ordered) + 1),
    })


def common_feature_rankings(rank_a, rank_b):
    """Return two re-ranked tables over identical features (ties broken alphabetically)."""
    a = rank_a[["feature", "mean_abs_shap"]]
    b = rank_b[["feature", "mean_abs_shap"]]
    has_a, has_b = PORT in set(a["feature"]), PORT in set(b["feature"])
    if has_a and not has_b:
        a = a[a["feature"] != PORT]
    elif has_b and not has_a:
        b = b[b["feature"] != PORT]
    if set(a["feature"]) != set(b["feature"]):
        raise ValueError("Rankings do not share the same features")
    return _rerank(a), _rerank(b)


def pair_similarity(rank_a, rank_b):
    """Spearman, Kendall and top-10 Jaccard between two rankings on their common features."""
    a, b = common_feature_rankings(rank_a, rank_b)
    row = pairwise_stability([a, b], top_k=10).iloc[0]
    return {"spearman": float(row["spearman"]), "kendall": float(row["kendall"]),
            "top10_jaccard": float(row["top_k_jaccard"])}