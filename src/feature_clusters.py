"""Fixed clusters of strongly correlated features for cluster-level SHAP reporting."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

PORT = "Destination Port"


def cluster_features(X, threshold=0.10):
    """Cluster features by 1 - |Spearman correlation| (average linkage, cut at `threshold`).

    Returns a DataFrame with columns feature and cluster ("C01", "C02", ...). Cluster numbers
    follow the order in which clusters first appear among X's columns, so they are deterministic.
    A constant column has no defined correlation and forms its own cluster.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    names = list(X.columns)
    if len(names) < 2:
        raise ValueError("need at least two features")
    if len(names) != len(set(names)):
        raise ValueError("feature names must be unique")
    corr = np.nan_to_num(X.corr(method="spearman").to_numpy(dtype=float), nan=0.0)
    distance = 1.0 - np.abs(corr)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    labels = fcluster(tree, t=threshold, criterion="distance")
    order = {}
    for label in labels:
        order.setdefault(int(label), len(order) + 1)
    return pd.DataFrame({"feature": names,
                         "cluster": [f"C{order[int(label)]:02d}" for label in labels]})


def cluster_ranking(ranking, clusters):
    """Aggregate a feature ranking to clusters.

    A cluster's score is the SUM of its members' mean |SHAP| values. This is an upper bound of the
    exact cluster attribution (mean |sum of member SHAP values|); the two agree when the members
    push in the same direction. "Destination Port" becomes its own cluster. Ties are broken
    alphabetically. The result has the columns feature (the cluster name), mean_abs_shap, rank.
    """
    mapping = dict(zip(clusters["feature"], clusters["cluster"]))
    frame = ranking[["feature", "mean_abs_shap"]].copy()
    unknown = [name for name in frame["feature"] if name not in mapping and name != PORT]
    if unknown:
        raise ValueError(f"Features without a cluster: {unknown[:3]}")
    frame["cluster"] = [mapping.get(name, PORT) for name in frame["feature"]]
    grouped = frame.groupby("cluster", as_index=False)["mean_abs_shap"].sum()
    ordered = grouped.sort_values(["mean_abs_shap", "cluster"], ascending=[False, True],
                                  kind="mergesort").reset_index(drop=True)
    return pd.DataFrame({"feature": ordered["cluster"].to_numpy(),
                         "mean_abs_shap": ordered["mean_abs_shap"].to_numpy(dtype=float),
                         "rank": np.arange(1, len(ordered) + 1)})