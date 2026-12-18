"""Build the fixed feature clusters used for cluster-level SHAP reporting.

Unsupervised: uses feature values only (no labels) and does not change any model's inputs.
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
from feature_clusters import cluster_features
from splitcache import build_population

THRESHOLD = 0.10  # distance = 1 - |Spearman correlation|; average linkage; cut at 0.10


def main():
    print("Loading data...")
    X, y, groups = data.load(PROJECT_DIR / "data" / "processed" / "identified_flows.parquet",
                             include_destination_port=True)
    X, y, groups, info = build_population(X, y, groups, "removed", "dropped", 500000, 42)
    print(f"Population: {info['rows_after_subsample']:,} rows, {info['n_features']} features "
          f"(duplicates removed, Destination Port dropped, seed 42)")
    clusters = cluster_features(X, THRESHOLD)
    out_dir = PROJECT_DIR / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters.to_csv(out_dir / "feature_clusters.csv", index=False)
    members = clusters.groupby("cluster")["feature"].apply(list)
    print(f"\n{len(clusters)} features -> {len(members)} clusters at threshold {THRESHOLD}\n")
    for name, features in sorted(members.items(), key=lambda item: (-len(item[1]), item[0])):
        print(f"{name} ({len(features)}): {', '.join(features)}")
    print(f"\nSaved {out_dir / 'feature_clusters.csv'}")


if __name__ == "__main__":
    main()