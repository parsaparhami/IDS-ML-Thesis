"""Cluster-level SHAP ranking comparison against a cluster-level noise floor (saved results only)."""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from factor_effects import FACTORS, PORT, matched_pairs, pair_similarity
from feature_clusters import cluster_ranking
from stability import pairwise_stability, summarize

RESULTS = PROJECT_DIR / "results"
RUN_DIR = RESULTS / "sweep" / "runs"
OUT_DIR = RESULTS / "analysis"
SOURCES = ("a_training_seed", "b_background", "c_explanation")


def load_runs():
    runs, rankings = [], {}
    for path in sorted(RUN_DIR.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        csv_path = RUN_DIR / f"{run['name']}_seed{run['seed']}_shap.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing ranking file for {path.name}: {csv_path.name}")
        runs.append(run)
        rankings[(run["name"], run["seed"])] = pd.read_csv(csv_path)
    if not runs:
        raise FileNotFoundError(f"No run files found in {RUN_DIR}")
    return runs, rankings


def cluster_noise_floor(clusters):
    pair_tables, summaries = [], {}
    for source in SOURCES:
        paths = sorted((RESULTS / "noise_floor" / source).glob("run_*.csv"),
                       key=lambda path: int(path.stem.split("_")[1]))
        if len(paths) < 2:
            raise FileNotFoundError(f"Need at least two noise-floor runs for {source}")
        pairs = pairwise_stability([cluster_ranking(pd.read_csv(path), clusters) for path in paths],
                                   top_k=10)
        pair_tables.append(pairs.assign(source=source))
        summaries[source] = summarize(pairs)
    return pd.concat(pair_tables, ignore_index=True), summaries


def describe(cluster, members):
    names = members.get(cluster, [cluster])
    shown = ", ".join(names[:2]) + (f" +{len(names) - 2}" if len(names) > 2 else "")
    return f"{cluster} ({shown})"


def main():
    clusters = pd.read_csv(OUT_DIR / "feature_clusters.csv")
    members = clusters.groupby("cluster")["feature"].apply(list).to_dict()
    print(f"{len(clusters)} features in {len(members)} clusters (frozen in Amendment 2)")

    floor_pairs, floor = cluster_noise_floor(clusters)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    floor_pairs.to_csv(OUT_DIR / "cluster_noise_floor_pairs.csv", index=False)
    (OUT_DIR / "cluster_noise_floor_summary.json").write_text(
        json.dumps(floor, indent=2) + "\n", encoding="utf-8")
    print("\nCluster-level noise floor (45 pairs per source):")
    print(f"{'source':<18}{'measure':<15}{'mean':>8}{'min':>8}{'p5':>8}")
    for source in SOURCES:
        for measure in ("spearman", "kendall", "top_k_jaccard"):
            row = floor[source][measure]
            print(f"{source:<18}{measure:<15}{row['mean']:>8.4f}{row['min']:>8.4f}{row['p5']:>8.4f}")
    spearman_min = floor["a_training_seed"]["spearman"]["min"]
    jaccard_min = floor["a_training_seed"]["top_k_jaccard"]["min"]

    runs, raw_rankings = load_runs()
    cluster_rankings = {key: cluster_ranking(table, clusters) for key, table in raw_rankings.items()}
    pairs = matched_pairs(runs)
    for factor in FACTORS:
        count = sum(item[0] == factor for item in pairs)
        if count != len(runs) // 2:
            raise ValueError(f"Expected {len(runs) // 2} pairs for {factor}, found {count}")

    rows = []
    for factor, conventional, controlled in pairs:
        similarity = pair_similarity(cluster_rankings[(conventional["name"], conventional["seed"])],
                                     cluster_rankings[(controlled["name"], controlled["seed"])])
        others = [name for name in FACTORS if name != factor]
        rows.append({
            "factor": factor, "seed": conventional["seed"],
            "other_levels": ", ".join(f"{name}={conventional[name]}" for name in others),
            "conventional_run": conventional["name"], "controlled_run": controlled["name"],
            **similarity,
            "below_cluster_noise_floor": bool(similarity["spearman"] < spearman_min
                                              or similarity["top10_jaccard"] < jaccard_min),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "cluster_pairs.csv", index=False)
    summary = table.groupby("factor").agg(
        pairs=("seed", "size"),
        spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
        kendall_mean=("kendall", "mean"), kendall_min=("kendall", "min"),
        jaccard_mean=("top10_jaccard", "mean"), jaccard_min=("top10_jaccard", "min"),
        below_cluster_noise_floor=("below_cluster_noise_floor", "sum"),
    ).reindex(list(FACTORS))
    summary.to_csv(OUT_DIR / "cluster_summary.csv")
    print(f"\nCluster-level matched pairs (noise-floor minimums: Spearman {spearman_min:.4f}, "
          f"top-10 Jaccard {jaccard_min:.4f}):")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))

    feature_path = OUT_DIR / "factor_summary.csv"
    if feature_path.exists():
        feature = pd.read_csv(feature_path, index_col=0).reindex(list(FACTORS))
        comparison = pd.DataFrame({
            "below_feature": feature["below_noise_floor"],
            "below_cluster": summary["below_cluster_noise_floor"],
            "spearman_feature": feature["spearman_mean"], "spearman_cluster": summary["spearman_mean"],
            "jaccard_feature": feature["jaccard_mean"], "jaccard_cluster": summary["jaccard_mean"],
        })
        print("\nFeature level vs cluster level (pairs below each level's own noise floor, means):")
        print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nCluster scores are sums of member mean |SHAP| values (an upper bound of the exact "
          "cluster attribution); differences are descriptive and N, X are not applied here.")

    print(f"\n'{PORT}' as a cluster in port-included cells (mean rank among all clusters, over seeds):")
    port_rows = []
    for run in runs:
        if run["destination_port"] == "included":
            ranking = cluster_rankings[(run["name"], run["seed"])]
            port_rows.append({"duplicates": run["duplicates"], "split": run["split"],
                              "rank": float(ranking.loc[ranking["feature"] == PORT, "rank"].iloc[0]),
                              "clusters": len(ranking)})
    print(pd.DataFrame(port_rows).groupby(["duplicates", "split"]).mean()
          .to_string(float_format=lambda value: f"{value:.2f}"))

    print("\nTop 3 clusters per cell (seed 0):")
    for run in runs:
        if run["seed"] == 0:
            top = cluster_rankings[(run["name"], 0)].nsmallest(3, "rank")["feature"]
            print(f"{run['name']}: " + "; ".join(describe(name, members) for name in top))


if __name__ == "__main__":
    main()