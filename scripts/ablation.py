"""Cluster ablation for artefact criterion (ii) (Amendment 5, section 22.7). Retrains the fully controlled
cell C4 without one cluster and scores it on the common test set T, paired with the full C4 run."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
import metrics
from ablation import ablated_columns, fit_and_score, loss_summary
from headline import CELLS, PORT, build_cell_pool, digest, row_hashes, split_pool, stratification_labels

MARGIN_PP = 0.06
DEFAULT_COMBOS = ["rf:C06", "rf:C23", "xgb:C09", "xgb:C31", "xgb:C01", "xgb:C05"]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--combos", nargs="+", default=DEFAULT_COMBOS, help="model:cluster, e.g. rf:C06")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--headline-dir", type=Path, default=Path("results/headline"))
    parser.add_argument("--clusters", type=Path, default=Path("results/analysis/feature_clusters.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/ablation"))
    parser.add_argument("--subsample", type=int, default=None, help="pilot only")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path):
    return path if path.is_absolute() else PROJECT_DIR / path


def main():
    args = arguments()
    headline_dir, out_dir = resolve(args.headline_dir), resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters = pd.read_csv(resolve(args.clusters))
    combos = [item.split(":") for item in args.combos]
    for model_name, cluster_id in combos:
        if model_name not in ("rf", "xgb") or cluster_id not in set(clusters["cluster"]):
            raise ValueError(f"Bad combination {model_name}:{cluster_id}")

    print("Loading data once...")
    X, y, groups = data.load(PROJECT_DIR / "data" / "processed" / "identified_flows.parquet",
                             include_destination_port=True)
    if args.subsample:
        codes = pd.factorize(y)[0]
        keep, _ = train_test_split(np.arange(len(y)), train_size=args.subsample,
                                   stratify=stratification_labels(codes), random_state=0)
        keep = np.sort(keep)
        X, y, groups = (part.iloc[keep].reset_index(drop=True) for part in (X, y, groups))
    y_codes = pd.factorize(y)[0]
    y_binary = metrics.binarize_labels(y)
    groups_codes = pd.factorize(groups)[0]
    hash_no_port = row_hashes(X, y_codes, True)
    population_key = hashlib.sha256(hash_no_port.tobytes() + groups_codes.tobytes()).hexdigest()[:12]
    settings = {"n_estimators": args.n_estimators, "class_weight": "balanced"}
    c4_columns = [c for c in X.columns if c != PORT]
    total = len(args.seeds) * len(combos)
    finished = 0
    started = time.perf_counter()

    for seed in args.seeds:
        cache = headline_dir / "tests" / f"test_seed{seed}_{population_key}.npz"
        if not cache.exists():
            raise FileNotFoundError(f"Common test set for seed {seed} not found: {cache}")
        test_idx = np.load(cache)["test_idx"]
        pending = [(m, c) for m, c in combos
                   if args.overwrite or not (out_dir / f"{m}_{c}_seed{seed}.json").exists()]
        finished += len(combos) - len(pending)
        if not pending:
            continue
        pool = build_cell_pool(CELLS["C4"], groups_codes, hash_no_port, test_idx)
        train_idx, val_idx = split_pool(pool, y_codes, groups_codes, CELLS["C4"]["split"], seed)
        for model_name, cluster_id in pending:
            full = json.loads((headline_dir / "runs" / f"C4_{model_name}_seed{seed}.json").read_text())
            if full["train_size"] != len(train_idx) or full["test_set_digest"] != digest(test_idx):
                raise ValueError("The C4 training rows or test set differ from the headline run")
            columns, removed = ablated_columns(c4_columns, clusters, cluster_id)
            scores, fit_seconds = fit_and_score(X, y_binary, columns, train_idx, test_idx, model_name,
                                                seed, settings)
            full_f1 = full["metrics_test"]["macro_f1"]
            result = {"model": model_name, "cluster": cluster_id, "removed_features": removed,
                      "seed": seed, "n_features": len(columns), "metrics_test": scores,
                      "full_c4_macro_f1_test": full_f1,
                      "loss_pp": (full_f1 - scores["macro_f1"]) * 100,
                      "test_set_digest": digest(test_idx), "fit_seconds": fit_seconds}
            (out_dir / f"{model_name}_{cluster_id}_seed{seed}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8")
            finished += 1
            print(f"[{finished}/{total}] {model_name} without {cluster_id} seed {seed}: "
                  f"{time.perf_counter() - started:.1f}s elapsed, loss {result['loss_pp']:.4f} pp")

    rows = []
    for model_name, cluster_id in combos:
        losses = [json.loads(p.read_text())["loss_pp"]
                  for p in sorted(out_dir.glob(f"{model_name}_{cluster_id}_seed*.json"))]
        if len(losses) >= 2:
            rows.append({"model": model_name, "cluster": cluster_id,
                         "features": ", ".join(ablated_columns(c4_columns, clusters, cluster_id)[1]),
                         **loss_summary(losses, MARGIN_PP)})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nCriterion (ii): mean macro-F1 loss on T when the cluster is removed from C4 "
          f"(holds if below {MARGIN_PP} pp):")
    print(summary.drop(columns=["features"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()