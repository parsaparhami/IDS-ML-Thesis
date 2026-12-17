"""Compute the rank-drop threshold N from the training-seed noise-floor runs (read-only)."""
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

run_dir = Path("results/noise_floor/a_training_seed")
columns = [pd.read_csv(path).set_index("feature")["rank"] for path in sorted(run_dir.glob("run_*.csv"))]
table = pd.concat(columns, axis=1).sort_index()  # rows = features, columns = runs
runs = table.shape[1]
print(f"runs: {runs}, features: {table.shape[0]}, pairs: {runs * (runs - 1) // 2}")


def pooled_differences(frame):
    values = []
    for a, b in combinations(range(frame.shape[1]), 2):
        values.extend((frame.iloc[:, a] - frame.iloc[:, b]).abs().tolist())
    return np.asarray(values)


differences = pooled_differences(table)
print(f"pooled rank differences: {len(differences)}")
for q in (50, 90, 95, 99):
    print(f"percentile {q}: {np.percentile(differences, q):.2f}")
print(f"maximum: {differences.max():.0f}")
print(f"N (95th percentile of all features, rounded up): {math.ceil(np.percentile(differences, 95))}")

top = table[table.mean(axis=1) <= 20]
print(f"information only, not used: 95th percentile among the {len(top)} features with mean rank <= 20: "
      f"{np.percentile(pooled_differences(top), 95):.2f}")