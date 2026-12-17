"""Compute the macro-F1 threshold X from the 10-seed reference runs (read-only)."""
import json
import math
from pathlib import Path

import numpy as np

scores = []
for seed in range(10):
    path = Path(f"results/runs/ref_rf_group_seed{seed}_sub500000.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    scores.append(result["metrics"]["macro_f1"] * 100)
    print(f"seed {seed}: macro-F1 = {scores[-1]:.4f} %")

values = np.asarray(scores)
std = values.std(ddof=1)
print(f"mean = {values.mean():.4f} %")
print(f"sample standard deviation = {std:.4f} percentage points")
print(f"2 x standard deviation = {2 * std:.4f} percentage points")
print(f"X (2 x std, rounded up to two decimals) = {math.ceil(2 * std * 100) / 100:.2f} percentage points")