from pathlib import Path
import sys
import time

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data
from split import audit_overlap, group_split, random_stratified_split


def main() -> None:
    dataset_path = PROJECT_DIR / "data" / "processed" / "identified_flows.parquet"
    started = time.perf_counter()
    X, y, groups = data.load(dataset_path)
    load_seconds = time.perf_counter() - started

    lines = []

    def report(line: str) -> None:
        print(line)
        lines.append(line)

    report(f"Loader time: {load_seconds:.6f} seconds")
    report(f"Loaded rows: {len(y):,}; X shape: {X.shape}")

    rare_labels = [
        label for label in pd.unique(y)
        if any(term in str(label).casefold() for term in ("heartbleed", "sql injection", "infiltration"))
    ]

    splitters = (
        ("Random stratified", lambda: random_stratified_split(y, 42, groups)),
        ("Group", lambda: group_split(y, groups, 42)),
    )
    for name, split_call in splitters:
        started = time.perf_counter()
        split = split_call()
        elapsed = time.perf_counter() - started
        report(f"\n{name} split (seed=42): {elapsed:.6f} seconds")
        for part in ("train", "val", "test"):
            count = len(split[part])
            report(f"{part}: {count:,} rows ({count / len(y) * 100:.3f}%)")
        report(f"Group overlap: {audit_overlap(groups, split)}")
        report("Rare-label counts:")
        for label in rare_labels:
            counts = {part: int(y.iloc[split[part]].eq(label).sum()) for part in ("train", "val", "test")}
            report(f"{label}: {counts}")

    output_path = PROJECT_DIR / "results" / "split_check.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
