from pathlib import Path
import sys

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import data


def main() -> None:
    dataset_path = PROJECT_DIR / "data" / "processed" / "identified_flows.parquet"
    X, y, groups = data.load(dataset_path)

    lines = []

    def report(message: str) -> None:
        print(message)
        lines.append(message)

    group_sizes = groups.value_counts(sort=False)
    report(f"Distinct five-tuple groups: {len(group_sizes):,}")
    report(f"Groups with exactly 1 flow: {int(group_sizes.eq(1).sum()):,}")
    report(f"Minimum flows per group: {int(group_sizes.min()):,}")
    report(f"Median flows per group: {group_sizes.median():,.3f}")
    report(f"Mean flows per group: {group_sizes.mean():,.6f}")
    report(f"90th percentile flows per group: {group_sizes.quantile(0.90):,.3f}")
    report(f"99th percentile flows per group: {group_sizes.quantile(0.99):,.3f}")
    report(f"Maximum flows per group: {int(group_sizes.max()):,}")
    report("Five largest group sizes: " + ", ".join(
        f"{int(size):,}" for size in group_sizes.nlargest(5)
    ))

    duplicate_mask = X.duplicated(keep="first")
    duplicate_rows = int(duplicate_mask.sum())
    feature_label_frame = X.copy()
    feature_label_frame["__target_label__"] = y.to_numpy()
    grouped_duplicates = feature_label_frame.groupby(
        list(X.columns), sort=False, dropna=False
    )
    duplicate_group_sizes = grouped_duplicates.size()
    duplicate_groups = int(duplicate_group_sizes.gt(1).sum())
    mixed_label_groups = int(
        grouped_duplicates["__target_label__"].nunique().gt(1).sum()
    )

    report(f"Rows duplicate of an earlier X row: {duplicate_rows:,}")
    report(f"Distinct duplicate X groups: {duplicate_groups:,}")
    report(f"Duplicate X groups with multiple labels: {mixed_label_groups:,}")

    output_path = PROJECT_DIR / "results" / "group_stats.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
