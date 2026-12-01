"""
08_class_imbalance_analysis.py

Purpose:
    Analyze class imbalance in the combined CIC-IDS2017 dataset.

Input:
    data/cleaned/CICIDS2017_cleaned_master.parquet

Outputs:
    reports/class_imbalance_analysis.csv

Important:
    - No data is modified.
    - No rows are removed.
    - No SMOTE is applied.
    - No train/test split is performed.
    - No scaling is performed.
"""

from pathlib import Path
import sys

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "CICIDS2017_cleaned_master.parquet"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_REPORT = (
    REPORTS_DIR
    / "class_imbalance_analysis.csv"
)

LABEL_COLUMN = "Label"

EXPECTED_ROWS = 2_313_810
EXPECTED_COLUMNS = 64


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 CLASS IMBALANCE ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Check master dataset
    # --------------------------------------------------------

    if not MASTER_FILE.exists():

        print("\nERROR: Master dataset not found:")
        print(MASTER_FILE)

        sys.exit(1)

    print("\nMaster dataset:")
    print(f"  {MASTER_FILE}")

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nLoading master dataset...")

    df = pd.read_parquet(MASTER_FILE)

    print("Dataset loaded successfully.")

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    rows = len(df)
    columns = len(df.columns)

    print(
        f"\nRows    : {rows:,}"
    )

    print(
        f"Columns : {columns}"
    )

    if rows != EXPECTED_ROWS:

        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows, "
            f"but found {rows:,}."
        )

    if columns != EXPECTED_COLUMNS:

        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} columns, "
            f"but found {columns}."
        )

    if LABEL_COLUMN not in df.columns:

        raise ValueError(
            f"'{LABEL_COLUMN}' column not found."
        )

    # --------------------------------------------------------
    # Class counts
    # --------------------------------------------------------

    class_counts = (
        df[LABEL_COLUMN]
        .value_counts()
        .sort_values(ascending=False)
    )

    total_samples = len(df)

    # --------------------------------------------------------
    # Build analysis
    # --------------------------------------------------------

    analysis = []

    largest_class_count = int(
        class_counts.iloc[0]
    )

    for rank, (label, count) in enumerate(
        class_counts.items(),
        start=1
    ):

        count = int(count)

        percentage = (
            count
            / total_samples
            * 100
        )

        imbalance_ratio = (
            largest_class_count
            / count
        )

        if count < 50:

            category = "Extremely Rare"

        elif count < 500:

            category = "Very Rare"

        elif count < 5_000:

            category = "Rare"

        elif count < 50_000:

            category = "Minority"

        elif percentage < 5:

            category = "Moderate Minority"

        else:

            category = "Majority"

        analysis.append({
            "rank": rank,
            "label": label,
            "sample_count": count,
            "percentage": percentage,
            "imbalance_ratio_vs_largest_class":
                imbalance_ratio,
            "class_category": category
        })

    analysis_df = pd.DataFrame(analysis)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)

    for _, row in analysis_df.iterrows():

        print(
            f"{int(row['rank']):2d}. "
            f"{row['label']}: "
            f"{int(row['sample_count']):,} "
            f"({row['percentage']:.4f}%) "
            f"| {row['class_category']}"
        )

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("IMBALANCE SUMMARY")
    print("=" * 70)

    print(
        f"\nTotal samples        : "
        f"{total_samples:,}"
    )

    print(
        f"Number of classes    : "
        f"{len(class_counts)}"
    )

    print(
        f"Largest class        : "
        f"{class_counts.index[0]}"
    )

    print(
        f"Largest class count  : "
        f"{largest_class_count:,}"
    )

    print(
        f"Smallest class       : "
        f"{class_counts.index[-1]}"
    )

    print(
        f"Smallest class count : "
        f"{int(class_counts.iloc[-1]):,}"
    )

    print(
        f"\nLargest/smallest "
        f"imbalance ratio     : "
        f"{largest_class_count / class_counts.iloc[-1]:,.2f}:1"
    )

    # --------------------------------------------------------
    # Rare classes
    # --------------------------------------------------------

    extremely_rare = analysis_df[
        analysis_df["class_category"]
        == "Extremely Rare"
    ]

    very_rare = analysis_df[
        analysis_df["class_category"]
        == "Very Rare"
    ]

    print(
        f"\nExtremely rare classes "
        f"(<50 samples): "
        f"{len(extremely_rare)}"
    )

    for label in extremely_rare["label"]:

        count = int(
            analysis_df.loc[
                analysis_df["label"] == label,
                "sample_count"
            ].iloc[0]
        )

        print(
            f"  - {label}: {count:,}"
        )

    print(
        f"\nVery rare classes "
        f"(50–499 samples): "
        f"{len(very_rare)}"
    )

    for label in very_rare["label"]:

        count = int(
            analysis_df.loc[
                analysis_df["label"] == label,
                "sample_count"
            ].iloc[0]
        )

        print(
            f"  - {label}: {count:,}"
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    analysis_df.to_csv(
        OUTPUT_REPORT,
        index=False
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        f"\nReport saved to:"
        f"\n  {OUTPUT_REPORT}"
    )

    print("\nImportant:")
    print("- Dataset was not modified.")
    print("- No rows were removed.")
    print("- No SMOTE was applied.")
    print("- No scaling was applied.")
    print("- No train/test split was performed.")

    print(
        "\nClass imbalance analysis is complete."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()