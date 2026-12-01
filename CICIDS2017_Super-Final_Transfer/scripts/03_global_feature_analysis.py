from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

CORRELATION_THRESHOLD = 0.95


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_numeric_columns(df):
    """Return numeric columns excluding Label."""
    return [
        column
        for column in df.select_dtypes(include=np.number).columns
        if str(column).strip().lower() != "label"
    ]


def find_duplicate_columns(df):
    """
    Find columns that contain exactly the same values.
    """
    duplicate_pairs = []

    columns = list(df.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            col1 = columns[i]
            col2 = columns[j]

            if df[col1].equals(df[col2]):
                duplicate_pairs.append({
                    "column_1": col1,
                    "column_2": col2
                })

    return duplicate_pairs


def analyze_constant_features(df, filename):
    """
    Find features having only one unique value.
    """
    rows = []

    for column in df.columns:

        if str(column).strip().lower() == "label":
            continue

        unique_count = df[column].nunique(dropna=False)

        if unique_count <= 1:

            value = df[column].iloc[0] if len(df) > 0 else None

            rows.append({
                "file": filename,
                "feature": column,
                "unique_values": unique_count,
                "constant_value": value
            })

    return rows


def analyze_near_constant_features(df, filename):
    """
    Find features where one value occurs in at least 99.5% of rows.
    """
    rows = []

    for column in df.columns:

        if str(column).strip().lower() == "label":
            continue

        frequencies = df[column].value_counts(
            normalize=True,
            dropna=False
        )

        if len(frequencies) == 0:
            continue

        dominant_value_percentage = frequencies.iloc[0]

        if dominant_value_percentage >= 0.995:

            rows.append({
                "file": filename,
                "feature": column,
                "dominant_value_percentage": dominant_value_percentage,
                "dominant_value": frequencies.index[0]
            })

    return rows


def analyze_correlations(df, filename):
    """
    Find highly correlated numerical feature pairs.
    """
    numeric_columns = get_numeric_columns(df)

    if len(numeric_columns) < 2:
        return []

    numeric_df = df[numeric_columns]

    correlation_matrix = numeric_df.corr()

    rows = []

    for i in range(len(correlation_matrix.columns)):

        for j in range(i + 1, len(correlation_matrix.columns)):

            feature_1 = correlation_matrix.columns[i]
            feature_2 = correlation_matrix.columns[j]

            correlation = correlation_matrix.iloc[i, j]

            if pd.notna(correlation) and abs(correlation) >= CORRELATION_THRESHOLD:

                rows.append({
                    "file": filename,
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": correlation,
                    "absolute_correlation": abs(correlation)
                })

    return rows


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    files = sorted(RAW_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            "No Parquet files found in data/raw/"
        )

    print("=" * 70)
    print("GLOBAL FEATURE ANALYSIS")
    print("=" * 70)

    all_constant_features = []
    all_near_constant_features = []
    all_duplicate_columns = []
    all_correlations = []

    for file_path in files:

        print()
        print(f"Analyzing: {file_path.name}")

        df = pd.read_parquet(file_path)

        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")

        # ----------------------------------------------------
        # Constant features
        # ----------------------------------------------------

        constant_features = analyze_constant_features(
            df,
            file_path.name
        )

        all_constant_features.extend(constant_features)

        # ----------------------------------------------------
        # Near-constant features
        # ----------------------------------------------------

        near_constant_features = analyze_near_constant_features(
            df,
            file_path.name
        )

        all_near_constant_features.extend(
            near_constant_features
        )

        # ----------------------------------------------------
        # Duplicate columns
        # ----------------------------------------------------

        duplicate_columns = find_duplicate_columns(df)

        for pair in duplicate_columns:

            pair["file"] = file_path.name

            all_duplicate_columns.append(pair)

        # ----------------------------------------------------
        # Correlation analysis
        # ----------------------------------------------------

        print("Calculating correlations...")

        correlations = analyze_correlations(
            df,
            file_path.name
        )

        all_correlations.extend(correlations)

        print(
            f"Constant features: "
            f"{len(constant_features)}"
        )

        print(
            f"Near-constant features: "
            f"{len(near_constant_features)}"
        )

        print(
            f"Duplicate column pairs: "
            f"{len(duplicate_columns)}"
        )

        print(
            f"Highly correlated pairs: "
            f"{len(correlations)}"
        )

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    constant_df = pd.DataFrame(
        all_constant_features
    )

    near_constant_df = pd.DataFrame(
        all_near_constant_features
    )

    duplicate_df = pd.DataFrame(
        all_duplicate_columns
    )

    correlation_df = pd.DataFrame(
        all_correlations
    )

    constant_output = (
        REPORT_DIR /
        "constant_features_analysis.csv"
    )

    near_constant_output = (
        REPORT_DIR /
        "near_constant_features_analysis.csv"
    )

    duplicate_output = (
        REPORT_DIR /
        "duplicate_columns_analysis.csv"
    )

    correlation_output = (
        REPORT_DIR /
        "correlation_analysis.csv"
    )

    constant_df.to_csv(
        constant_output,
        index=False
    )

    near_constant_df.to_csv(
        near_constant_output,
        index=False
    )

    duplicate_df.to_csv(
        duplicate_output,
        index=False
    )

    correlation_df.to_csv(
        correlation_output,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("GLOBAL FEATURE ANALYSIS COMPLETED")
    print("=" * 70)

    print()
    print("Reports created:")

    print(
        f"1. {constant_output}"
    )

    print(
        f"2. {near_constant_output}"
    )

    print(
        f"3. {duplicate_output}"
    )

    print(
        f"4. {correlation_output}"
    )

    print()
    print("IMPORTANT:")
    print(
        "No files inside data/raw/ were modified."
    )


if __name__ == "__main__":
    main()