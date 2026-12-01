from pathlib import Path
import pandas as pd
import numpy as np
import unicodedata


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
REPORTS_DIR = PROJECT_ROOT / "reports"

CLEANED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURES TO REMOVE
# ============================================================

# These were found to be globally constant across the dataset.
# They contain no useful variation for a supervised ML model.

GLOBAL_CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]


# Exact duplicate relationships found across all 8 files.
#
# Format:
#     feature_to_remove : feature_to_keep
#
# We remove only one member of each pair because the two
# columns contain exactly the same values.

DUPLICATE_FEATURE_MAP = {
    "Subflow Fwd Packets": "Total Fwd Packets",
    "Subflow Bwd Packets": "Total Backward Packets",
    "Avg Fwd Segment Size": "Fwd Packet Length Mean",
    "Avg Bwd Segment Size": "Bwd Packet Length Mean",
    "SYN Flag Count": "Fwd PSH Flags",
    "CWE Flag Count": "Fwd URG Flags",
}


# ============================================================
# LABEL NORMALIZATION
# ============================================================

# The original audit showed replacement characters (�) in
# the three Web Attack labels.
#
# This changes ONLY the label representation.
# Raw files are never modified.

LABEL_NORMALIZATION_MAP = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def standardize_column_name(name):
    """
    Standardize column names without changing their meaning.

    Example:
        "Flow Bytes/s" -> "Flow_Bytes_s"
        "Total Fwd Packets" -> "Total_Fwd_Packets"
    """

    name = str(name).strip()

    # Unicode normalization
    name = unicodedata.normalize("NFKC", name)

    # Replace common separators
    name = name.replace("/", "_")
    name = name.replace("\\", "_")
    name = name.replace("-", "_")
    name = name.replace(" ", "_")

    # Remove characters that are not alphanumeric or underscore
    name = "".join(
        char if char.isalnum() or char == "_" else "_"
        for char in name
    )

    # Collapse repeated underscores
    while "__" in name:
        name = name.replace("__", "_")

    return name.strip("_")


def standardize_columns(df):
    """
    Standardize all column names and make sure that the
    transformation did not create duplicate column names.
    """

    original_columns = list(df.columns)

    standardized_columns = [
        standardize_column_name(col)
        for col in original_columns
    ]

    if len(standardized_columns) != len(set(standardized_columns)):
        duplicates = pd.Series(standardized_columns)
        duplicates = duplicates[duplicates.duplicated()].unique().tolist()

        raise ValueError(
            "Column-name standardization created duplicate names: "
            f"{duplicates}"
        )

    rename_map = dict(zip(original_columns, standardized_columns))

    df = df.rename(columns=rename_map)

    return df, rename_map


def check_required_columns(df, required_columns):
    """
    Verify that all expected columns exist.
    """

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing after standardization: {missing}"
        )


def normalize_labels(df):
    """
    Normalize known malformed Web Attack labels.
    """

    if "Label" not in df.columns:
        raise ValueError("Label column not found.")

    df["Label"] = (
        df["Label"]
        .astype("string")
        .str.strip()
    )

    before_counts = df["Label"].value_counts(dropna=False)

    df["Label"] = df["Label"].replace(
        LABEL_NORMALIZATION_MAP
    )

    after_counts = df["Label"].value_counts(dropna=False)

    return df, before_counts, after_counts


def verify_no_missing_or_infinite(df):
    """
    Final quality check.
    """

    missing_values = int(df.isna().sum().sum())

    numeric_df = df.select_dtypes(include=[np.number])

    infinite_values = int(
        np.isinf(numeric_df.to_numpy()).sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    return (
        missing_values,
        infinite_values,
        duplicate_rows
    )


def verify_constant_feature(df, column):
    """
    Verify that a candidate constant feature is actually constant.
    """

    if column not in df.columns:
        return False

    return df[column].nunique(dropna=False) <= 1


def verify_duplicate_feature(df, remove_col, keep_col):
    """
    Verify that two columns are exactly identical.
    """

    if remove_col not in df.columns:
        return False

    if keep_col not in df.columns:
        return False

    return df[remove_col].equals(df[keep_col])


# ============================================================
# MAIN CLEANING PROCESS
# ============================================================

def main():

    parquet_files = sorted(RAW_DIR.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found in {RAW_DIR}"
        )

    print("=" * 70)
    print("CIC-IDS2017 CLEANING PIPELINE")
    print("=" * 70)

    print(f"\nRaw directory    : {RAW_DIR}")
    print(f"Cleaned directory: {CLEANED_DIR}")
    print(f"Reports directory: {REPORTS_DIR}")

    print(f"\nFound {len(parquet_files)} parquet files.")

    # --------------------------------------------------------
    # REPORT STORAGE
    # --------------------------------------------------------

    cleaning_summary = []
    removed_features_report = []
    transformations_report = []

    class_before_report = []
    class_after_report = []

    final_quality_report = []

    # --------------------------------------------------------
    # PROCESS EACH FILE
    # --------------------------------------------------------

    for file_path in parquet_files:

        print("\n" + "-" * 70)
        print(f"Processing: {file_path.name}")
        print("-" * 70)

        # IMPORTANT:
        # Read only. Never write to RAW_DIR.
        df = pd.read_parquet(
            file_path,
            engine="pyarrow"
        )

        rows_before = len(df)
        columns_before = len(df.columns)

        print(f"Rows before cleaning   : {rows_before:,}")
        print(f"Columns before cleaning: {columns_before}")

        # ----------------------------------------------------
        # ORIGINAL LABEL DISTRIBUTION
        # ----------------------------------------------------

        label_counts_before = (
            df["Label"]
            .value_counts(dropna=False)
        )

        for label, count in label_counts_before.items():

            class_before_report.append({
                "file": file_path.name,
                "label": str(label),
                "count": int(count),
                "percentage": round(
                    count / rows_before * 100,
                    6
                )
            })

        # ----------------------------------------------------
        # STANDARDIZE COLUMN NAMES
        # ----------------------------------------------------

        df, rename_map = standardize_columns(df)

        transformations_report.append({
            "file": file_path.name,
            "transformation": "column_name_standardization",
            "details": "Standardized column names for reproducible Python processing.",
            "rows_before": rows_before,
            "rows_after": len(df),
            "columns_before": columns_before,
            "columns_after": len(df.columns)
        })

        # ----------------------------------------------------
        # LABEL NORMALIZATION
        # ----------------------------------------------------

        df, labels_before, labels_after = normalize_labels(df)

        label_changes = []

        for old_label, new_label in LABEL_NORMALIZATION_MAP.items():

            old_count = int(labels_before.get(old_label, 0))
            new_count = int(labels_after.get(new_label, 0))

            if old_count > 0:

                label_changes.append(
                    f"{old_label} -> {new_label} "
                    f"({old_count:,} rows)"
                )

        if label_changes:

            transformations_report.append({
                "file": file_path.name,
                "transformation": "label_normalization",
                "details": "; ".join(label_changes),
                "rows_before": rows_before,
                "rows_after": len(df),
                "columns_before": columns_before,
                "columns_after": len(df.columns)
            })

        # ----------------------------------------------------
        # VERIFY CONSTANT FEATURES
        # ----------------------------------------------------

        for feature in GLOBAL_CONSTANT_FEATURES:

            standardized_feature = standardize_column_name(feature)

            if standardized_feature not in df.columns:

                raise ValueError(
                    f"Expected constant feature not found: "
                    f"{feature} -> {standardized_feature}"
                )

            is_constant = verify_constant_feature(
                df,
                standardized_feature
            )

            if not is_constant:

                raise ValueError(
                    f"Safety check failed: "
                    f"{feature} is NOT constant in "
                    f"{file_path.name}"
                )

        # ----------------------------------------------------
        # REMOVE GLOBAL CONSTANT FEATURES
        # ----------------------------------------------------

        for feature in GLOBAL_CONSTANT_FEATURES:

            standardized_feature = standardize_column_name(feature)

            unique_values = int(
                df[standardized_feature]
                .nunique(dropna=False)
            )

            removed_features_report.append({
                "file": file_path.name,
                "feature": standardized_feature,
                "reason": "Constant feature",
                "verification": "Verified constant before removal",
                "unique_values_before": unique_values
            })

            df.drop(
                columns=[standardized_feature],
                inplace=True
            )

        # ----------------------------------------------------
        # VERIFY AND REMOVE EXACT DUPLICATE FEATURES
        # ----------------------------------------------------

        for remove_feature, keep_feature in DUPLICATE_FEATURE_MAP.items():

            remove_col = standardize_column_name(
                remove_feature
            )

            keep_col = standardize_column_name(
                keep_feature
            )

            is_duplicate = verify_duplicate_feature(
                df,
                remove_col,
                keep_col
            )

            if not is_duplicate:

                raise ValueError(
                    f"Safety check failed: "
                    f"{remove_feature} != {keep_feature} "
                    f"in {file_path.name}"
                )

            removed_features_report.append({
                "file": file_path.name,
                "feature": remove_col,
                "reason": "Exact duplicate feature",
                "verification": (
                    f"Verified identical to {keep_col} "
                    f"before removal"
                ),
                "unique_values_before": int(
                    df[remove_col].nunique(dropna=False)
                )
            })

            df.drop(
                columns=[remove_col],
                inplace=True
            )

        # ----------------------------------------------------
        # POST-CLEANING QUALITY CHECK
        # ----------------------------------------------------

        (
            missing_values,
            infinite_values,
            duplicate_rows
        ) = verify_no_missing_or_infinite(df)

        if missing_values != 0:
            raise ValueError(
                f"Missing values detected after cleaning "
                f"in {file_path.name}: {missing_values}"
            )

        if infinite_values != 0:
            raise ValueError(
                f"Infinite values detected after cleaning "
                f"in {file_path.name}: {infinite_values}"
            )

        if duplicate_rows != 0:
            raise ValueError(
                f"Duplicate rows detected after cleaning "
                f"in {file_path.name}: {duplicate_rows}"
            )

        # ----------------------------------------------------
        # ROW COUNT SAFETY CHECK
        # ----------------------------------------------------

        rows_after = len(df)

        if rows_before != rows_after:

            raise ValueError(
                f"Row count changed unexpectedly in "
                f"{file_path.name}: "
                f"{rows_before} -> {rows_after}"
            )

        columns_after = len(df.columns)

        # ----------------------------------------------------
        # CLEANED LABEL DISTRIBUTION
        # ----------------------------------------------------

        label_counts_after = (
            df["Label"]
            .value_counts(dropna=False)
        )

        for label, count in label_counts_after.items():

            class_after_report.append({
                "file": file_path.name,
                "label": str(label),
                "count": int(count),
                "percentage": round(
                    count / rows_after * 100,
                    6
                )
            })

        # ----------------------------------------------------
        # SAVE CLEANED FILE
        # ----------------------------------------------------

        output_name = (
            file_path.stem +
            "-cleaned.parquet"
        )

        output_path = CLEANED_DIR / output_name

        df.to_parquet(
            output_path,
            engine="pyarrow",
            compression="snappy",
            index=False
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        cleaning_summary.append({
            "file": file_path.name,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "columns_before": columns_before,
            "columns_after": columns_after,
            "rows_removed": rows_before - rows_after,
            "columns_removed": columns_before - columns_after,
            "missing_values_after": missing_values,
            "infinite_values_after": infinite_values,
            "duplicate_rows_after": duplicate_rows,
            "output_file": str(
                output_path.relative_to(PROJECT_ROOT)
            )
        })

        final_quality_report.append({
            "file": file_path.name,
            "rows": rows_after,
            "columns": columns_after,
            "missing_values": missing_values,
            "infinite_values": infinite_values,
            "duplicate_rows": duplicate_rows,
            "number_of_classes": int(
                df["Label"].nunique()
            )
        })

        print(f"Rows after cleaning    : {rows_after:,}")
        print(f"Columns after cleaning : {columns_after}")
        print(f"Rows removed            : {rows_before - rows_after:,}")
        print(f"Columns removed         : {columns_before - columns_after}")
        print(f"Missing values          : {missing_values}")
        print(f"Infinite values         : {infinite_values}")
        print(f"Duplicate rows          : {duplicate_rows}")
        print(f"Saved to                : {output_path}")

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    pd.DataFrame(cleaning_summary).to_csv(
        REPORTS_DIR / "cleaning_summary.csv",
        index=False
    )

    pd.DataFrame(removed_features_report).to_csv(
        REPORTS_DIR / "removed_features.csv",
        index=False
    )

    pd.DataFrame(transformations_report).to_csv(
        REPORTS_DIR / "cleaning_transformations.csv",
        index=False
    )

    pd.DataFrame(class_before_report).to_csv(
        REPORTS_DIR / "class_distribution_before.csv",
        index=False
    )

    pd.DataFrame(class_after_report).to_csv(
        REPORTS_DIR / "class_distribution_after.csv",
        index=False
    )

    pd.DataFrame(final_quality_report).to_csv(
        REPORTS_DIR / "final_quality_report.csv",
        index=False
    )

    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print("\n" + "=" * 70)
    print("CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nCleaned files:")
    for path in sorted(CLEANED_DIR.glob("*-cleaned.parquet")):
        print(f"  {path.name}")

    print("\nReports created:")
    print("  reports/cleaning_summary.csv")
    print("  reports/removed_features.csv")
    print("  reports/cleaning_transformations.csv")
    print("  reports/class_distribution_before.csv")
    print("  reports/class_distribution_after.csv")
    print("  reports/final_quality_report.csv")

    print("\nIMPORTANT:")
    print("- Raw files were read only and were NOT modified.")
    print("- No SMOTE was applied.")
    print("- No scaling was applied.")
    print("- No correlation-based feature deletion was applied.")
    print("- Row count must remain unchanged.")
    print("- Constant and exact duplicate features were removed only")
    print("  after explicit verification.")


if __name__ == "__main__":
    main()