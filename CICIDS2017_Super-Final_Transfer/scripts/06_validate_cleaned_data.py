from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPECTED REMOVED FEATURES
# ============================================================

REMOVED_FEATURES = [
    "Bwd_PSH_Flags",
    "Bwd_URG_Flags",
    "Fwd_Avg_Bytes_Bulk",
    "Fwd_Avg_Packets_Bulk",
    "Fwd_Avg_Bulk_Rate",
    "Bwd_Avg_Bytes_Bulk",
    "Bwd_Avg_Packets_Bulk",
    "Bwd_Avg_Bulk_Rate",
    "Subflow_Fwd_Packets",
    "Subflow_Bwd_Packets",
    "Avg_Fwd_Segment_Size",
    "Avg_Bwd_Segment_Size",
    "SYN_Flag_Count",
    "CWE_Flag_Count",
]


# ============================================================
# VALIDATION
# ============================================================

results = []

raw_files = sorted(RAW_DIR.glob("*.parquet"))

if not raw_files:
    raise FileNotFoundError("No raw parquet files found.")


print("=" * 70)
print("CIC-IDS2017 CLEANED DATA VALIDATION")
print("=" * 70)


for raw_path in raw_files:

    cleaned_name = (
        raw_path.stem +
        "-cleaned.parquet"
    )

    cleaned_path = CLEANED_DIR / cleaned_name

    print("\n" + "-" * 70)
    print(f"File: {raw_path.name}")
    print("-" * 70)

    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"Cleaned file not found: {cleaned_path}"
        )

    # --------------------------------------------------------
    # READ BOTH FILES
    # --------------------------------------------------------

    raw_df = pd.read_parquet(
        raw_path,
        engine="pyarrow"
    )

    cleaned_df = pd.read_parquet(
        cleaned_path,
        engine="pyarrow"
    )

    # --------------------------------------------------------
    # ROW COUNT
    # --------------------------------------------------------

    raw_rows = len(raw_df)
    cleaned_rows = len(cleaned_df)

    rows_match = raw_rows == cleaned_rows

    # --------------------------------------------------------
    # COLUMN COUNT
    # --------------------------------------------------------

    raw_columns = len(raw_df.columns)
    cleaned_columns = len(cleaned_df.columns)

    expected_cleaned_columns = (
        raw_columns - len(REMOVED_FEATURES)
    )

    columns_match = (
        cleaned_columns == expected_cleaned_columns
    )

    # --------------------------------------------------------
    # LABEL COLUMN
    # --------------------------------------------------------

    label_present = "Label" in cleaned_df.columns

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    missing_values = int(
        cleaned_df.isna().sum().sum()
    )

    missing_ok = missing_values == 0

    # --------------------------------------------------------
    # INFINITE VALUES
    # --------------------------------------------------------

    numeric_df = cleaned_df.select_dtypes(
        include=[np.number]
    )

    infinite_values = int(
        np.isinf(numeric_df.to_numpy()).sum()
    )

    infinite_ok = infinite_values == 0

    # --------------------------------------------------------
    # DUPLICATE ROWS
    # --------------------------------------------------------

    duplicate_rows = int(
        cleaned_df.duplicated().sum()
    )

    duplicates_ok = duplicate_rows == 0

    # --------------------------------------------------------
    # DUPLICATE COLUMN NAMES
    # --------------------------------------------------------

    duplicate_column_names = (
        cleaned_df.columns[
            cleaned_df.columns.duplicated()
        ]
        .tolist()
    )

    duplicate_columns_ok = (
        len(duplicate_column_names) == 0
    )

    # --------------------------------------------------------
    # REMOVED FEATURES CHECK
    # --------------------------------------------------------

    remaining_removed_features = [
        feature
        for feature in REMOVED_FEATURES
        if feature in cleaned_df.columns
    ]

    removed_features_ok = (
        len(remaining_removed_features) == 0
    )

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    raw_labels = (
        raw_df["Label"]
        .astype("string")
        .str.strip()
        .replace({
            "Web Attack � Brute Force":
                "Web Attack - Brute Force",

            "Web Attack � Sql Injection":
                "Web Attack - Sql Injection",

            "Web Attack � XSS":
                "Web Attack - XSS",
        })
        .value_counts()
        .sort_index()
    )

    cleaned_labels = (
        cleaned_df["Label"]
        .astype("string")
        .str.strip()
        .value_counts()
        .sort_index()
    )

    class_counts_match = raw_labels.equals(
        cleaned_labels
    )

    # --------------------------------------------------------
    # OVERALL STATUS
    # --------------------------------------------------------

    all_checks_passed = all([
        rows_match,
        columns_match,
        label_present,
        missing_ok,
        infinite_ok,
        duplicates_ok,
        duplicate_columns_ok,
        removed_features_ok,
        class_counts_match,
    ])

    status = "PASS" if all_checks_passed else "FAIL"

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print(f"Raw rows              : {raw_rows:,}")
    print(f"Cleaned rows          : {cleaned_rows:,}")
    print(f"Rows match            : {rows_match}")

    print(f"Raw columns           : {raw_columns}")
    print(f"Cleaned columns       : {cleaned_columns}")
    print(f"Expected columns      : {expected_cleaned_columns}")
    print(f"Columns match         : {columns_match}")

    print(f"Label present         : {label_present}")
    print(f"Missing values        : {missing_values}")
    print(f"Infinite values       : {infinite_values}")
    print(f"Duplicate rows        : {duplicate_rows}")
    print(
        f"Duplicate column names: "
        f"{duplicate_column_names}"
    )

    print(
        f"Remaining removed features: "
        f"{remaining_removed_features}"
    )

    print(f"Class counts match    : {class_counts_match}")

    print(f"\nSTATUS: {status}")

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    results.append({
        "file": raw_path.name,
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "rows_match": rows_match,
        "raw_columns": raw_columns,
        "cleaned_columns": cleaned_columns,
        "expected_cleaned_columns": expected_cleaned_columns,
        "columns_match": columns_match,
        "label_present": label_present,
        "missing_values": missing_values,
        "infinite_values": infinite_values,
        "duplicate_rows": duplicate_rows,
        "duplicate_column_names": str(
            duplicate_column_names
        ),
        "remaining_removed_features": str(
            remaining_removed_features
        ),
        "class_counts_match": class_counts_match,
        "status": status,
    })


# ============================================================
# SAVE REPORT
# ============================================================

validation_df = pd.DataFrame(results)

validation_path = (
    REPORTS_DIR /
    "cleaned_data_validation.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)


# ============================================================
# FINAL STATUS
# ============================================================

if not all(
    validation_df["status"] == "PASS"
):
    print("\n" + "=" * 70)
    print("VALIDATION FAILED")
    print("=" * 70)

    raise SystemExit(
        "At least one validation check failed. "
        "Do not continue to model training."
    )


print("\n" + "=" * 70)
print("ALL VALIDATION CHECKS PASSED")
print("=" * 70)

print(
    f"\nValidation report saved to:\n"
    f"{validation_path}"
)

print("\nYou can now safely proceed to dataset combination.")