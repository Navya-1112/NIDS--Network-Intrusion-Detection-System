"""
10_training_data_audit.py

Training / Testing Data Audit for CIC-IDS2017.

Purpose
-------
Perform a READ-ONLY audit of the finalized stratified train/test datasets
before model training.

Input
-----
data/cleaned/train.parquet
data/cleaned/test.parquet

Outputs
-------
reports/training_data_audit_summary.csv
reports/training_data_schema.csv
reports/training_data_feature_statistics.csv
reports/training_data_distribution_comparison.csv
reports/training_data_class_distribution.csv

Important
---------
- This script DOES NOT modify train.parquet.
- This script DOES NOT modify test.parquet.
- This script DOES NOT modify the master dataset.
- No SMOTE is applied.
- No scaling is applied.
- No feature selection is performed.
- No rows are removed.
- No values are changed.
- Data is processed in batches to reduce memory usage.
"""


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import sys
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_DIR = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
)

REPORTS_DIR = (
    PROJECT_ROOT
    / "reports"
)

TRAIN_FILE = (
    CLEANED_DIR
    / "train.parquet"
)

TEST_FILE = (
    CLEANED_DIR
    / "test.parquet"
)


# ============================================================
# SETTINGS
# ============================================================

LABEL_COLUMN = "Label"

EXPECTED_TRAIN_ROWS = 1_851_049
EXPECTED_TEST_ROWS = 462_761
EXPECTED_TOTAL_ROWS = 2_313_810

EXPECTED_COLUMNS = 64

BATCH_SIZE = 50_000

# Numerical tolerance used when deciding whether two floating-point
# values are effectively identical.
EPSILON = 1e-12


# ============================================================
# OUTPUT REPORTS
# ============================================================

AUDIT_SUMMARY_REPORT = (
    REPORTS_DIR
    / "training_data_audit_summary.csv"
)

SCHEMA_REPORT = (
    REPORTS_DIR
    / "training_data_schema.csv"
)

FEATURE_STATS_REPORT = (
    REPORTS_DIR
    / "training_data_feature_statistics.csv"
)

DISTRIBUTION_REPORT = (
    REPORTS_DIR
    / "training_data_distribution_comparison.csv"
)

CLASS_DISTRIBUTION_REPORT = (
    REPORTS_DIR
    / "training_data_class_distribution.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_parquet_metadata(file_path):
    """
    Read Parquet metadata without loading the complete dataset.
    """

    parquet_file = pq.ParquetFile(file_path)

    rows = parquet_file.metadata.num_rows
    columns = parquet_file.schema_arrow.names

    return parquet_file, rows, columns


def check_numeric_dtype(series):
    """
    Determine whether a pandas Series is numeric.
    """

    return pd.api.types.is_numeric_dtype(series)


def safe_float(value):
    """
    Convert numerical values to Python float safely.
    """

    if value is None:
        return np.nan

    try:
        return float(value)
    except Exception:
        return np.nan


# ============================================================
# ONLINE STATISTICS
# ============================================================

class RunningStatistics:
    """
    Memory-efficient statistics accumulator.

    Keeps:
        count
        missing
        infinite
        min
        max
        sum
        sum of squares

    Statistics are calculated incrementally over batches.
    """

    def __init__(self):
        self.count = 0
        self.missing = 0
        self.infinite = 0

        self.minimum = np.inf
        self.maximum = -np.inf

        self.sum = 0.0
        self.sum_squared = 0.0

    def update(self, values):
        """
        Update statistics using one numerical array.
        """

        values = np.asarray(values)

        if values.size == 0:
            return

        # Missing values
        missing_mask = pd.isna(values)

        self.missing += int(
            np.count_nonzero(missing_mask)
        )

        # Only consider non-missing values
        valid_values = values[~missing_mask]

        if valid_values.size == 0:
            return

        # Convert to float64 for numerical checks
        try:
            valid_values = valid_values.astype(
                np.float64,
                copy=False
            )
        except Exception:
            return

        # Infinite values
        finite_mask = np.isfinite(valid_values)

        self.infinite += int(
            np.count_nonzero(~finite_mask)
        )

        finite_values = valid_values[finite_mask]

        if finite_values.size == 0:
            return

        finite_values = finite_values.astype(
            np.float64,
            copy=False
        )

        self.count += int(
            finite_values.size
        )

        batch_min = np.min(finite_values)
        batch_max = np.max(finite_values)

        if batch_min < self.minimum:
            self.minimum = batch_min

        if batch_max > self.maximum:
            self.maximum = batch_max

        self.sum += float(
            np.sum(finite_values, dtype=np.float64)
        )

        self.sum_squared += float(
            np.sum(
                finite_values * finite_values,
                dtype=np.float64
            )
        )

    def mean(self):
        """
        Return running mean.
        """

        if self.count == 0:
            return np.nan

        return self.sum / self.count

    def std(self):
        """
        Return population standard deviation.

        Population variance is used because these statistics describe
        the complete train/test partitions rather than an estimator
        from a sample.
        """

        if self.count == 0:
            return np.nan

        mean = self.mean()

        variance = (
            self.sum_squared / self.count
            - mean * mean
        )

        # Floating-point roundoff can create a tiny negative variance.
        if variance < 0 and abs(variance) < EPSILON:
            variance = 0.0

        if variance < 0:
            return np.nan

        return math.sqrt(variance)


# ============================================================
# DATASET BASIC VALIDATION
# ============================================================

def validate_basic_metadata(
    train_rows,
    test_rows,
    train_columns,
    test_columns
):
    """
    Validate fundamental train/test structure.
    """

    checks = []

    # --------------------------------------------------------
    # Train row count
    # --------------------------------------------------------

    train_rows_pass = (
        train_rows == EXPECTED_TRAIN_ROWS
    )

    checks.append({
        "check": "Training row count",
        "expected": EXPECTED_TRAIN_ROWS,
        "actual": train_rows,
        "status": "PASS"
        if train_rows_pass
        else "FAIL"
    })

    # --------------------------------------------------------
    # Test row count
    # --------------------------------------------------------

    test_rows_pass = (
        test_rows == EXPECTED_TEST_ROWS
    )

    checks.append({
        "check": "Testing row count",
        "expected": EXPECTED_TEST_ROWS,
        "actual": test_rows,
        "status": "PASS"
        if test_rows_pass
        else "FAIL"
    })

    # --------------------------------------------------------
    # Combined rows
    # --------------------------------------------------------

    combined_rows = (
        train_rows
        + test_rows
    )

    combined_pass = (
        combined_rows == EXPECTED_TOTAL_ROWS
    )

    checks.append({
        "check": "Combined row count",
        "expected": EXPECTED_TOTAL_ROWS,
        "actual": combined_rows,
        "status": "PASS"
        if combined_pass
        else "FAIL"
    })

    # --------------------------------------------------------
    # Train columns
    # --------------------------------------------------------

    train_columns_pass = (
        len(train_columns) == EXPECTED_COLUMNS
    )

    checks.append({
        "check": "Training column count",
        "expected": EXPECTED_COLUMNS,
        "actual": len(train_columns),
        "status": "PASS"
        if train_columns_pass
        else "FAIL"
    })

    # --------------------------------------------------------
    # Test columns
    # --------------------------------------------------------

    test_columns_pass = (
        len(test_columns) == EXPECTED_COLUMNS
    )

    checks.append({
        "check": "Testing column count",
        "expected": EXPECTED_COLUMNS,
        "actual": len(test_columns),
        "status": "PASS"
        if test_columns_pass
        else "FAIL"
    })

    # --------------------------------------------------------
    # Schema equality
    # --------------------------------------------------------

    schema_match = (
        train_columns == test_columns
    )

    checks.append({
        "check": "Train/test schema equality",
        "expected": True,
        "actual": schema_match,
        "status": "PASS"
        if schema_match
        else "FAIL"
    })

    # --------------------------------------------------------
    # Label column
    # --------------------------------------------------------

    label_in_train = (
        LABEL_COLUMN in train_columns
    )

    label_in_test = (
        LABEL_COLUMN in test_columns
    )

    label_pass = (
        label_in_train
        and label_in_test
    )

    checks.append({
        "check": "Label column present in both datasets",
        "expected": True,
        "actual": label_pass,
        "status": "PASS"
        if label_pass
        else "FAIL"
    })

    return checks


# ============================================================
# SCHEMA AUDIT
# ============================================================

def audit_schema(
    train_file,
    test_file,
    columns
):
    """
    Audit data types and schema.
    """

    train_pf = pq.ParquetFile(train_file)
    test_pf = pq.ParquetFile(test_file)

    train_schema = train_pf.schema_arrow
    test_schema = test_pf.schema_arrow

    train_fields = {
        field.name: str(field.type)
        for field in train_schema
    }

    test_fields = {
        field.name: str(field.type)
        for field in test_schema
    }

    rows = []

    for column in columns:

        train_type = train_fields.get(
            column,
            "MISSING"
        )

        test_type = test_fields.get(
            column,
            "MISSING"
        )

        type_match = (
            train_type == test_type
        )

        if column == LABEL_COLUMN:
            expected_type = "string / categorical"
        else:
            expected_type = "numeric"

        rows.append({
            "column": column,
            "train_dtype": train_type,
            "test_dtype": test_type,
            "dtype_match": type_match,
            "expected_role": expected_type
        })

    return pd.DataFrame(rows)


# ============================================================
# FEATURE STATISTICS
# ============================================================

def collect_feature_statistics(
    file_path,
    dataset_name,
    columns
):
    """
    Collect feature statistics in batches.

    Returns:
        dictionary:
            feature -> RunningStatistics
    """

    feature_columns = [
        column
        for column in columns
        if column != LABEL_COLUMN
    ]

    statistics = {
        column: RunningStatistics()
        for column in feature_columns
    }

    non_numeric_columns = set()

    parquet_file = pq.ParquetFile(
        file_path
    )

    batch_number = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):

        batch_number += 1

        print(
            f"  {dataset_name}: "
            f"processing batch {batch_number}"
        )

        dataframe = batch.to_pandas()

        for column in feature_columns:

            series = dataframe[column]

            if not check_numeric_dtype(series):
                non_numeric_columns.add(column)
                continue

            statistics[column].update(
                series.to_numpy()
            )

        del dataframe

    return statistics, non_numeric_columns


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def collect_class_distribution(
    file_path,
    dataset_name
):
    """
    Calculate label distribution in batches.
    """

    counts = {}

    parquet_file = pq.ParquetFile(
        file_path
    )

    batch_number = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[LABEL_COLUMN]
    ):

        batch_number += 1

        print(
            f"  {dataset_name}: "
            f"class batch {batch_number}"
        )

        dataframe = batch.to_pandas()

        batch_counts = (
            dataframe[LABEL_COLUMN]
            .value_counts(dropna=False)
        )

        for label, count in batch_counts.items():

            label_string = str(label)

            counts[label_string] = (
                counts.get(
                    label_string,
                    0
                )
                + int(count)
            )

        del dataframe

    return counts


# ============================================================
# BUILD FEATURE STATISTICS REPORT
# ============================================================

def build_feature_statistics_report(
    train_statistics,
    test_statistics,
    non_numeric_train,
    non_numeric_test
):
    """
    Create combined feature statistics report.
    """

    rows = []

    all_features = sorted(
        train_statistics.keys()
    )

    for feature in all_features:

        train_stats = train_statistics[
            feature
        ]

        test_stats = test_statistics[
            feature
        ]

        train_mean = train_stats.mean()
        test_mean = test_stats.mean()

        train_std = train_stats.std()
        test_std = test_stats.std()

        mean_difference = (
            test_mean - train_mean
            if (
                np.isfinite(train_mean)
                and np.isfinite(test_mean)
            )
            else np.nan
        )

        if (
            np.isfinite(train_mean)
            and np.isfinite(test_mean)
            and abs(train_mean) > EPSILON
        ):
            mean_difference_percent = (
                abs(mean_difference)
                / abs(train_mean)
                * 100
            )
        else:
            mean_difference_percent = np.nan

        train_constant = (
            train_stats.count > 0
            and np.isfinite(train_stats.minimum)
            and np.isfinite(train_stats.maximum)
            and abs(
                train_stats.maximum
                - train_stats.minimum
            ) <= EPSILON
        )

        test_constant = (
            test_stats.count > 0
            and np.isfinite(test_stats.minimum)
            and np.isfinite(test_stats.maximum)
            and abs(
                test_stats.maximum
                - test_stats.minimum
            ) <= EPSILON
        )

        if (
            np.isfinite(train_stats.minimum)
            and np.isfinite(test_stats.minimum)
        ):
            min_difference = (
                test_stats.minimum
                - train_stats.minimum
            )
        else:
            min_difference = np.nan

        if (
            np.isfinite(train_stats.maximum)
            and np.isfinite(test_stats.maximum)
        ):
            max_difference = (
                test_stats.maximum
                - train_stats.maximum
            )
        else:
            max_difference = np.nan

        # ----------------------------------------------------
        # Range overlap
        # ----------------------------------------------------

        if (
            np.isfinite(train_stats.minimum)
            and np.isfinite(train_stats.maximum)
            and np.isfinite(test_stats.minimum)
            and np.isfinite(test_stats.maximum)
        ):

            overlap_min = max(
                train_stats.minimum,
                test_stats.minimum
            )

            overlap_max = min(
                train_stats.maximum,
                test_stats.maximum
            )

            range_overlap = (
                overlap_min <= overlap_max
            )

        else:
            range_overlap = False

        rows.append({
            "feature": feature,

            "train_count": train_stats.count,
            "test_count": test_stats.count,

            "train_missing": train_stats.missing,
            "test_missing": test_stats.missing,

            "train_infinite": train_stats.infinite,
            "test_infinite": test_stats.infinite,

            "train_min": safe_float(
                train_stats.minimum
            ),
            "train_max": safe_float(
                train_stats.maximum
            ),
            "train_mean": safe_float(
                train_mean
            ),
            "train_std": safe_float(
                train_std
            ),

            "test_min": safe_float(
                test_stats.minimum
            ),
            "test_max": safe_float(
                test_stats.maximum
            ),
            "test_mean": safe_float(
                test_mean
            ),
            "test_std": safe_float(
                test_std
            ),

            "mean_difference": safe_float(
                mean_difference
            ),

            "mean_difference_percent": safe_float(
                mean_difference_percent
            ),

            "min_difference": safe_float(
                min_difference
            ),

            "max_difference": safe_float(
                max_difference
            ),

            "train_constant": train_constant,
            "test_constant": test_constant,

            "range_overlap": range_overlap,

            "train_non_numeric": (
                feature in non_numeric_train
            ),

            "test_non_numeric": (
                feature in non_numeric_test
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# DISTRIBUTION COMPARISON
# ============================================================

def build_distribution_report(
    feature_statistics
):
    """
    Create a concise train/test distribution comparison.

    This is NOT a feature-selection step.

    The purpose is only to identify possible distribution shifts
    that should be investigated before model training.
    """

    rows = []

    for _, row in feature_statistics.iterrows():

        train_mean = row["train_mean"]
        test_mean = row["test_mean"]

        train_std = row["train_std"]
        test_std = row["test_std"]

        if (
            pd.notna(train_mean)
            and pd.notna(test_mean)
        ):
            absolute_mean_shift = abs(
                test_mean - train_mean
            )
        else:
            absolute_mean_shift = np.nan

        if (
            pd.notna(train_mean)
            and abs(train_mean) > EPSILON
            and pd.notna(test_mean)
        ):
            relative_mean_shift_percent = (
                absolute_mean_shift
                / abs(train_mean)
                * 100
            )
        else:
            relative_mean_shift_percent = np.nan

        if (
            pd.notna(train_std)
            and train_std > EPSILON
            and pd.notna(test_std)
        ):
            std_ratio = (
                test_std
                / train_std
            )
        else:
            std_ratio = np.nan

        rows.append({
            "feature": row["feature"],

            "train_mean": train_mean,
            "test_mean": test_mean,

            "absolute_mean_shift": absolute_mean_shift,

            "relative_mean_shift_percent":
                relative_mean_shift_percent,

            "train_std": train_std,
            "test_std": test_std,

            "test_to_train_std_ratio": std_ratio,

            "train_min": row["train_min"],
            "test_min": row["test_min"],

            "train_max": row["train_max"],
            "test_max": row["test_max"],

            "range_overlap":
                row["range_overlap"],

            "train_constant":
                row["train_constant"],

            "test_constant":
                row["test_constant"]
        })

    return pd.DataFrame(rows)


# ============================================================
# CLASS DISTRIBUTION REPORT
# ============================================================

def build_class_distribution_report(
    train_counts,
    test_counts
):
    """
    Compare class distributions between train and test.
    """

    all_labels = sorted(
        set(train_counts.keys())
        | set(test_counts.keys())
    )

    total_train = sum(
        train_counts.values()
    )

    total_test = sum(
        test_counts.values()
    )

    rows = []

    for label in all_labels:

        train_count = train_counts.get(
            label,
            0
        )

        test_count = test_counts.get(
            label,
            0
        )

        train_percentage = (
            train_count
            / total_train
            * 100
            if total_train > 0
            else np.nan
        )

        test_percentage = (
            test_count
            / total_test
            * 100
            if total_test > 0
            else np.nan
        )

        percentage_difference = (
            test_percentage
            - train_percentage
        )

        rows.append({
            "label": label,

            "train_count": train_count,
            "test_count": test_count,

            "train_percentage":
                train_percentage,

            "test_percentage":
                test_percentage,

            "percentage_difference":
                percentage_difference,

            "present_in_train":
                train_count > 0,

            "present_in_test":
                test_count > 0
        })

    return pd.DataFrame(rows)


# ============================================================
# FINAL AUDIT CHECKS
# ============================================================

def create_final_audit_checks(
    basic_checks,
    schema_df,
    feature_stats_df,
    class_distribution_df
):
    """
    Generate final PASS / WARNING / FAIL audit results.
    """

    checks = list(basic_checks)

    # --------------------------------------------------------
    # Schema dtype mismatches
    # --------------------------------------------------------

    dtype_mismatch_count = int(
        (
            schema_df["dtype_match"] == False
        ).sum()
    )

    checks.append({
        "check": "Train/test dtype consistency",
        "expected": 0,
        "actual": dtype_mismatch_count,
        "status": "PASS"
        if dtype_mismatch_count == 0
        else "FAIL"
    })

    # --------------------------------------------------------
    # Non-numeric feature columns
    # --------------------------------------------------------

    non_numeric_count = int(
        (
            (
                schema_df["expected_role"] == "numeric"
            )
            & (
                ~schema_df["train_dtype"].str.contains(
                    "int|float|double",
                    case=False,
                    na=False
                )
            )
        ).sum()
    )

    checks.append({
        "check": "Non-numeric predictor columns",
        "expected": 0,
        "actual": non_numeric_count,
        "status": "PASS"
        if non_numeric_count == 0
        else "FAIL"
    })

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    total_train_missing = int(
        feature_stats_df[
            "train_missing"
        ].sum()
    )

    total_test_missing = int(
        feature_stats_df[
            "test_missing"
        ].sum()
    )

    checks.append({
        "check": "Missing values in training predictors",
        "expected": 0,
        "actual": total_train_missing,
        "status": "PASS"
        if total_train_missing == 0
        else "FAIL"
    })

    checks.append({
        "check": "Missing values in testing predictors",
        "expected": 0,
        "actual": total_test_missing,
        "status": "PASS"
        if total_test_missing == 0
        else "FAIL"
    })

    # --------------------------------------------------------
    # Infinite values
    # --------------------------------------------------------

    total_train_infinite = int(
        feature_stats_df[
            "train_infinite"
        ].sum()
    )

    total_test_infinite = int(
        feature_stats_df[
            "test_infinite"
        ].sum()
    )

    checks.append({
        "check": "Infinite values in training predictors",
        "expected": 0,
        "actual": total_train_infinite,
        "status": "PASS"
        if total_train_infinite == 0
        else "FAIL"
    })

    checks.append({
        "check": "Infinite values in testing predictors",
        "expected": 0,
        "actual": total_test_infinite,
        "status": "PASS"
        if total_test_infinite == 0
        else "FAIL"
    })

    # --------------------------------------------------------
    # Constant features
    # --------------------------------------------------------

    train_constant_count = int(
        feature_stats_df[
            "train_constant"
        ].sum()
    )

    test_constant_count = int(
        feature_stats_df[
            "test_constant"
        ].sum()
    )

    checks.append({
        "check": "Constant predictor features in training",
        "expected": 0,
        "actual": train_constant_count,
        "status": "WARNING"
        if train_constant_count > 0
        else "PASS"
    })

    checks.append({
        "check": "Constant predictor features in testing",
        "expected": 0,
        "actual": test_constant_count,
        "status": "WARNING"
        if test_constant_count > 0
        else "PASS"
    })

    # --------------------------------------------------------
    # Classes missing from either partition
    # --------------------------------------------------------

    missing_train_classes = int(
        (
            ~class_distribution_df[
                "present_in_train"
            ]
        ).sum()
    )

    missing_test_classes = int(
        (
            ~class_distribution_df[
                "present_in_test"
            ]
        ).sum()
    )

    checks.append({
        "check": "Classes absent from training",
        "expected": 0,
        "actual": missing_train_classes,
        "status": "WARNING"
        if missing_train_classes > 0
        else "PASS"
    })

    checks.append({
        "check": "Classes absent from testing",
        "expected": 0,
        "actual": missing_test_classes,
        "status": "WARNING"
        if missing_test_classes > 0
        else "PASS"
    })

    return checks


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("CIC-IDS2017 TRAINING / TESTING DATA AUDIT")
    print("=" * 75)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # STEP 1: CHECK FILES
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 1: CHECKING INPUT FILES")
    print("=" * 75)

    if not TRAIN_FILE.exists():

        print(
            "\nERROR: Training dataset not found:"
        )

        print(TRAIN_FILE)

        sys.exit(1)

    if not TEST_FILE.exists():

        print(
            "\nERROR: Testing dataset not found:"
        )

        print(TEST_FILE)

        sys.exit(1)

    print(
        "\nTraining file:"
    )

    print(TRAIN_FILE)

    print(
        "\nTesting file:"
    )

    print(TEST_FILE)

    # ========================================================
    # STEP 2: READ METADATA
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 2: READING PARQUET METADATA")
    print("=" * 75)

    train_pf, train_rows, train_columns = (
        get_parquet_metadata(
            TRAIN_FILE
        )
    )

    test_pf, test_rows, test_columns = (
        get_parquet_metadata(
            TEST_FILE
        )
    )

    print(
        f"\nTraining rows : {train_rows:,}"
    )

    print(
        f"Testing rows  : {test_rows:,}"
    )

    print(
        f"Combined rows : "
        f"{train_rows + test_rows:,}"
    )

    print(
        f"\nTraining columns : "
        f"{len(train_columns)}"
    )

    print(
        f"Testing columns  : "
        f"{len(test_columns)}"
    )

    # ========================================================
    # STEP 3: BASIC VALIDATION
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 3: BASIC STRUCTURE VALIDATION")
    print("=" * 75)

    basic_checks = validate_basic_metadata(
        train_rows,
        test_rows,
        train_columns,
        test_columns
    )

    for check in basic_checks:

        print(
            f"{check['status']:7s} | "
            f"{check['check']}"
        )

    # Stop if train/test schema differs
    if train_columns != test_columns:

        print(
            "\nERROR: Training and testing "
            "schemas do not match."
        )

        sys.exit(1)

    columns = train_columns

    # ========================================================
    # STEP 4: SCHEMA AUDIT
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 4: SCHEMA / DATA TYPE AUDIT")
    print("=" * 75)

    schema_df = audit_schema(
        TRAIN_FILE,
        TEST_FILE,
        columns
    )

    schema_df.to_csv(
        SCHEMA_REPORT,
        index=False
    )

    print(
        f"\nSchema report written to:"
    )

    print(SCHEMA_REPORT)

    # ========================================================
    # STEP 5: FEATURE STATISTICS
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 5: TRAINING FEATURE STATISTICS")
    print("=" * 75)

    train_statistics, non_numeric_train = (
        collect_feature_statistics(
            TRAIN_FILE,
            "TRAIN",
            columns
        )
    )

    print("\nTraining feature statistics complete.")

    print("\n" + "=" * 75)
    print("STEP 6: TESTING FEATURE STATISTICS")
    print("=" * 75)

    test_statistics, non_numeric_test = (
        collect_feature_statistics(
            TEST_FILE,
            "TEST",
            columns
        )
    )

    print("\nTesting feature statistics complete.")

    # ========================================================
    # STEP 7: BUILD FEATURE REPORT
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 7: BUILDING FEATURE STATISTICS REPORT")
    print("=" * 75)

    feature_stats_df = (
        build_feature_statistics_report(
            train_statistics,
            test_statistics,
            non_numeric_train,
            non_numeric_test
        )
    )

    feature_stats_df.to_csv(
        FEATURE_STATS_REPORT,
        index=False
    )

    print(
        f"\nFeature statistics report:"
    )

    print(FEATURE_STATS_REPORT)

    # ========================================================
    # STEP 8: DISTRIBUTION COMPARISON
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 8: TRAIN / TEST DISTRIBUTION COMPARISON")
    print("=" * 75)

    distribution_df = (
        build_distribution_report(
            feature_stats_df
        )
    )

    distribution_df.to_csv(
        DISTRIBUTION_REPORT,
        index=False
    )

    print(
        f"\nDistribution report:"
    )

    print(DISTRIBUTION_REPORT)

    # ========================================================
    # STEP 9: CLASS DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 9: CLASS DISTRIBUTION AUDIT")
    print("=" * 75)

    print("\nCollecting training labels...")

    train_class_counts = (
        collect_class_distribution(
            TRAIN_FILE,
            "TRAIN"
        )
    )

    print("\nCollecting testing labels...")

    test_class_counts = (
        collect_class_distribution(
            TEST_FILE,
            "TEST"
        )
    )

    class_distribution_df = (
        build_class_distribution_report(
            train_class_counts,
            test_class_counts
        )
    )

    class_distribution_df.to_csv(
        CLASS_DISTRIBUTION_REPORT,
        index=False
    )

    print(
        f"\nClass distribution report:"
    )

    print(CLASS_DISTRIBUTION_REPORT)

    # ========================================================
    # STEP 10: FINAL AUDIT CHECKS
    # ========================================================

    print("\n" + "=" * 75)
    print("STEP 10: FINAL AUDIT CHECKS")
    print("=" * 75)

    final_checks = create_final_audit_checks(
        basic_checks,
        schema_df,
        feature_stats_df,
        class_distribution_df
    )

    for check in final_checks:

        print(
            f"{check['status']:7s} | "
            f"{check['check']}"
        )

    # ========================================================
    # STEP 11: SAVE AUDIT SUMMARY
    # ========================================================

    audit_summary_df = pd.DataFrame(
        final_checks
    )

    audit_summary_df.to_csv(
        AUDIT_SUMMARY_REPORT,
        index=False
    )

    # ========================================================
    # STEP 12: IMPORTANT COUNTS
    # ========================================================

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    train_constant_features = (
        feature_stats_df.loc[
            feature_stats_df["train_constant"],
            "feature"
        ].tolist()
    )

    test_constant_features = (
        feature_stats_df.loc[
            feature_stats_df["test_constant"],
            "feature"
        ].tolist()
    )

    train_missing_total = int(
        feature_stats_df[
            "train_missing"
        ].sum()
    )

    test_missing_total = int(
        feature_stats_df[
            "test_missing"
        ].sum()
    )

    train_infinite_total = int(
        feature_stats_df[
            "train_infinite"
        ].sum()
    )

    test_infinite_total = int(
        feature_stats_df[
            "test_infinite"
        ].sum()
    )

    print(
        f"\nTraining rows       : "
        f"{train_rows:,}"
    )

    print(
        f"Testing rows        : "
        f"{test_rows:,}"
    )

    print(
        f"Total rows          : "
        f"{train_rows + test_rows:,}"
    )

    print(
        f"Predictor features  : "
        f"{EXPECTED_COLUMNS - 1}"
    )

    print(
        f"Missing train values: "
        f"{train_missing_total:,}"
    )

    print(
        f"Missing test values : "
        f"{test_missing_total:,}"
    )

    print(
        f"Inf train values    : "
        f"{train_infinite_total:,}"
    )

    print(
        f"Inf test values     : "
        f"{test_infinite_total:,}"
    )

    print(
        f"Train constants     : "
        f"{len(train_constant_features)}"
    )

    print(
        f"Test constants      : "
        f"{len(test_constant_features)}"
    )

    if train_constant_features:

        print(
            "\nTraining constant features:"
        )

        for feature in train_constant_features:

            print(
                f"  - {feature}"
            )

    if test_constant_features:

        print(
            "\nTesting constant features:"
        )

        for feature in test_constant_features:

            print(
                f"  - {feature}"
            )

    # ========================================================
    # STEP 13: DETERMINE OVERALL STATUS
    # ========================================================

    fail_count = sum(
        1
        for check in final_checks
        if check["status"] == "FAIL"
    )

    warning_count = sum(
        1
        for check in final_checks
        if check["status"] == "WARNING"
    )

    print("\n" + "=" * 75)

    if fail_count > 0:

        print(
            "TRAINING DATA AUDIT: FAIL"
        )

        print(
            f"\nFailures : {fail_count}"
        )

        print(
            f"Warnings : {warning_count}"
        )

        print(
            "\nDO NOT START MODEL TRAINING YET."
        )

        print(
            "Investigate the failed checks first."
        )

        overall_status = "FAIL"

    elif warning_count > 0:

        print(
            "TRAINING DATA AUDIT: PASS WITH WARNINGS"
        )

        print(
            f"\nFailures : {fail_count}"
        )

        print(
            f"Warnings : {warning_count}"
        )

        print(
            "\nThe datasets passed the critical "
            "integrity checks."
        )

        print(
            "Warnings should be reviewed before "
            "model training."
        )

        overall_status = "PASS_WITH_WARNINGS"

    else:

        print(
            "TRAINING DATA AUDIT: PASS"
        )

        print(
            "\nAll critical audit checks passed."
        )

        overall_status = "PASS"

    # ========================================================
    # FINAL REPORT UPDATE
    # ========================================================

    audit_summary_df["overall_audit_status"] = (
        overall_status
    )

    audit_summary_df.to_csv(
        AUDIT_SUMMARY_REPORT,
        index=False
    )

    print("\n" + "=" * 75)
    print("REPORTS CREATED")
    print("=" * 75)

    print(
        f"\n1. {AUDIT_SUMMARY_REPORT}"
    )

    print(
        f"2. {SCHEMA_REPORT}"
    )

    print(
        f"3. {FEATURE_STATS_REPORT}"
    )

    print(
        f"4. {DISTRIBUTION_REPORT}"
    )

    print(
        f"5. {CLASS_DISTRIBUTION_REPORT}"
    )

    print("\n" + "=" * 75)
    print("IMPORTANT")
    print("=" * 75)

    print(
        "\n- train.parquet was NOT modified."
    )

    print(
        "- test.parquet was NOT modified."
    )

    print(
        "- Master dataset was NOT modified."
    )

    print(
        "- No SMOTE was applied."
    )

    print(
        "- No scaling was applied."
    )

    print(
        "- No feature selection was performed."
    )

    print(
        "- No rows were removed."
    )

    print(
        "- No values were changed."
    )

    print(
        "\nThe audit is read-only."
    )

    print("\n" + "=" * 75)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()