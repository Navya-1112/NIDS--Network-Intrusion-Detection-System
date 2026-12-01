"""
09_train_test_split.py

Memory-efficient stratified train/test split for CIC-IDS2017.

Input:
    data/cleaned/CICIDS2017_cleaned_master.parquet

Outputs:
    data/cleaned/train.parquet
    data/cleaned/test.parquet

Reports:
    reports/train_test_split_summary.csv
    reports/train_class_distribution.csv
    reports/test_class_distribution.csv

Important:
    - Master dataset is NOT modified.
    - No SMOTE is applied.
    - No scaling is applied.
    - No feature selection is performed.
    - Split is stratified by Label.
    - Random state is fixed for reproducibility.
    - Processing is performed in chunks to reduce memory usage.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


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

SUMMARY_REPORT = (
    REPORTS_DIR
    / "train_test_split_summary.csv"
)

TRAIN_CLASS_REPORT = (
    REPORTS_DIR
    / "train_class_distribution.csv"
)

TEST_CLASS_REPORT = (
    REPORTS_DIR
    / "test_class_distribution.csv"
)


# ============================================================
# SETTINGS
# ============================================================

LABEL_COLUMN = "Label"

TEST_SIZE = 0.20

RANDOM_STATE = 42

EXPECTED_TOTAL_ROWS = 2_313_810

EXPECTED_COLUMNS = 64

# Number of rows processed at a time.
# Lower this if Codespaces still runs out of memory.
CHUNK_SIZE = 50_000


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 MEMORY-EFFICIENT TRAIN / TEST SPLIT")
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
    # Read metadata only
    # --------------------------------------------------------

    parquet_file = pq.ParquetFile(
        MASTER_FILE
    )

    total_rows = (
        parquet_file
        .metadata
        .num_rows
    )

    column_names = (
        parquet_file
        .schema_arrow
        .names
    )

    number_of_columns = len(
        column_names
    )

    print(
        f"\nRows    : {total_rows:,}"
    )

    print(
        f"Columns : {number_of_columns}"
    )

    if total_rows != EXPECTED_TOTAL_ROWS:

        raise ValueError(
            f"Expected {EXPECTED_TOTAL_ROWS:,} rows "
            f"but found {total_rows:,}."
        )

    if number_of_columns != EXPECTED_COLUMNS:

        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} columns "
            f"but found {number_of_columns}."
        )

    if LABEL_COLUMN not in column_names:

        raise ValueError(
            f"'{LABEL_COLUMN}' column not found."
        )

    # ========================================================
    # STEP 1: READ ONLY LABEL COLUMN
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 1: READING LABEL COLUMN")
    print("=" * 70)

    print(
        "\nOnly the Label column is loaded first."
    )

    print(
        "This avoids loading the complete 64-column "
        "dataset into memory."
    )

    label_table = pq.read_table(
        MASTER_FILE,
        columns=[LABEL_COLUMN]
    )

    labels = (
        label_table[LABEL_COLUMN]
        .to_pandas()
    )

    del label_table

    print(
        f"\nLabels loaded: {len(labels):,}"
    )

    # --------------------------------------------------------
    # Verify labels
    # --------------------------------------------------------

    if labels.isna().any():

        raise ValueError(
            "Missing labels detected."
        )

    # ========================================================
    # STEP 2: CREATE STRATIFIED ROW INDICES
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 2: CREATING STRATIFIED ROW INDICES")
    print("=" * 70)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    train_indices = []
    test_indices = []

    original_counts = []

    unique_labels = (
        labels
        .value_counts()
        .sort_values(
            ascending=False
        )
    )

    print("\nClass distribution:")

    for label, count in unique_labels.items():

        count = int(count)

        print(
            f"  {label}: {count:,}"
        )

        class_indices = np.flatnonzero(
            labels.to_numpy() == label
        )

        rng.shuffle(
            class_indices
        )

        # ----------------------------------------------------
        # Determine test count
        # ----------------------------------------------------

        test_count = int(
            round(
                count * TEST_SIZE
            )
        )

        # Make sure both sets contain at least one sample
        # for classes with at least 2 samples.

        if count >= 2:

            test_count = max(
                1,
                min(
                    test_count,
                    count - 1
                )
            )

        else:

            raise ValueError(
                f"Class '{label}' contains fewer than "
                "2 samples and cannot be stratified."
            )

        test_class_indices = (
            class_indices[:test_count]
        )

        train_class_indices = (
            class_indices[test_count:]
        )

        train_indices.append(
            train_class_indices
        )

        test_indices.append(
            test_class_indices
        )

        original_counts.append({
            "label": label,
            "total": count,
            "train": len(
                train_class_indices
            ),
            "test": len(
                test_class_indices
            )
        })

    # --------------------------------------------------------
    # Combine indices
    # --------------------------------------------------------

    train_indices = np.concatenate(
        train_indices
    )

    test_indices = np.concatenate(
        test_indices
    )

    # Shuffle overall train/test indices.
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    print(
        f"\nTraining indices: "
        f"{len(train_indices):,}"
    )

    print(
        f"Testing indices : "
        f"{len(test_indices):,}"
    )

    print(
        f"Combined         : "
        f"{len(train_indices) + len(test_indices):,}"
    )

    # --------------------------------------------------------
    # Validate indices
    # --------------------------------------------------------

    if (
        len(train_indices)
        + len(test_indices)
        != total_rows
    ):

        raise ValueError(
            "Train + test indices do not equal "
            "the original number of rows."
        )

    overlap = np.intersect1d(
        train_indices,
        test_indices
    )

    if len(overlap) != 0:

        raise ValueError(
            "Train/test row overlap detected."
        )

    print(
        "\nIndex validation: PASS"
    )

    # ========================================================
    # STEP 3: CREATE BOOLEAN MASKS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 3: PREPARING SPLIT MAP")
    print("=" * 70)

    split_map = np.full(
        total_rows,
        -1,
        dtype=np.int8
    )

    split_map[train_indices] = 0
    split_map[test_indices] = 1

    del train_indices
    del test_indices

    del labels

    print(
        "\nSplit map created successfully."
    )

    # ========================================================
    # STEP 4: WRITE TRAIN / TEST FILES
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 4: WRITING TRAIN / TEST DATASETS")
    print("=" * 70)

    print(
        f"\nChunk size: {CHUNK_SIZE:,} rows"
    )

    # Remove old files if they exist.

    if TRAIN_FILE.exists():
        TRAIN_FILE.unlink()

    if TEST_FILE.exists():
        TEST_FILE.unlink()

    train_writer = None
    test_writer = None

    train_rows_written = 0
    test_rows_written = 0

    train_class_counts = {}
    test_class_counts = {}

    row_start = 0

    try:

        for batch_number, batch in enumerate(
            parquet_file.iter_batches(
                batch_size=CHUNK_SIZE
            ),
            start=1
        ):

            row_end = (
                row_start
                + batch.num_rows
            )

            print(
                f"\nProcessing chunk {batch_number}"
                f" | rows "
                f"{row_start:,} - "
                f"{row_end - 1:,}"
            )

            # ------------------------------------------------
            # Convert current chunk only
            # ------------------------------------------------

            chunk_df = (
                batch
                .to_pandas()
            )

            # ------------------------------------------------
            # Get split assignments
            # ------------------------------------------------

            assignments = split_map[
                row_start:row_end
            ]

            train_mask = (
                assignments == 0
            )

            test_mask = (
                assignments == 1
            )

            train_chunk = (
                chunk_df.loc[
                    train_mask
                ]
            )

            test_chunk = (
                chunk_df.loc[
                    test_mask
                ]
            )

            # ------------------------------------------------
            # Convert current train/test chunks to PyArrow
            # ------------------------------------------------

            train_table = pa.Table.from_pandas(
                train_chunk,
                preserve_index=False
            )

            test_table = pa.Table.from_pandas(
                test_chunk,
                preserve_index=False
            )

            # ------------------------------------------------
            # Initialize TRAIN writer if necessary
            # ------------------------------------------------

            if train_writer is None:
                train_writer = pq.ParquetWriter(
                    TRAIN_FILE,
                    train_table.schema,
                    compression="snappy"
                )

            # ------------------------------------------------
            # Initialize TEST writer if necessary
            # ------------------------------------------------

            if test_writer is None:
                test_writer = pq.ParquetWriter(
                    TEST_FILE,
                    test_table.schema,
                    compression="snappy"
                )

            # ------------------------------------------------
            # Write each chunk EXACTLY ONCE
            # ------------------------------------------------

            if len(train_chunk) > 0:
                train_writer.write_table(train_table)
                train_rows_written += len(train_chunk)

            if len(test_chunk) > 0:
                test_writer.write_table(test_table)
                test_rows_written += len(test_chunk)
            
            # ------------------------------------------------
            # Class counts
            # ------------------------------------------------

            train_counts = (
                train_chunk[LABEL_COLUMN]
                .value_counts()
            )

            for label, count in (
                train_counts.items()
            ):

                train_class_counts[label] = (
                    train_class_counts.get(
                        label,
                        0
                    )
                    + int(count)
                )

            test_counts = (
                test_chunk[LABEL_COLUMN]
                .value_counts()
            )

            for label, count in (
                test_counts.items()
            ):

                test_class_counts[label] = (
                    test_class_counts.get(
                        label,
                        0
                    )
                    + int(count)
                )

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            print(
                f"  Train rows in chunk: "
                f"{len(train_chunk):,}"
            )

            print(
                f"  Test rows in chunk : "
                f"{len(test_chunk):,}"
            )

            # ------------------------------------------------
            # Update row position
            # ------------------------------------------------

            row_start = row_end

            del chunk_df
            del train_chunk
            del test_chunk
            del train_table

            if "test_table" in locals():

                del test_table

    finally:

        if train_writer is not None:
            train_writer.close()

        if test_writer is not None:
            test_writer.close()

    # ========================================================
    # STEP 5: VERIFY OUTPUT FILES
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 5: VALIDATING OUTPUT FILES")
    print("=" * 70)

    if not TRAIN_FILE.exists():

        raise FileNotFoundError(
            "Training dataset was not created."
        )

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            "Testing dataset was not created."
        )

    train_parquet = pq.ParquetFile(
        TRAIN_FILE
    )

    test_parquet = pq.ParquetFile(
        TEST_FILE
    )

    saved_train_rows = (
        train_parquet
        .metadata
        .num_rows
    )

    saved_test_rows = (
        test_parquet
        .metadata
        .num_rows
    )

    saved_train_columns = len(
        train_parquet
        .schema_arrow
        .names
    )

    saved_test_columns = len(
        test_parquet
        .schema_arrow
        .names
    )

    print(
        f"\nTraining rows : "
        f"{saved_train_rows:,}"
    )

    print(
        f"Testing rows  : "
        f"{saved_test_rows:,}"
    )

    print(
        f"Combined rows : "
        f"{saved_train_rows + saved_test_rows:,}"
    )

    print(
        f"\nTraining columns: "
        f"{saved_train_columns}"
    )

    print(
        f"Testing columns : "
        f"{saved_test_columns}"
    )

    if (
        saved_train_rows
        + saved_test_rows
        != EXPECTED_TOTAL_ROWS
    ):

        raise ValueError(
            "Saved train + test rows do not equal "
            f"{EXPECTED_TOTAL_ROWS:,}."
        )

    if saved_train_columns != EXPECTED_COLUMNS:

        raise ValueError(
            "Training dataset has incorrect "
            "number of columns."
        )

    if saved_test_columns != EXPECTED_COLUMNS:

        raise ValueError(
            "Testing dataset has incorrect "
            "number of columns."
        )

    print(
        "\nOutput file validation: PASS"
    )

    # ========================================================
    # STEP 6: SAVE CLASS REPORTS
    # ========================================================

    train_report = []

    for label, count in sorted(
        train_class_counts.items()
    ):

        train_report.append({
            "label": label,
            "count": count,
            "percentage": (
                count
                / saved_train_rows
                * 100
            )
        })

    test_report = []

    for label, count in sorted(
        test_class_counts.items()
    ):

        test_report.append({
            "label": label,
            "count": count,
            "percentage": (
                count
                / saved_test_rows
                * 100
            )
        })

    pd.DataFrame(
        train_report
    ).to_csv(
        TRAIN_CLASS_REPORT,
        index=False
    )

    pd.DataFrame(
        test_report
    ).to_csv(
        TEST_CLASS_REPORT,
        index=False
    )

    # ========================================================
    # STEP 7: SAVE SUMMARY
    # ========================================================

    summary = pd.DataFrame([
        {
            "original_rows":
                EXPECTED_TOTAL_ROWS,

            "original_columns":
                EXPECTED_COLUMNS,

            "train_rows":
                saved_train_rows,

            "test_rows":
                saved_test_rows,

            "train_percentage":
                saved_train_rows
                / EXPECTED_TOTAL_ROWS
                * 100,

            "test_percentage":
                saved_test_rows
                / EXPECTED_TOTAL_ROWS
                * 100,

            "random_state":
                RANDOM_STATE,

            "stratified":
                True,

            "test_size":
                TEST_SIZE,

            "train_test_overlap":
                0
        }
    ])

    summary.to_csv(
        SUMMARY_REPORT,
        index=False
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 70)
    print("TRAIN / TEST SPLIT COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nCreated datasets:")

    print(
        f"  {TRAIN_FILE}"
    )

    print(
        f"  {TEST_FILE}"
    )

    print("\nCreated reports:")

    print(
        f"  {SUMMARY_REPORT}"
    )

    print(
        f"  {TRAIN_CLASS_REPORT}"
    )

    print(
        f"  {TEST_CLASS_REPORT}"
    )

    print("\nFinal dataset sizes:")

    print(
        f"  Training: "
        f"{saved_train_rows:,} rows"
    )

    print(
        f"  Testing : "
        f"{saved_test_rows:,} rows"
    )

    print(
        f"  Total   : "
        f"{saved_train_rows + saved_test_rows:,} rows"
    )

    print("\nImportant:")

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
        "- Test data remains untouched."
    )

    print(
        "\nThe train/test split is complete."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()