"""
07_combine_cleaned_data.py

Purpose:
    Combine all validated CIC-IDS2017 cleaned Parquet files into
    one master Parquet dataset.

    The individual cleaned files may have compatible columns but
    slightly different underlying numeric data types. This script
    harmonizes those types before combination.

Input:
    data/cleaned/*-cleaned.parquet

Output:
    data/cleaned/CICIDS2017_cleaned_master.parquet

Reports:
    reports/combined_dataset_summary.csv
    reports/combined_class_distribution.csv
    reports/combined_schema_harmonization.csv

Important:
    - Raw files are NOT modified.
    - Individual cleaned files are NOT modified.
    - No rows are intentionally removed.
    - No SMOTE is applied.
    - No scaling is applied.
    - No correlation-based feature deletion is applied.
    - No additional feature selection is performed.
"""

from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_FILE = CLEANED_DIR / "CICIDS2017_cleaned_master.parquet"

SUMMARY_REPORT = REPORTS_DIR / "combined_dataset_summary.csv"
CLASS_REPORT = REPORTS_DIR / "combined_class_distribution.csv"
SCHEMA_REPORT = REPORTS_DIR / "combined_schema_harmonization.csv"


# ============================================================
# INPUT FILES
# ============================================================

EXPECTED_FILES = [
    "Benign-Monday-no-metadata-cleaned.parquet",
    "Botnet-Friday-no-metadata-cleaned.parquet",
    "Bruteforce-Tuesday-no-metadata-cleaned.parquet",
    "DDoS-Friday-no-metadata-cleaned.parquet",
    "DoS-Wednesday-no-metadata-cleaned.parquet",
    "Infiltration-Thursday-no-metadata-cleaned.parquet",
    "Portscan-Friday-no-metadata-cleaned.parquet",
    "WebAttacks-Thursday-no-metadata-cleaned.parquet",
]


# ============================================================
# EXPECTED DATASET INFORMATION
# ============================================================

EXPECTED_COLUMNS = 64
EXPECTED_TOTAL_ROWS = 2_313_810
LABEL_COLUMN = "Label"


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(label):

    if pd.isna(label):
        return label

    label = str(label).strip()

    replacements = {
        "Web Attack � Brute Force":
            "Web Attack - Brute Force",

        "Web Attack � Sql Injection":
            "Web Attack - Sql Injection",

        "Web Attack � XSS":
            "Web Attack - XSS",
    }

    return replacements.get(label, label)


# ============================================================
# GET INPUT FILES
# ============================================================

def get_input_files():

    files = []

    for filename in EXPECTED_FILES:

        filepath = CLEANED_DIR / filename

        if not filepath.exists():

            raise FileNotFoundError(
                f"Missing cleaned file: {filepath}"
            )

        files.append(filepath)

    return files


# ============================================================
# DETERMINE COMMON SCHEMA
# ============================================================

def determine_common_schema(input_files):

    print("\n" + "=" * 70)
    print("ANALYZING PARQUET SCHEMAS")
    print("=" * 70)

    schemas = []

    for filepath in input_files:

        print(
            f"\nReading schema: {filepath.name}"
        )

        schema = pq.read_schema(filepath)

        if len(schema.names) != EXPECTED_COLUMNS:

            raise ValueError(
                f"{filepath.name} has "
                f"{len(schema.names)} columns. "
                f"Expected {EXPECTED_COLUMNS}."
            )

        schemas.append(schema)

    print(
        "\nAttempting to create a common compatible schema..."
    )

    try:

        # Newer PyArrow versions support permissive promotion.
        common_schema = pa.unify_schemas(
            schemas,
            promote_options="permissive"
        )

    except TypeError:

        # Compatibility fallback for older PyArrow versions.
        print(
            "\nPyArrow does not support "
            "'promote_options=permissive'."
        )

        print(
            "Using standard schema unification."
        )

        common_schema = pa.unify_schemas(schemas)

    except pa.ArrowInvalid as e:

        raise ValueError(
            "The eight cleaned files contain data types "
            "that PyArrow cannot safely unify.\n"
            f"Original error: {e}"
        )

    if len(common_schema.names) != EXPECTED_COLUMNS:

        raise ValueError(
            "Common schema does not contain "
            f"{EXPECTED_COLUMNS} columns."
        )

    print(
        "\nCommon schema successfully created."
    )

    return common_schema, schemas


# ============================================================
# REPORT SCHEMA DIFFERENCES
# ============================================================

def create_schema_report(
    input_files,
    schemas,
    common_schema
):

    records = []

    common_fields = {
        field.name: field
        for field in common_schema
    }

    for filepath, schema in zip(
        input_files,
        schemas
    ):

        file_fields = {
            field.name: field
            for field in schema
        }

        for column in common_schema.names:

            original_type = str(
                file_fields[column].type
            )

            common_type = str(
                common_fields[column].type
            )

            records.append({
                "source_file": filepath.name,
                "column": column,
                "original_dtype": original_type,
                "common_dtype": common_type,
                "type_changed": (
                    original_type != common_type
                )
            })

    report = pd.DataFrame(records)

    report.to_csv(
        SCHEMA_REPORT,
        index=False
    )

    changed = report[
        report["type_changed"]
    ]

    print("\nSchema harmonization summary:")

    if changed.empty:

        print(
            "  No data types required harmonization."
        )

    else:

        print(
            f"  {len(changed)} file/column "
            "combinations required harmonization."
        )

        print(
            "\nColumns requiring harmonization:"
        )

        unique_columns = (
            changed["column"]
            .drop_duplicates()
            .tolist()
        )

        for column in unique_columns:

            print(
                f"  - {column}"
            )

    print(
        f"\nSchema report saved to:"
        f"\n  {SCHEMA_REPORT}"
    )

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 CLEANED DATASET COMBINATION")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Get files
    # --------------------------------------------------------

    print("\nChecking cleaned input files...")

    input_files = get_input_files()

    for filepath in input_files:

        print(
            f"  FOUND: {filepath.name}"
        )

    print(
        f"\nAll {len(input_files)} cleaned files found."
    )

    # --------------------------------------------------------
    # Prevent overwrite
    # --------------------------------------------------------

    if OUTPUT_FILE.exists():

        print("\nERROR:")

        print(
            "The master dataset already exists:"
        )

        print(
            f"  {OUTPUT_FILE}"
        )

        print(
            "\nDelete the existing master dataset first:"
        )

        print(
            "  rm "
            "data/cleaned/"
            "CICIDS2017_cleaned_master.parquet"
        )

        sys.exit(1)

    # ========================================================
    # DETERMINE COMMON SCHEMA
    # ========================================================

    common_schema, original_schemas = (
        determine_common_schema(input_files)
    )

    schema_report = create_schema_report(
        input_files,
        original_schemas,
        common_schema
    )

    # ========================================================
    # VARIABLES
    # ========================================================

    writer = None

    total_rows = 0

    all_class_counts = {}

    summary_records = []

    # ========================================================
    # COMBINE FILES
    # ========================================================

    try:

        for index, filepath in enumerate(
            input_files,
            start=1
        ):

            print("\n" + "-" * 70)
            print(
                f"Processing file "
                f"{index}/{len(input_files)}"
            )
            print("-" * 70)

            print(
                f"File: {filepath.name}"
            )

            # ------------------------------------------------
            # Read cleaned file
            # ------------------------------------------------

            df = pd.read_parquet(filepath)

            rows = len(df)
            columns = len(df.columns)

            print(
                f"Rows    : {rows:,}"
            )

            print(
                f"Columns : {columns}"
            )

            # ------------------------------------------------
            # Basic checks
            # ------------------------------------------------

            if columns != EXPECTED_COLUMNS:

                raise ValueError(
                    f"{filepath.name} has "
                    f"{columns} columns. "
                    f"Expected {EXPECTED_COLUMNS}."
                )

            if LABEL_COLUMN not in df.columns:

                raise ValueError(
                    f"{LABEL_COLUMN} column missing "
                    f"from {filepath.name}."
                )

            # ------------------------------------------------
            # Normalize labels
            # ------------------------------------------------

            df[LABEL_COLUMN] = (
                df[LABEL_COLUMN]
                .astype("string")
                .map(normalize_label)
            )

            # ------------------------------------------------
            # Check missing values
            # ------------------------------------------------

            missing_values = int(
                df.isna().sum().sum()
            )

            if missing_values != 0:

                raise ValueError(
                    f"{filepath.name} contains "
                    f"{missing_values} missing values."
                )

            # ------------------------------------------------
            # Check infinite values
            # ------------------------------------------------

            import numpy as np

            numeric_columns = (
                df.select_dtypes(
                    include="number"
                ).columns
            )

            infinite_values = 0

            if len(numeric_columns) > 0:

                infinite_values = int(
                    np.isinf(
                        df[numeric_columns].to_numpy(
                            dtype="float64",
                            copy=False
                        )
                    ).sum()
                )

            if infinite_values != 0:

                raise ValueError(
                    f"{filepath.name} contains "
                    f"{infinite_values} infinite values."
                )

            # ------------------------------------------------
            # Check duplicate rows
            # ------------------------------------------------

            duplicate_rows = int(
                df.duplicated().sum()
            )

            if duplicate_rows != 0:

                raise ValueError(
                    f"{filepath.name} contains "
                    f"{duplicate_rows} duplicate rows."
                )

            # ------------------------------------------------
            # Class distribution
            # ------------------------------------------------

            class_counts = (
                df[LABEL_COLUMN]
                .value_counts(
                    dropna=False
                )
                .sort_index()
            )

            print("\nClass distribution:")

            for label, count in class_counts.items():

                print(
                    f"  {label}: {count:,}"
                )

                all_class_counts[label] = (
                    all_class_counts.get(
                        label,
                        0
                    )
                    + int(count)
                )

            # ------------------------------------------------
            # Convert DataFrame to Arrow
            # ------------------------------------------------

            table = pa.Table.from_pandas(
                df,
                preserve_index=False
            )

            # ------------------------------------------------
            # Ensure column order follows common schema
            # ------------------------------------------------

            table = table.select(
                common_schema.names
            )

            # ------------------------------------------------
            # Cast to common schema
            # ------------------------------------------------

            try:

                table = table.cast(
                    common_schema,
                    safe=True
                )

            except pa.ArrowInvalid as e:

                print(
                    "\nERROR while converting "
                    f"{filepath.name} to common schema."
                )

                print(
                    f"Details: {e}"
                )

                raise

            # ------------------------------------------------
            # Initialize Parquet writer
            # ------------------------------------------------

            if writer is None:

                writer = pq.ParquetWriter(
                    OUTPUT_FILE,
                    common_schema,
                    compression="snappy"
                )

                print(
                    "\nParquet writer initialized."
                )

            # ------------------------------------------------
            # Write table
            # ------------------------------------------------

            writer.write_table(table)

            total_rows += rows

            print(
                f"\nWritten: {rows:,} rows"
            )

            print(
                f"Cumulative rows: "
                f"{total_rows:,}"
            )

            summary_records.append({
                "source_file": filepath.name,
                "rows": rows,
                "columns": columns,
                "missing_values": missing_values,
                "infinite_values": infinite_values,
                "duplicate_rows": duplicate_rows,
            })

    finally:

        if writer is not None:

            writer.close()

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("MASTER DATASET VALIDATION")
    print("=" * 70)

    master_parquet = pq.ParquetFile(
        OUTPUT_FILE
    )

    master_rows = (
        master_parquet
        .metadata
        .num_rows
    )

    master_columns = len(
        master_parquet
        .schema_arrow
        .names
    )

    print(
        f"\nMaster rows    : "
        f"{master_rows:,}"
    )

    print(
        f"Master columns : "
        f"{master_columns}"
    )

    # --------------------------------------------------------
    # Row count
    # --------------------------------------------------------

    if master_rows != EXPECTED_TOTAL_ROWS:

        raise ValueError(
            f"Expected "
            f"{EXPECTED_TOTAL_ROWS:,} rows, "
            f"but master contains "
            f"{master_rows:,}."
        )

    print(
        "Row count check : PASS"
    )

    # --------------------------------------------------------
    # Column count
    # --------------------------------------------------------

    if master_columns != EXPECTED_COLUMNS:

        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} columns, "
            f"but master contains "
            f"{master_columns}."
        )

    print(
        "Column count check: PASS"
    )

    # --------------------------------------------------------
    # Label
    # --------------------------------------------------------

    master_column_names = (
        master_parquet
        .schema_arrow
        .names
    )

    if LABEL_COLUMN not in master_column_names:

        raise ValueError(
            "Label column missing from master dataset."
        )

    print(
        "Label column check: PASS"
    )

    # --------------------------------------------------------
    # Source row total
    # --------------------------------------------------------

    source_total_rows = sum(
        record["rows"]
        for record in summary_records
    )

    print(
        f"\nSource rows total : "
        f"{source_total_rows:,}"
    )

    print(
        f"Master rows total : "
        f"{master_rows:,}"
    )

    if source_total_rows != master_rows:

        raise ValueError(
            "Source and master row counts do not match."
        )

    print(
        "Source/master row check: PASS"
    )

    # ========================================================
    # SAVE SUMMARY REPORT
    # ========================================================

    summary_df = pd.DataFrame(
        summary_records
    )

    total_record = {
        "source_file": "TOTAL",
        "rows": summary_df["rows"].sum(),
        "columns": EXPECTED_COLUMNS,
        "missing_values": summary_df[
            "missing_values"
        ].sum(),
        "infinite_values": summary_df[
            "infinite_values"
        ].sum(),
        "duplicate_rows": summary_df[
            "duplicate_rows"
        ].sum(),
    }

    summary_df = pd.concat(
        [
            summary_df,
            pd.DataFrame([total_record])
        ],
        ignore_index=True
    )

    summary_df.to_csv(
        SUMMARY_REPORT,
        index=False
    )

    # ========================================================
    # SAVE CLASS DISTRIBUTION
    # ========================================================

    class_report = pd.DataFrame(
        {
            "Label": list(
                all_class_counts.keys()
            ),
            "Count": list(
                all_class_counts.values()
            ),
        }
    )

    class_report = (
        class_report
        .sort_values("Label")
        .reset_index(drop=True)
    )

    class_report["Percentage"] = (
        class_report["Count"]
        / class_report["Count"].sum()
        * 100
    )

    class_report.to_csv(
        CLASS_REPORT,
        index=False
    )

    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    print("\n" + "=" * 70)
    print("COMBINATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"\nMaster dataset:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print(
        f"\nTotal rows   : "
        f"{master_rows:,}"
    )

    print(
        f"Total columns: "
        f"{master_columns}"
    )

    print("\nReports created:")

    print(
        f"  {SUMMARY_REPORT}"
    )

    print(
        f"  {CLASS_REPORT}"
    )

    print(
        f"  {SCHEMA_REPORT}"
    )

    print("\nFinal class distribution:")

    for label, count in sorted(
        all_class_counts.items()
    ):

        percentage = (
            count / master_rows * 100
        )

        print(
            f"  {label}: "
            f"{count:,} "
            f"({percentage:.4f}%)"
        )

    print("\nImportant:")

    print(
        "- Raw files were NOT modified."
    )

    print(
        "- Individual cleaned files were NOT modified."
    )

    print(
        "- No rows were intentionally removed."
    )

    print(
        "- No SMOTE was applied."
    )

    print(
        "- No scaling was applied."
    )

    print(
        "- No correlation-based deletion was applied."
    )

    print(
        "- No additional feature selection was performed."
    )

    print(
        "\nThe combined dataset is ready "
        "for the next analysis stage."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()