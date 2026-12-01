from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# STEP 11
# Create an unseen-DDoS evaluation split
#
# Training:
#   All CIC-IDS2017 scenarios EXCEPT DDoS-Friday
#
# Testing:
#   The complete DDoS-Friday scenario
#
# Important:
#   - Raw data is NOT modified
#   - Existing train.parquet is NOT modified
#   - Existing test.parquet is NOT modified
#   - No SMOTE
#   - No scaling
#   - No feature selection
#   - No rows are removed
# ============================================================


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
OUTPUT_DIR = PROJECT_ROOT / "data" / "unseen_ddos"
REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. INPUT FILES
# ------------------------------------------------------------

SCENARIO_FILES = {
    "Benign-Monday": CLEANED_DIR / "Benign-Monday-no-metadata-cleaned.parquet",
    "Botnet-Friday": CLEANED_DIR / "Botnet-Friday-no-metadata-cleaned.parquet",
    "Bruteforce-Tuesday": CLEANED_DIR / "Bruteforce-Tuesday-no-metadata-cleaned.parquet",
    "DDoS-Friday": CLEANED_DIR / "DDoS-Friday-no-metadata-cleaned.parquet",
    "DoS-Wednesday": CLEANED_DIR / "DoS-Wednesday-no-metadata-cleaned.parquet",
    "Infiltration-Thursday": CLEANED_DIR / "Infiltration-Thursday-no-metadata-cleaned.parquet",
    "Portscan-Friday": CLEANED_DIR / "Portscan-Friday-no-metadata-cleaned.parquet",
    "WebAttacks-Thursday": CLEANED_DIR / "WebAttacks-Thursday-no-metadata-cleaned.parquet",
}


TRAIN_FILE = OUTPUT_DIR / "train_unseen_ddos.parquet"
TEST_FILE = OUTPUT_DIR / "test_unseen_ddos.parquet"


# ------------------------------------------------------------
# 3. SETTINGS
# ------------------------------------------------------------

BATCH_SIZE = 50_000

LABEL_COLUMN = "Label"


# ------------------------------------------------------------
# 4. CHECK INPUT FILES
# ------------------------------------------------------------

print("=" * 70)
print("STEP 11 - UNSEEN DDoS SPLIT")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nChecking input files...")

for scenario, path in SCENARIO_FILES.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found for {scenario}:\n{path}"
        )

    print(f"[OK] {scenario}: {path.name}")


# ------------------------------------------------------------
# 5. CHECK SCHEMAS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CHECKING INPUT SCHEMAS")
print("=" * 70)

scenario_schemas = {}

for scenario, path in SCENARIO_FILES.items():

    parquet_file = pq.ParquetFile(path)

    schema = parquet_file.schema_arrow

    scenario_schemas[scenario] = schema

    print(
        f"{scenario:<25} "
        f"rows={parquet_file.metadata.num_rows:,} "
        f"columns={len(schema.names)}"
    )


# All files must have the same column names
reference_columns = scenario_schemas["Benign-Monday"].names

for scenario, schema in scenario_schemas.items():

    if schema.names != reference_columns:
        raise ValueError(
            f"Column mismatch detected in {scenario}.\n"
            f"Expected:\n{reference_columns}\n"
            f"Found:\n{schema.names}"
        )


print("\n[PASS] All input files have the same 64-column structure.")


# ------------------------------------------------------------
# 6. CREATE A UNIFIED ARROW SCHEMA
#
# This is the important fix.
#
# CIC-IDS2017 files can store the same feature using different
# integer sizes, for example:
#
#     int8
#     int16
#     int32
#
# We create one safe common schema and convert every file to it.
#
# This does NOT change the meaning of the features.
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING UNIFIED SCHEMA")
print("=" * 70)

try:

    unified_schema = pa.unify_schemas(
        list(scenario_schemas.values()),
        promote_options="permissive"
    )

except TypeError:

    # Compatibility fallback for older PyArrow versions
    print(
        "[INFO] Using compatibility mode for PyArrow schema unification."
    )

    unified_schema = pa.unify_schemas(
        list(scenario_schemas.values())
    )


print(
    f"[PASS] Unified schema created with "
    f"{len(unified_schema.names)} columns."
)


# ------------------------------------------------------------
# 7. VERIFY LABEL COLUMN
# ------------------------------------------------------------

if LABEL_COLUMN not in unified_schema.names:
    raise ValueError(
        f"'{LABEL_COLUMN}' column was not found."
    )

print(f"[PASS] '{LABEL_COLUMN}' column found.")


# ------------------------------------------------------------
# 8. DEFINE TRAINING AND TEST SCENARIOS
# ------------------------------------------------------------

TEST_SCENARIO = "DDoS-Friday"

TRAIN_SCENARIOS = [
    scenario
    for scenario in SCENARIO_FILES
    if scenario != TEST_SCENARIO
]


print("\n" + "=" * 70)
print("SPLIT DESIGN")
print("=" * 70)

print("\nTraining scenarios:")

for scenario in TRAIN_SCENARIOS:
    print(f"  - {scenario}")

print("\nUnseen test scenario:")
print(f"  - {TEST_SCENARIO}")


# ------------------------------------------------------------
# 9. CALCULATE EXPECTED ROW COUNTS
# ------------------------------------------------------------

expected_train_rows = 0

for scenario in TRAIN_SCENARIOS:

    parquet_file = pq.ParquetFile(
        SCENARIO_FILES[scenario]
    )

    expected_train_rows += parquet_file.metadata.num_rows


expected_test_rows = pq.ParquetFile(
    SCENARIO_FILES[TEST_SCENARIO]
).metadata.num_rows


print("\nExpected rows:")
print(f"  Training: {expected_train_rows:,}")
print(f"  Testing : {expected_test_rows:,}")


# ------------------------------------------------------------
# 10. REMOVE OLD OUTPUT FILES
# ------------------------------------------------------------

if TRAIN_FILE.exists():
    TRAIN_FILE.unlink()

if TEST_FILE.exists():
    TEST_FILE.unlink()


# ------------------------------------------------------------
# 11. FUNCTION TO CONVERT TABLE TO UNIFIED SCHEMA
# ------------------------------------------------------------

def convert_to_unified_schema(table):

    # Convert the column data types to the unified schema
    table = table.cast(
        unified_schema,
        safe=True
    )

    # Make sure metadata is consistent
    table = table.replace_schema_metadata(
        unified_schema.metadata
    )

    return table


# ------------------------------------------------------------
# 12. WRITE TRAINING DATASET
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING TRAINING DATASET")
print("=" * 70)

train_writer = None
train_rows_written = 0


try:

    for scenario in TRAIN_SCENARIOS:

        input_file = SCENARIO_FILES[scenario]

        print(f"\nProcessing: {scenario}")

        parquet_file = pq.ParquetFile(input_file)

        scenario_rows = 0

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ):

            table = pa.Table.from_batches([batch])

            # Convert to the common schema
            table = convert_to_unified_schema(table)

            # Create writer only once
            if train_writer is None:

                train_writer = pq.ParquetWriter(
                    TRAIN_FILE,
                    unified_schema,
                    compression="snappy"
                )

            train_writer.write_table(table)

            rows = table.num_rows

            train_rows_written += rows
            scenario_rows += rows

        print(
            f"  Rows written: {scenario_rows:,}"
        )


finally:

    if train_writer is not None:
        train_writer.close()


print(
    f"\nTraining dataset complete: "
    f"{train_rows_written:,} rows"
)


# ------------------------------------------------------------
# 13. WRITE UNSEEN DDoS TEST DATASET
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING UNSEEN DDoS TEST DATASET")
print("=" * 70)

test_writer = None
test_rows_written = 0


try:

    input_file = SCENARIO_FILES[TEST_SCENARIO]

    parquet_file = pq.ParquetFile(input_file)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):

        table = pa.Table.from_batches([batch])

        # Convert to the same unified schema
        table = convert_to_unified_schema(table)

        # Create writer once
        if test_writer is None:

            test_writer = pq.ParquetWriter(
                TEST_FILE,
                unified_schema,
                compression="snappy"
            )

        test_writer.write_table(table)

        test_rows_written += table.num_rows


finally:

    if test_writer is not None:
        test_writer.close()


print(
    f"Testing dataset complete: "
    f"{test_rows_written:,} rows"
)


# ------------------------------------------------------------
# 14. VALIDATE OUTPUT FILES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("VALIDATING OUTPUT FILES")
print("=" * 70)


if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        "Training output file was not created."
    )


if not TEST_FILE.exists():
    raise FileNotFoundError(
        "Testing output file was not created."
    )


train_pf = pq.ParquetFile(TRAIN_FILE)
test_pf = pq.ParquetFile(TEST_FILE)


actual_train_rows = train_pf.metadata.num_rows
actual_test_rows = test_pf.metadata.num_rows


print("\nRow-count validation:")

print(
    f"Training expected : {expected_train_rows:,}"
)

print(
    f"Training actual   : {actual_train_rows:,}"
)

print(
    f"Testing expected  : {expected_test_rows:,}"
)

print(
    f"Testing actual    : {actual_test_rows:,}"
)


if actual_train_rows != expected_train_rows:

    raise ValueError(
        "Training row count does not match expected count."
    )


if actual_test_rows != expected_test_rows:

    raise ValueError(
        "Testing row count does not match expected count."
    )


print("\n[PASS] Row counts are correct.")


# ------------------------------------------------------------
# 15. VALIDATE COLUMN COUNTS
# ------------------------------------------------------------

train_schema = train_pf.schema_arrow
test_schema = test_pf.schema_arrow


if len(train_schema.names) != 64:
    raise ValueError(
        f"Training dataset has {len(train_schema.names)} columns. "
        f"Expected 64."
    )


if len(test_schema.names) != 64:
    raise ValueError(
        f"Testing dataset has {len(test_schema.names)} columns. "
        f"Expected 64."
    )


if train_schema.names != test_schema.names:

    raise ValueError(
        "Training and testing column names do not match."
    )


print(
    "[PASS] Training and testing datasets both have 64 columns."
)


# ------------------------------------------------------------
# 16. CHECK LABEL DISTRIBUTIONS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CHECKING CLASS DISTRIBUTIONS")
print("=" * 70)


train_labels = []
test_labels = []


# Read only Label column in batches.
# This keeps memory usage low.

for batch in pq.ParquetFile(TRAIN_FILE).iter_batches(
    batch_size=BATCH_SIZE,
    columns=[LABEL_COLUMN]
):

    df = batch.to_pandas()

    train_labels.extend(
        df[LABEL_COLUMN].tolist()
    )


for batch in pq.ParquetFile(TEST_FILE).iter_batches(
    batch_size=BATCH_SIZE,
    columns=[LABEL_COLUMN]
):

    df = batch.to_pandas()

    test_labels.extend(
        df[LABEL_COLUMN].tolist()
    )


train_distribution = (
    pd.Series(train_labels)
    .value_counts()
    .rename_axis(LABEL_COLUMN)
    .reset_index(name="Count")
)


test_distribution = (
    pd.Series(test_labels)
    .value_counts()
    .rename_axis(LABEL_COLUMN)
    .reset_index(name="Count")
)


train_distribution["Percentage"] = (
    train_distribution["Count"]
    / train_distribution["Count"].sum()
    * 100
)


test_distribution["Percentage"] = (
    test_distribution["Count"]
    / test_distribution["Count"].sum()
    * 100
)


# ------------------------------------------------------------
# 17. SAVE CLASS DISTRIBUTION REPORTS
# ------------------------------------------------------------

train_report = (
    REPORT_DIR
    / "unseen_ddos_train_class_distribution.csv"
)


test_report = (
    REPORT_DIR
    / "unseen_ddos_test_class_distribution.csv"
)


train_distribution.to_csv(
    train_report,
    index=False
)


test_distribution.to_csv(
    test_report,
    index=False
)


# ------------------------------------------------------------
# 18. SAVE SPLIT SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame(
    [
        {
            "Split": "Training",
            "Scenarios": ", ".join(TRAIN_SCENARIOS),
            "Rows": actual_train_rows,
            "Columns": len(train_schema.names),
            "File": str(TRAIN_FILE),
        },
        {
            "Split": "Unseen DDoS Testing",
            "Scenarios": TEST_SCENARIO,
            "Rows": actual_test_rows,
            "Columns": len(test_schema.names),
            "File": str(TEST_FILE),
        },
    ]
)


summary_file = (
    REPORT_DIR
    / "unseen_ddos_split_summary.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


# ------------------------------------------------------------
# 19. FINAL VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

print(
    f"[PASS] Training rows : {actual_train_rows:,}"
)

print(
    f"[PASS] Testing rows  : {actual_test_rows:,}"
)

print(
    f"[PASS] Training cols : {len(train_schema.names)}"
)

print(
    f"[PASS] Testing cols  : {len(test_schema.names)}"
)

print(
    f"[PASS] Training schema = Testing schema"
)

print(
    f"[PASS] DDoS-Friday completely excluded from training"
)

print(
    f"[PASS] DDoS-Friday completely used as unseen test set"
)

print(
    f"[PASS] No SMOTE"
)

print(
    f"[PASS] No scaling"
)

print(
    f"[PASS] No feature selection"
)

print(
    f"[PASS] Existing train.parquet was not modified"
)

print(
    f"[PASS] Existing test.parquet was not modified"
)

print(
    f"[PASS] Raw files were not modified"
)


print("\n" + "=" * 70)
print("STEP 11 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOutput files:")

print(
    f"Training: {TRAIN_FILE}"
)

print(
    f"Testing : {TEST_FILE}"
)

print("\nReports:")

print(
    f"  {summary_file}"
)

print(
    f"  {train_report}"
)

print(
    f"  {test_report}"
)
