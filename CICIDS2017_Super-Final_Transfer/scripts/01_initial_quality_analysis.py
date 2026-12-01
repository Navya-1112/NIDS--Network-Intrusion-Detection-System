from pathlib import Path
import pandas as pd
import numpy as np


RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def standardize_column_name(name):
    name = str(name).strip()
    name = name.replace(" ", "_")
    name = name.replace("/", "_")
    name = name.replace("-", "_")
    return name


def find_duplicate_columns(df):
    duplicates = []

    columns = list(df.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            if df[columns[i]].equals(df[columns[j]]):
                duplicates.append(
                    f"{columns[j]} == {columns[i]}"
                )

    return duplicates


def analyze_file(file_path):

    print(f"Analyzing {file_path.name}")

    df = pd.read_parquet(file_path)

    result = {
        "file": file_path.name,
        "rows": len(df),
        "columns": len(df.columns),
    }

    # --------------------------------------------------
    # Column names
    # --------------------------------------------------

    result["column_names"] = " | ".join(
        str(c) for c in df.columns
    )

    # --------------------------------------------------
    # Data types
    # --------------------------------------------------

    result["data_types"] = str(
        df.dtypes.astype(str).to_dict()
    )

    # --------------------------------------------------
    # Missing values
    # --------------------------------------------------

    missing = df.isna().sum()

    result["total_missing_values"] = int(
        missing.sum()
    )

    result["columns_with_missing_values"] = int(
        (missing > 0).sum()
    )

    # --------------------------------------------------
    # Infinite values
    # --------------------------------------------------

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) > 0:

        infinite_mask = np.isinf(
            numeric_df.to_numpy()
        )

        result["infinite_values"] = int(
            infinite_mask.sum()
        )

    else:

        result["infinite_values"] = 0

    # --------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------

    result["duplicate_rows"] = int(
        df.duplicated().sum()
    )

    # --------------------------------------------------
    # Duplicate columns
    # --------------------------------------------------

    duplicate_columns = find_duplicate_columns(df)

    result["duplicate_columns"] = " | ".join(
        duplicate_columns
    )

    # --------------------------------------------------
    # Constant columns
    # --------------------------------------------------

    constant_columns = []

    for column in df.columns:

        if df[column].nunique(
            dropna=False
        ) <= 1:

            constant_columns.append(
                column
            )

    result["constant_columns"] = " | ".join(
        map(str, constant_columns)
    )

    # --------------------------------------------------
    # Near constant columns
    # --------------------------------------------------

    near_constant_columns = []

    threshold = 0.995

    for column in df.columns:

        frequencies = (
            df[column]
            .value_counts(
                normalize=True,
                dropna=False
            )
        )

        if (
            len(frequencies) > 0
            and frequencies.iloc[0] >= threshold
        ):

            near_constant_columns.append(
                f"{column}: "
                f"{frequencies.iloc[0]:.6f}"
            )

    result["near_constant_columns"] = " | ".join(
        near_constant_columns
    )

    # --------------------------------------------------
    # Label
    # --------------------------------------------------

    label_candidates = [
        c for c in df.columns
        if str(c).strip().lower() == "label"
    ]

    if label_candidates:

        label_column = label_candidates[0]

        labels = (
            df[label_column]
            .astype("string")
            .str.strip()
        )

        result["label_column"] = label_column

        result["number_of_classes"] = (
            labels.nunique(dropna=False)
        )

        result["unique_labels"] = " | ".join(
            sorted(
                labels.dropna()
                .unique()
                .tolist()
            )
        )

        result["class_distribution"] = str(
            labels.value_counts(
                dropna=False
            ).to_dict()
        )

    else:

        result["label_column"] = "NOT FOUND"
        result["number_of_classes"] = ""
        result["unique_labels"] = ""
        result["class_distribution"] = ""

    return result


def main():

    files = sorted(
        RAW_DIR.glob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            "No Parquet files found in data/raw/"
        )

    results = []

    for file_path in files:

        results.append(
            analyze_file(file_path)
        )

    report = pd.DataFrame(results)

    output = (
        REPORT_DIR /
        "initial_quality_report.csv"
    )

    report.to_csv(
        output,
        index=False
    )

    print()
    print("Initial analysis completed.")
    print(f"Report saved to: {output}")


if __name__ == "__main__":
    main()