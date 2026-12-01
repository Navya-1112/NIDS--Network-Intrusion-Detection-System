from pathlib import Path
import pandas as pd
import numpy as np


RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    files = sorted(RAW_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            "No Parquet files found in data/raw/"
        )

    print("=" * 70)
    print("IDENTIFIER / POTENTIAL LEAKAGE ANALYSIS")
    print("=" * 70)

    all_results = []

    for file_path in files:

        print()
        print(f"Analyzing: {file_path.name}")

        df = pd.read_parquet(file_path)

        for column in df.columns:

            if str(column).strip().lower() == "label":
                continue

            series = df[column]

            result = {
                "file": file_path.name,
                "feature": column,
                "dtype": str(series.dtype),
                "rows": len(df),
                "unique_values": series.nunique(dropna=False),
                "unique_ratio": (
                    series.nunique(dropna=False) / len(df)
                ),
            }

            # ------------------------------------------------
            # Detect likely identifier-like features
            # ------------------------------------------------

            column_lower = str(column).strip().lower()

            identifier_keywords = [
                "flow id",
                "src ip",
                "source ip",
                "dst ip",
                "destination ip",
                "timestamp",
                "time",
                "address",
                "mac"
            ]

            result["identifier_name_candidate"] = any(
                keyword in column_lower
                for keyword in identifier_keywords
            )

            # ------------------------------------------------
            # Detect very high cardinality
            # ------------------------------------------------

            result["high_cardinality_candidate"] = (
                result["unique_ratio"] >= 0.90
            )

            all_results.append(result)

    report = pd.DataFrame(all_results)

    output = (
        REPORT_DIR /
        "identifier_leakage_analysis.csv"
    )

    report.to_csv(output, index=False)

    print()
    print("=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print()
    print(f"Report saved to: {output}")

    print()
    print("Potential identifier-name columns:")

    candidates = report[
        report["identifier_name_candidate"] == True
    ]

    if len(candidates) == 0:
        print("None found.")
    else:
        print(
            candidates[
                ["file", "feature", "dtype",
                 "unique_values", "unique_ratio"]
            ].to_string(index=False)
        )

    print()
    print("Potential high-cardinality columns:")

    high_cardinality = report[
        report["high_cardinality_candidate"] == True
    ]

    if len(high_cardinality) == 0:
        print("None found.")
    else:
        print(
            high_cardinality[
                ["file", "feature", "dtype",
                 "unique_values", "unique_ratio"]
            ].to_string(index=False)
        )

    print()
    print("IMPORTANT:")
    print("No files in data/raw/ were modified.")


if __name__ == "__main__":
    main()