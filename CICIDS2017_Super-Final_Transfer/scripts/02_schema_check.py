from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")


def main():

    files = sorted(
        RAW_DIR.glob("*.parquet")
    )

    schemas = {}

    for file in files:

        df = pd.read_parquet(file)

        schemas[file.name] = list(df.columns)

    reference_file = files[0]
    reference_columns = schemas[
        reference_file.name
    ]

    print(
        f"\nReference: {reference_file.name}"
    )

    for filename, columns in schemas.items():

        missing = set(reference_columns) - set(columns)
        extra = set(columns) - set(reference_columns)

        print("\n", filename)

        if not missing and not extra:

            print("  Schema: MATCH")

        else:

            print("  Missing:", missing)
            print("  Extra:", extra)


if __name__ == "__main__":
    main()