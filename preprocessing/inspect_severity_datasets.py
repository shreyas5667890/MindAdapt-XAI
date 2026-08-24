import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Depression Severity Dataset Inspection
# ============================================================

BASE_DIR = Path(
    "data/downstream/depression_severity"
)


DATASETS = [
    "siyangliu_Depression_Severity_Dataset",
    "jordanfan_depression_severity_all",
    "paper-Luyen-Sang_Depression_Severity_Dataset_pred",
    "gaurkumarsoni_Depression_Severity_Dataset",
]


def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def inspect_file(file_path):

    print(f"\nFile: {file_path}")

    try:

        if file_path.suffix.lower() == ".csv":

            df = pd.read_csv(
                file_path,
                nrows=10000,
            )

        elif file_path.suffix.lower() == ".json":

            with open(
                file_path,
                "r",
                encoding="utf-8",
            ) as f:

                data = json.load(f)

            if isinstance(data, list):

                df = pd.DataFrame(data)

            elif isinstance(data, dict):

                df = pd.DataFrame(data)

            else:

                print(
                    "Unsupported JSON structure."
                )

                return

        elif file_path.suffix.lower() == ".jsonl":

            df = pd.read_json(
                file_path,
                lines=True,
                nrows=10000,
            )

        else:

            print(
                "Unsupported file type."
            )

            return

        print(
            f"Rows inspected : {len(df):,}"
        )

        print(
            f"Columns        : {len(df.columns)}"
        )

        print(
            "\nColumns:"
        )

        for column in df.columns:

            print(
                f"  - {column}"
            )

        print(
            "\nData types:"
        )

        print(
            df.dtypes
        )

        print(
            "\nMissing values:"
        )

        print(
            df.isnull().sum()
        )

        print(
            "\nSample records:"
        )

        print(
            df.head(5).to_string(
                index=False
            )
        )

        # ----------------------------------------------------
        # Unique values for categorical columns
        # ----------------------------------------------------

        print(
            "\nPotential label columns:"
        )

        for column in df.columns:

            try:

                unique_count = (
                    df[column]
                    .nunique(
                        dropna=True
                    )
                )

                if (
                    unique_count <= 30
                ):

                    print(
                        f"\n{column}"
                        f" ({unique_count} "
                        f"unique values):"
                    )

                    print(
                        df[column]
                        .value_counts(
                            dropna=False
                        )
                        .head(30)
                    )

            except TypeError:

                print(
                    f"{column}: "
                    "contains unhashable values"
                )

    except Exception as e:

        print(
            f"ERROR reading file:"
            f" {e}"
        )


def main():

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Depression Severity Dataset Inspection"
    )
    print("=" * 70)

    print(
        "\nConfigured directory:"
    )

    print(
        BASE_DIR
    )

    if not BASE_DIR.exists():

        print(
            "\nERROR:"
        )

        print(
            "Severity dataset directory "
            "does not exist."
        )

        return

    print_section(
        "DISCOVERING DATASETS"
    )

    all_files = []

    for dataset_name in DATASETS:

        dataset_dir = (
            BASE_DIR / dataset_name
        )

        print(
            f"\nDataset:"
            f" {dataset_name}"
        )

        if not dataset_dir.exists():

            print(
                "  Directory not found."
            )

            continue

        files = [
            p
            for p in dataset_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower()
            in [
                ".csv",
                ".json",
                ".jsonl",
            ]
        ]

        if not files:

            print(
                "  No CSV/JSON/JSONL files found."
            )

            continue

        for file_path in files:

            print(
                f"  {file_path}"
            )

            all_files.append(
                file_path
            )

    print_section(
        "DATASET FILE INSPECTION"
    )

    for file_path in all_files:

        inspect_file(
            file_path
        )

    print_section(
        "INSPECTION COMPLETE"
    )

    print(
        "\nNo source dataset was modified."
    )


if __name__ == "__main__":

    main()
    