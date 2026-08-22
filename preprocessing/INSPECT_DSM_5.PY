
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# DSM-5 Dataset Inspection
# ============================================================


BASE_DIR = Path(
    "data/downstream/dsm5_symptoms"
)


# ============================================================
# INSPECT CSV
# ============================================================

def inspect_csv(file_path):

    print(
        "\n" + "=" * 70
    )

    print(
        f"FILE: {file_path}"
    )

    print(
        "=" * 70
    )

    try:

        df = pd.read_csv(
            file_path
        )

    except Exception as error:

        print(
            f"ERROR: {error}"
        )

        return

    print(
        f"\nRows    : {len(df):,}"
    )

    print(
        f"Columns : {len(df.columns)}"
    )

    print(
        "\nColumns:"
    )

    for column in df.columns:

        print(
            f"  - {column}"
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print(
        "\nMissing values:"
    )

    missing = (
        df.isna()
        .sum()
    )

    for column, count in (
        missing.items()
    ):

        if count > 0:

            print(
                f"  {column}: "
                f"{count:,}"
            )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    print(
        "\nDuplicate rows:"
    )

    print(
        df.duplicated().sum()
    )

    # --------------------------------------------------------
    # Unique values
    # --------------------------------------------------------

    print(
        "\nUnique values:"
    )

    for column in df.columns:

        unique_count = (
            df[column]
            .nunique(
                dropna=True
            )
        )

        print(
            f"  {column}: "
            f"{unique_count:,}"
        )

    # --------------------------------------------------------
    # DSM-5 symptom distribution
    # --------------------------------------------------------

    if (
        "DSM5_symptom"
        in df.columns
    ):

        print(
            "\nDSM-5 symptom distribution:"
        )

        counts = (
            df["DSM5_symptom"]
            .value_counts(
                dropna=False
            )
        )

        for symptom, count in (
            counts.items()
        ):

            percentage = (
                count
                / len(df)
                * 100
            )

            print(
                f"  {symptom}: "
                f"{count:,} "
                f"({percentage:.2f}%)"
            )

    # --------------------------------------------------------
    # Status distribution
    # --------------------------------------------------------

    if "status" in df.columns:

        print(
            "\nStatus distribution:"
        )

        counts = (
            df["status"]
            .value_counts(
                dropna=False
            )
        )

        for status, count in (
            counts.items()
        ):

            percentage = (
                count
                / len(df)
                * 100
            )

            print(
                f"  {status}: "
                f"{count:,} "
                f"({percentage:.2f}%)"
            )

    # --------------------------------------------------------
    # Samples
    # --------------------------------------------------------

    print(
        "\nFirst 5 records:"
    )

    print(
        df.head(5).to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "MindAdapt-XAI"
    )

    print(
        "DSM-5 Dataset Inspection"
    )

    print(
        "=" * 70
    )

    if not BASE_DIR.exists():

        print(
            "\nDSM-5 directory does not exist:"
        )

        print(
            BASE_DIR
        )

        return

    csv_files = list(
        BASE_DIR.rglob(
            "*.csv"
        )
    )

    print(
        f"\nCSV files found: "
        f"{len(csv_files)}"
    )

    if not csv_files:

        print(
            "\nNo DSM-5 CSV files found."
        )

        return

    for file_path in csv_files:

        inspect_csv(
            file_path
        )

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 INSPECTION COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":

    main()