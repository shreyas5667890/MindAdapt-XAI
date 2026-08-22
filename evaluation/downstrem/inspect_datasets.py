import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Downstream Dataset Inspection
# ============================================================
#
# Purpose:
#   Automatically inspect every downloaded downstream dataset
#   under:
#
#       data/downstream/
#
# Categories:
#
#   1. Depression Detection
#   2. Depression Severity
#   3. DSM-5 Symptoms
#
# This script DOES NOT:
#
#   - modify datasets
#   - clean datasets
#   - merge datasets
#   - remove duplicates
#   - change labels
#
# It only performs analysis and creates reports.
# ============================================================


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "data/downstream"
)

REPORT_DIR = Path(
    "results/downstream_analysis"
)

REPORT_FILE = (
    REPORT_DIR
    / "downstream_dataset_analysis.json"
)


# ============================================================
# SUPPORTED FILE TYPES
# ============================================================

SUPPORTED_FILES = {
    ".csv",
    ".json",
    ".jsonl",
    ".xlsx",
    ".xls",
    ".parquet",
}


# ============================================================
# DATASET CATEGORY DETECTION
# ============================================================

def get_category(dataset_path):

    parts = [
        part.lower()
        for part in dataset_path.parts
    ]

    if "depression_detection" in parts:

        return "depression_detection"

    if "depression_severity" in parts:

        return "depression_severity"

    if "dsm5_symptoms" in parts:

        return "dsm5_symptoms"

    return "unknown"


# ============================================================
# LOAD FILE
# ============================================================

def load_file(file_path):

    suffix = (
        file_path.suffix.lower()
    )

    try:

        if suffix == ".csv":

            return pd.read_csv(
                file_path,
                low_memory=False,
            )

        elif suffix == ".json":

            # Try normal JSON first
            try:

                return pd.read_json(
                    file_path
                )

            except ValueError:

                # Try JSON Lines
                return pd.read_json(
                    file_path,
                    lines=True,
                )

        elif suffix == ".jsonl":

            return pd.read_json(
                file_path,
                lines=True,
            )

        elif suffix in {
            ".xlsx",
            ".xls",
        }:

            return pd.read_excel(
                file_path
            )

        elif suffix == ".parquet":

            return pd.read_parquet(
                file_path
            )

        else:

            return None

    except Exception as error:

        print(
            f"ERROR loading "
            f"{file_path}"
        )

        print(
            f"Reason: {error}"
        )

        return None


# ============================================================
# FIND DATA FILES
# ============================================================

def find_dataset_files():

    print(
        "\nSearching for downloaded datasets..."
    )

    files = []

    if not BASE_DIR.exists():

        print(
            f"\nERROR: "
            f"{BASE_DIR} does not exist."
        )

        return files

    for file_path in BASE_DIR.rglob("*"):

        if not file_path.is_file():

            continue

        if (
            file_path.suffix.lower()
            not in SUPPORTED_FILES
        ):

            continue

        # Ignore metadata files
        if file_path.name.lower() in {
            "metadata.json",
        }:

            continue

        files.append(
            file_path
        )

    return sorted(files)


# ============================================================
# COLUMN INFORMATION
# ============================================================

def analyze_columns(df):

    result = {}

    for column in df.columns:

        series = df[column]

        result[column] = {

            "dtype": str(
                series.dtype
            ),

            "missing": int(
                series.isna().sum()
            ),

            "missing_percentage": (
                float(
                    series.isna().mean()
                    * 100
                )
            ),

            "unique_values": int(
                series.nunique(
                    dropna=True
                )
            ),

        }

    return result


# ============================================================
# POSSIBLE TEXT COLUMNS
# ============================================================

def identify_text_columns(df):

    text_columns = []

    keywords = [
        "text",
        "comment",
        "post",
        "sentence",
        "content",
        "input",
        "output",
        "clean_text",
        "statement",
        "body",
        "description",
    ]

    for column in df.columns:

        column_lower = (
            str(column).lower()
        )

        if any(
            keyword in column_lower
            for keyword in keywords
        ):

            text_columns.append(
                column
            )

    # Also detect object/string columns
    for column in df.columns:

        if (
            column in text_columns
        ):

            continue

        if (
            pd.api.types
            .is_string_dtype(
                df[column]
            )
        ):

            text_columns.append(
                column
            )

    return text_columns


# ============================================================
# TEXT STATISTICS
# ============================================================

def analyze_text_columns(
    df,
    text_columns,
):

    results = {}

    for column in text_columns:

        series = (
            df[column]
            .fillna("")
            .astype(str)
        )

        character_lengths = (
            series.str.len()
        )

        word_lengths = (
            series
            .str.split()
            .str.len()
        )

        results[str(column)] = {

            "average_characters": (
                float(
                    character_lengths.mean()
                )
            ),

            "median_characters": (
                float(
                    character_lengths.median()
                )
            ),

            "minimum_characters": (
                int(
                    character_lengths.min()
                )
            ),

            "maximum_characters": (
                int(
                    character_lengths.max()
                )
            ),

            "average_words": (
                float(
                    word_lengths.mean()
                )
            ),

            "median_words": (
                float(
                    word_lengths.median()
                )
            ),

            "empty_strings": int(
                (
                    series.str.strip()
                    == ""
                ).sum()
            ),

        }

    return results


# ============================================================
# LABEL CANDIDATE DETECTION
# ============================================================

def identify_label_candidates(df):

    candidates = []

    keywords = [
        "label",
        "target",
        "class",
        "category",
        "severity",
        "depression",
        "is_depression",
        "symptom",
        "diagnosis",
        "output",
    ]

    for column in df.columns:

        column_lower = (
            str(column).lower()
        )

        if any(
            keyword in column_lower
            for keyword in keywords
        ):

            candidates.append(
                column
            )

    return candidates


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

def analyze_label_columns(
    df,
    label_columns,
):

    results = {}

    for column in label_columns:

        series = df[column]

        # Avoid extremely high-cardinality
        # columns being dumped into the report.
        unique_count = (
            series.nunique(
                dropna=True
            )
        )

        if unique_count > 100:

            results[str(column)] = {

                "unique_values": int(
                    unique_count
                ),

                "distribution": (
                    "Skipped: "
                    "more than 100 "
                    "unique values"
                ),

            }

            continue

        value_counts = (
            series
            .value_counts(
                dropna=False
            )
        )

        distribution = {}

        for value, count in (
            value_counts.items()
        ):

            distribution[
                str(value)
            ] = int(count)

        results[str(column)] = {

            "unique_values": int(
                unique_count
            ),

            "distribution": (
                distribution
            ),

        }

    return results


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

def analyze_duplicates(df):

    duplicate_rows = int(
        df.duplicated().sum()
    )

    text_columns = (
        identify_text_columns(df)
    )

    text_duplicates = {}

    for column in text_columns:

        try:

            duplicate_count = int(
                df[column]
                .astype(str)
                .duplicated()
                .sum()
            )

            text_duplicates[
                str(column)
            ] = duplicate_count

        except Exception:

            pass

    return {

        "duplicate_rows": (
            duplicate_rows
        ),

        "text_column_duplicates": (
            text_duplicates
        ),

    }


# ============================================================
# SAMPLE RECORDS
# ============================================================

def get_samples(df):

    samples = []

    sample_count = min(
        5,
        len(df),
    )

    for index in range(
        sample_count
    ):

        row = df.iloc[index]

        record = {}

        for column in df.columns:

            value = row[column]

            # Convert NaN to None
            if pd.isna(value):

                value = None

            elif not isinstance(
                value,
                (
                    str,
                    int,
                    float,
                    bool,
                ),
            ):

                value = str(
                    value
                )

            record[
                str(column)
            ] = value

        samples.append(
            record
        )

    return samples


# ============================================================
# DATASET ANALYSIS
# ============================================================

def analyze_dataset(
    file_path,
):

    print(
        "\n" + "=" * 70
    )

    print(
        f"Analyzing:"
    )

    print(
        file_path
    )

    print(
        "=" * 70
    )

    df = load_file(
        file_path
    )

    if df is None:

        return {

            "status": "failed",

            "file": str(
                file_path
            ),

        }

    category = (
        get_category(
            file_path
        )
    )

    print(
        f"Category: "
        f"{category}"
    )

    print(
        f"Rows: "
        f"{len(df):,}"
    )

    print(
        f"Columns: "
        f"{len(df.columns)}"
    )

    print(
        f"Column names: "
        f"{list(df.columns)}"
    )

    # --------------------------------------------------------
    # Text columns
    # --------------------------------------------------------

    text_columns = (
        identify_text_columns(
            df
        )
    )

    print(
        "\nPossible text columns:"
    )

    for column in text_columns:

        print(
            f"  - {column}"
        )

    # --------------------------------------------------------
    # Label candidates
    # --------------------------------------------------------

    label_candidates = (
        identify_label_candidates(
            df
        )
    )

    print(
        "\nPossible label columns:"
    )

    for column in label_candidates:

        print(
            f"  - {column}"
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_total = int(
        df.isna().sum().sum()
    )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    result = {

        "status": "success",

        "category": category,

        "file": str(
            file_path
        ),

        "dataset_name": (
            file_path.parent.name
        ),

        "filename": (
            file_path.name
        ),

        "rows": int(
            len(df)
        ),

        "columns": int(
            len(df.columns)
        ),

        "column_names": [
            str(column)
            for column
            in df.columns
        ],

        "missing_values_total": (
            missing_total
        ),

        "columns_analysis": (
            analyze_columns(df)
        ),

        "possible_text_columns": [
            str(column)
            for column
            in text_columns
        ],

        "text_statistics": (
            analyze_text_columns(
                df,
                text_columns,
            )
        ),

        "possible_label_columns": [
            str(column)
            for column
            in label_candidates
        ],

        "label_distributions": (
            analyze_label_columns(
                df,
                label_candidates,
            )
        ),

        "duplicates": (
            analyze_duplicates(df)
        ),

        "samples": get_samples(
            df
        ),

    }

    return result


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    results
):

    print(
        "\n\n" + "=" * 70
    )

    print(
        "DOWNSTREAM DATASET SUMMARY"
    )

    print(
        "=" * 70
    )

    categories = {

        "depression_detection":
            "DEPRESSION DETECTION",

        "depression_severity":
            "DEPRESSION SEVERITY",

        "dsm5_symptoms":
            "DSM-5 SYMPTOMS",

    }

    for category, title in (
        categories.items()
    ):

        print(
            f"\n{title}"
        )

        print(
            "-" * 70
        )

        category_results = [
            result
            for result in results
            if result.get(
                "category"
            ) == category
        ]

        if not category_results:

            print(
                "No datasets found."
            )

            continue

        for result in (
            category_results
        ):

            if (
                result.get("status")
                != "success"
            ):

                print(
                    f"\nFAILED: "
                    f"{result.get('file')}"
                )

                continue

            print(
                f"\nDataset:"
                f" {result['dataset_name']}"
            )

            print(
                f"Rows:"
                f" {result['rows']:,}"
            )

            print(
                "Columns:"
                f" {', '.join(result['column_names'])}"
            )

            print(
                "Text candidates:"
                f" {result['possible_text_columns']}"
            )

            print(
                "Label candidates:"
                f" {result['possible_label_columns']}"
            )

            print(
                "Duplicate rows:"
                f" {result['duplicates']['duplicate_rows']:,}"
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
        "Downstream Dataset Analysis"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Find files
    # --------------------------------------------------------

    files = (
        find_dataset_files()
    )

    print(
        f"\nDataset files found:"
        f" {len(files)}"
    )

    if not files:

        print(
            "\nNo dataset files found."
        )

        print(
            "Expected location:"
        )

        print(
            "data/downstream/"
        )

        return

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    results = []

    for file_path in files:

        result = (
            analyze_dataset(
                file_path
            )
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print_summary(
        results
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print(
        "\n\n" + "=" * 70
    )

    print(
        "DATASET ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nDetailed report saved to:"
    )

    print(
        REPORT_FILE
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "No datasets were modified."
    )

    print(
        "No labels were changed."
    )

    print(
        "No datasets were merged."
    )

    print(
        "\nNext step:"
    )

    print(
        "Compare schemas, labels, "
        "class balance, duplicates, "
        "and dataset suitability."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()