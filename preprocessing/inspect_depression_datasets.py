import json
import math
import re
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Depression Detection Dataset Inspection
#
# IMPORTANT:
# This script ONLY INSPECTS the datasets.
# It does NOT modify, clean, merge, or delete anything.
# ============================================================


# ============================================================
# DATASET PATHS
# ============================================================

DATASETS = {
    "Jillian_Depression_detection_reddit": {
        "path": "data/downstream/depression_detection/Jillian_Depression_detection_reddit",
    },

    "ShreyaR_DepressionDetection": {
        "path": "data/downstream/depression_detection/ShreyaR_DepressionDetection",
    },

    "thePixel42_depression_detection": {
        "path": "data/downstream/depression_detection/thePixel42_depression_detection",
    },

    "Moriacrafter_test_DepressionDetection_json": {
        "path": "data/downstream/depression_detection/Moriacrafter_test_DepressionDetection_json",
    },
}


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = Path(
    "results/downstream_analysis/depression_detection"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "depression_dataset_inspection.json"
)


# ============================================================
# SETTINGS
# ============================================================

PREVIEW_ROWS = 5
TOP_DUPLICATES = 10
MAX_TEXT_PREVIEW = 500


# ============================================================
# PRINTING
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# SAFE VALUE CONVERSION
# ============================================================

def safe_string(value):

    """
    Convert arbitrary Python/Pandas values into a
    deterministic string representation.

    Handles:
        - strings
        - numbers
        - dictionaries
        - lists
        - tuples
        - sets
        - None
        - NaN
    """

    if value is None:

        return ""

    try:

        if pd.isna(value):

            return ""

    except (TypeError, ValueError):

        pass

    if isinstance(value, dict):

        try:

            return json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        except Exception:

            return str(value)

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):

        try:

            return json.dumps(
                list(value),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        except Exception:

            return str(value)

    return str(value)


# ============================================================
# PREVIEW TEXT
# ============================================================

def normalize_preview_text(value):

    text = safe_string(value)

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    if len(text) > MAX_TEXT_PREVIEW:

        text = (
            text[:MAX_TEXT_PREVIEW]
            + "..."
        )

    return text


# ============================================================
# FIND DATA FILE
# ============================================================

def find_data_file(path):

    path = Path(path)

    if path.is_file():

        return path

    if not path.exists():

        return None

    supported_extensions = {
        ".csv",
        ".json",
        ".jsonl",
        ".parquet",
        ".xlsx",
        ".xls",
    }

    files = []

    for file in path.rglob("*"):

        if (
            file.is_file()
            and file.suffix.lower()
            in supported_extensions
        ):

            files.append(file)

    if not files:

        return None

    preferred_names = [
        "train.csv",
        "test.csv",
        "data.csv",
        "dataset.csv",
        "train.json",
        "test.json",
        "data.json",
        "dataset.json",
        "data.jsonl",
    ]

    for preferred in preferred_names:

        for file in files:

            if file.name.lower() == preferred:

                return file

    return files[0]


# ============================================================
# LOAD DATAFRAME
# ============================================================

def load_dataframe(file_path):

    suffix = file_path.suffix.lower()

    if suffix == ".csv":

        return pd.read_csv(
            file_path,
            low_memory=False,
        )

    if suffix == ".json":

        try:

            return pd.read_json(
                file_path
            )

        except ValueError:

            return pd.read_json(
                file_path,
                lines=True,
            )

    if suffix == ".jsonl":

        return pd.read_json(
            file_path,
            lines=True,
        )

    if suffix == ".parquet":

        return pd.read_parquet(
            file_path
        )

    if suffix in {
        ".xlsx",
        ".xls",
    }:

        return pd.read_excel(
            file_path
        )

    raise ValueError(
        f"Unsupported file format: {suffix}"
    )


# ============================================================
# IDENTIFY TEXT COLUMNS
# ============================================================

def identify_text_columns(df):

    candidates = []

    keywords = [
        "text",
        "input",
        "sentence",
        "comment",
        "content",
        "post",
        "clean_text",
        "body",
    ]

    for column in df.columns:

        column_lower = str(
            column
        ).lower()

        if any(
            keyword in column_lower
            for keyword in keywords
        ):

            candidates.append(
                str(column)
            )

    return candidates


# ============================================================
# IDENTIFY LABEL COLUMNS
# ============================================================

def identify_label_columns(df):

    candidates = []

    keywords = [
        "label",
        "output",
        "target",
        "class",
        "depression",
        "is_depression",
        "category",
    ]

    for column in df.columns:

        column_lower = str(
            column
        ).lower()

        if any(
            keyword in column_lower
            for keyword in keywords
        ):

            candidates.append(
                str(column)
            )

    return candidates


# ============================================================
# DETECT COMPLEX COLUMNS
# ============================================================

def inspect_value_types(df, column):

    type_counts = {}

    sample_complex_values = []

    for value in df[column]:

        if value is None:

            value_type = "NoneType"

        else:

            value_type = type(value).__name__

        type_counts[value_type] = (
            type_counts.get(
                value_type,
                0,
            )
            + 1
        )

        if value_type in {
            "dict",
            "list",
            "tuple",
            "set",
        }:

            if len(
                sample_complex_values
            ) < 3:

                sample_complex_values.append(
                    normalize_preview_text(
                        value
                    )
                )

    return {
        "types": type_counts,
        "complex_value_examples": (
            sample_complex_values
        ),
    }


# ============================================================
# COLUMN STATISTICS
# ============================================================

def analyze_column(df, column):

    series = df[column]

    missing = 0

    for value in series:

        if value is None:

            missing += 1

            continue

        try:

            if pd.isna(value):

                missing += 1

        except (
            TypeError,
            ValueError,
        ):

            pass

    # --------------------------------------------------------
    # Safe unique calculation
    # --------------------------------------------------------

    safe_values = [
        safe_string(value)
        for value in series
    ]

    unique_count = len(
        set(safe_values)
    )

    type_information = (
        inspect_value_types(
            df,
            column,
        )
    )

    return {
        "dtype": str(
            series.dtype
        ),
        "missing": missing,
        "missing_percentage": (
            round(
                missing
                / len(df)
                * 100,
                4,
            )
            if len(df) > 0
            else 0
        ),
        "unique_values_safe": (
            unique_count
        ),
        "value_types": (
            type_information[
                "types"
            ]
        ),
        "complex_value_examples": (
            type_information[
                "complex_value_examples"
            ]
        ),
    }


# ============================================================
# TEXT ANALYSIS
# ============================================================

def analyze_text_column(df, column):

    values = [
        safe_string(value)
        for value in df[column]
    ]

    stripped = [
        value.strip()
        for value in values
    ]

    empty_count = sum(
        1
        for value in stripped
        if value == ""
    )

    unique_count = len(
        set(stripped)
    )

    duplicate_rows = (
        len(stripped)
        - unique_count
    )

    lengths = [
        len(value)
        for value in stripped
    ]

    word_counts = [
        len(value.split())
        for value in stripped
    ]

    result = {
        "column": column,

        "missing": int(
            df[column]
            .isna()
            .sum()
        ),

        "empty_after_strip": (
            empty_count
        ),

        "unique_texts": (
            unique_count
        ),

        "duplicate_text_rows": (
            duplicate_rows
        ),

        "minimum_characters": (
            min(lengths)
            if lengths
            else 0
        ),

        "maximum_characters": (
            max(lengths)
            if lengths
            else 0
        ),

        "average_characters": (
            round(
                sum(lengths)
                / len(lengths),
                2,
            )
            if lengths
            else 0
        ),

        "average_words": (
            round(
                sum(word_counts)
                / len(word_counts),
                2,
            )
            if word_counts
            else 0
        ),
    }

    # --------------------------------------------------------
    # Percentiles
    # --------------------------------------------------------

    if lengths:

        length_series = pd.Series(
            lengths
        )

        word_series = pd.Series(
            word_counts
        )

        result[
            "character_percentiles"
        ] = {

            "p50": round(
                float(
                    length_series.quantile(
                        0.50
                    )
                ),
                2,
            ),

            "p90": round(
                float(
                    length_series.quantile(
                        0.90
                    )
                ),
                2,
            ),

            "p95": round(
                float(
                    length_series.quantile(
                        0.95
                    )
                ),
                2,
            ),

            "p99": round(
                float(
                    length_series.quantile(
                        0.99
                    )
                ),
                2,
            ),
        }

        result[
            "word_percentiles"
        ] = {

            "p50": round(
                float(
                    word_series.quantile(
                        0.50
                    )
                ),
                2,
            ),

            "p90": round(
                float(
                    word_series.quantile(
                        0.90
                    )
                ),
                2,
            ),

            "p95": round(
                float(
                    word_series.quantile(
                        0.95
                    )
                ),
                2,
            ),

            "p99": round(
                float(
                    word_series.quantile(
                        0.99
                    )
                ),
                2,
            ),
        }

    # --------------------------------------------------------
    # Duplicate texts
    # --------------------------------------------------------

    counts = {}

    for text in stripped:

        if not text:

            continue

        counts[text] = (
            counts.get(
                text,
                0,
            )
            + 1
        )

    duplicate_items = [
        (
            text,
            count,
        )
        for text, count
        in counts.items()
        if count > 1
    ]

    duplicate_items.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    duplicate_items = duplicate_items[
        :TOP_DUPLICATES
    ]

    result[
        "top_duplicate_texts"
    ] = [

        {
            "text": normalize_preview_text(
                text
            ),

            "count": int(
                count
            ),
        }

        for text, count
        in duplicate_items
    ]

    return result


# ============================================================
# LABEL ANALYSIS
# ============================================================

def analyze_label_column(df, column):

    values = [
        safe_string(value)
        for value in df[column]
    ]

    counts = {}

    for value in values:

        if value == "":

            value = "<MISSING>"

        counts[value] = (
            counts.get(
                value,
                0,
            )
            + 1
        )

    sorted_counts = sorted(
        counts.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    distribution = []

    for value, count in sorted_counts:

        distribution.append(
            {
                "value": value,
                "count": int(count),
                "percentage": round(
                    count
                    / len(df)
                    * 100,
                    4,
                )
                if len(df) > 0
                else 0,
            }
        )

    return {
        "column": column,

        "unique_values": len(
            counts
        ),

        "distribution": distribution,
    }


# ============================================================
# SAMPLE RECORDS
# ============================================================

def get_sample_records(df):

    records = []

    sample = df.head(
        PREVIEW_ROWS
    )

    for _, row in sample.iterrows():

        record = {}

        for column in df.columns:

            record[
                str(column)
            ] = normalize_preview_text(
                row[column]
            )

        records.append(
            record
        )

    return records


# ============================================================
# DATASET INSPECTION
# ============================================================

def inspect_dataset(
    dataset_name,
    dataset_config,
):

    print_section(
        f"DATASET: {dataset_name}"
    )

    configured_path = Path(
        dataset_config["path"]
    )

    print(
        f"Configured path : "
        f"{configured_path}"
    )

    file_path = find_data_file(
        configured_path
    )

    if file_path is None:

        print(
            "\nSTATUS: DATASET FILE NOT FOUND"
        )

        return {
            "status": "not_found",
            "configured_path": str(
                configured_path
            ),
        }

    print(
        f"Detected file  : "
        f"{file_path}"
    )

    try:

        df = load_dataframe(
            file_path
        )

    except Exception as exc:

        print(
            "\nERROR while loading dataset:"
        )

        print(exc)

        return {
            "status": "load_error",
            "configured_path": str(
                configured_path
            ),
            "file": str(file_path),
            "error": str(exc),
        }

    print(
        f"\nRecords: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print(
        "\nColumn names:"
    )

    for column in df.columns:

        print(
            f"  - {column}"
        )

    # --------------------------------------------------------
    # Candidates
    # --------------------------------------------------------

    text_candidates = (
        identify_text_columns(df)
    )

    label_candidates = (
        identify_label_columns(df)
    )

    print(
        "\nPossible text columns:"
    )

    if text_candidates:

        for column in text_candidates:

            print(
                f"  ✓ {column}"
            )

    else:

        print(
            "  None detected automatically"
        )

    print(
        "\nPossible label columns:"
    )

    if label_candidates:

        for column in label_candidates:

            print(
                f"  ✓ {column}"
            )

    else:

        print(
            "  None detected automatically"
        )

    # --------------------------------------------------------
    # Column statistics
    # --------------------------------------------------------

    print(
        "\nColumn statistics:"
    )

    column_statistics = {}

    for column in df.columns:

        statistics = analyze_column(
            df,
            column,
        )

        column_statistics[
            str(column)
        ] = statistics

        print(
            f"  {column}: "
            f"dtype={statistics['dtype']}, "
            f"missing={statistics['missing']:,}, "
            f"unique={statistics['unique_values_safe']:,}"
        )

        if (
            len(
                statistics[
                    "value_types"
                ]
            )
            > 1
        ):

            print(
                "      types="
                f"{statistics['value_types']}"
            )

    # --------------------------------------------------------
    # Text analysis
    # --------------------------------------------------------

    text_analysis = {}

    for column in text_candidates:

        print_section(
            f"TEXT ANALYSIS: "
            f"{dataset_name} / {column}"
        )

        analysis = analyze_text_column(
            df,
            column,
        )

        text_analysis[
            column
        ] = analysis

        print(
            f"Missing text        : "
            f"{analysis['missing']:,}"
        )

        print(
            f"Empty text          : "
            f"{analysis['empty_after_strip']:,}"
        )

        print(
            f"Unique texts        : "
            f"{analysis['unique_texts']:,}"
        )

        print(
            f"Duplicate text rows : "
            f"{analysis['duplicate_text_rows']:,}"
        )

        print(
            f"Average characters  : "
            f"{analysis['average_characters']}"
        )

        print(
            f"Average words       : "
            f"{analysis['average_words']}"
        )

        print(
            f"Maximum characters  : "
            f"{analysis['maximum_characters']}"
        )

        if analysis.get(
            "character_percentiles"
        ):

            print(
                "\nCharacter percentiles:"
            )

            for key, value in (
                analysis[
                    "character_percentiles"
                ].items()
            ):

                print(
                    f"  {key}: {value}"
                )

        if analysis.get(
            "word_percentiles"
        ):

            print(
                "\nWord percentiles:"
            )

            for key, value in (
                analysis[
                    "word_percentiles"
                ].items()
            ):

                print(
                    f"  {key}: {value}"
                )

        if analysis[
            "top_duplicate_texts"
        ]:

            print(
                "\nTop duplicate texts:"
            )

            for duplicate in analysis[
                "top_duplicate_texts"
            ]:

                print(
                    f"  Count: "
                    f"{duplicate['count']}"
                )

                print(
                    f"  Text: "
                    f"{duplicate['text']}"
                )

    # --------------------------------------------------------
    # Label analysis
    # --------------------------------------------------------

    label_analysis = {}

    for column in label_candidates:

        print_section(
            f"LABEL ANALYSIS: "
            f"{dataset_name} / {column}"
        )

        analysis = analyze_label_column(
            df,
            column,
        )

        label_analysis[
            column
        ] = analysis

        print(
            f"Unique labels: "
            f"{analysis['unique_values']}"
        )

        print(
            "\nLabel distribution:"
        )

        for item in analysis[
            "distribution"
        ]:

            print(
                f"  {item['value']}"
                f" : {item['count']:,}"
                f" ({item['percentage']:.2f}%)"
            )

    # --------------------------------------------------------
    # Samples
    # --------------------------------------------------------

    print_section(
        f"SAMPLE RECORDS: "
        f"{dataset_name}"
    )

    samples = get_sample_records(
        df
    )

    for index, record in enumerate(
        samples,
        start=1,
    ):

        print(
            f"\nSample {index}:"
        )

        for key, value in record.items():

            print(
                f"  {key}: {value}"
            )

    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    return {
        "status": "success",

        "configured_path": str(
            configured_path
        ),

        "file": str(
            file_path
        ),

        "records": int(
            len(df)
        ),

        "columns": [
            str(column)
            for column in df.columns
        ],

        "text_column_candidates": (
            text_candidates
        ),

        "label_column_candidates": (
            label_candidates
        ),

        "column_statistics": (
            column_statistics
        ),

        "text_analysis": (
            text_analysis
        ),

        "label_analysis": (
            label_analysis
        ),

        "sample_records": samples,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("Depression Detection Dataset Inspection")
    print("=" * 70)

    print(
        "\nIMPORTANT:"
    )

    print(
        "This script performs inspection only."
    )

    print(
        "No source dataset will be modified."
    )

    results = {}

    total_records = 0

    # --------------------------------------------------------
    # Inspect datasets
    # --------------------------------------------------------

    for dataset_name, dataset_config in (
        DATASETS.items()
    ):

        result = inspect_dataset(
            dataset_name,
            dataset_config,
        )

        results[
            dataset_name
        ] = result

        if (
            result.get("status")
            == "success"
        ):

            total_records += result.get(
                "records",
                0,
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_section(
        "INSPECTION SUMMARY"
    )

    for dataset_name, result in (
        results.items()
    ):

        if (
            result.get("status")
            == "success"
        ):

            print(
                f"{dataset_name}: "
                f"{result['records']:,} records"
            )

        else:

            print(
                f"{dataset_name}: "
                f"{result.get('status')}"
            )

    print(
        f"\nTotal records across "
        f"loaded datasets: "
        f"{total_records:,}"
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {

        "project":
            "MindAdapt-XAI",

        "analysis":
            "Depression Detection Dataset Inspection",

        "source_datasets":
            results,

        "total_records_across_loaded_datasets":
            total_records,
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(
        "\n" + "=" * 70
    )

    print(
        "INSPECTION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nInspection report saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        "\nNo source dataset was modified."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()