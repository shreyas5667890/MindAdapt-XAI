import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Final Depression Detection Dataset Validation
#
# IMPORTANT:
# This script ONLY validates the processed datasets.
# It does NOT modify any dataset.
# ============================================================


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "data/downstream/depression_detection/processed"
)

TRAIN_FILE = (
    BASE_DIR /
    "depression_detection_train.csv"
)

VALIDATION_FILE = (
    BASE_DIR /
    "depression_detection_validation.csv"
)

TEST_FILE = (
    BASE_DIR /
    "depression_detection_test.csv"
)

COMBINED_FILE = (
    BASE_DIR /
    "depression_detection_all.csv"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_detection"
)

REPORT_FILE = (
    RESULTS_DIR /
    "depression_detection_final_validation.json"
)


# ============================================================
# EXPECTED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "text",
    "label",
    "source_dataset",
    "source_file",
]


# ============================================================
# LABEL MAPPING
# ============================================================

LABEL_MAPPING = {
    0: "Non-depressed",
    1: "Depressed",
}


# ============================================================
# PRINTING
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset_file(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    return pd.read_csv(
        path,
        low_memory=False,
    )


# ============================================================
# BASIC VALIDATION
# ============================================================

def validate_basic(
    df,
    dataset_name,
):

    print_section(
        f"{dataset_name.upper()} BASIC VALIDATION"
    )

    results = {}

    # --------------------------------------------------------
    # Number of records
    # --------------------------------------------------------

    print(
        f"Records: {len(df):,}"
    )

    results[
        "records"
    ] = int(len(df))

    # --------------------------------------------------------
    # Columns
    # --------------------------------------------------------

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    extra_columns = [
        column
        for column in df.columns
        if column not in REQUIRED_COLUMNS
    ]

    print(
        "\nRequired columns:"
    )

    for column in REQUIRED_COLUMNS:

        if column in df.columns:

            print(
                f"  ✓ {column}"
            )

        else:

            print(
                f"  ✗ {column}"
            )

    results[
        "missing_required_columns"
    ] = missing_columns

    results[
        "extra_columns"
    ] = extra_columns

    results[
        "columns_valid"
    ] = len(missing_columns) == 0

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print(
        "\nMissing value check:"
    )

    missing_values = {}

    for column in REQUIRED_COLUMNS:

        if column in df.columns:

            count = int(
                df[column]
                .isna()
                .sum()
            )

            missing_values[
                column
            ] = count

            print(
                f"{column:<20}"
                f" {count:,}"
            )

    total_missing = sum(
        missing_values.values()
    )

    print(
        f"\nTotal missing values:"
        f" {total_missing:,}"
    )

    results[
        "missing_values"
    ] = missing_values

    results[
        "no_missing_values"
    ] = total_missing == 0

    return results


# ============================================================
# TEXT VALIDATION
# ============================================================

def validate_text(
    df,
    dataset_name,
):

    print_section(
        f"{dataset_name.upper()} TEXT VALIDATION"
    )

    results = {}

    # --------------------------------------------------------
    # Empty text
    # --------------------------------------------------------

    empty_text = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    empty_count = int(
        empty_text.sum()
    )

    print(
        f"Empty text records:"
        f" {empty_count:,}"
    )

    results[
        "empty_text_records"
    ] = empty_count

    # --------------------------------------------------------
    # Unique texts
    # --------------------------------------------------------

    unique_texts = int(
        df["text"]
        .astype(str)
        .nunique()
    )

    duplicate_text_rows = (
        len(df)
        - unique_texts
    )

    print(
        f"Unique texts:"
        f" {unique_texts:,}"
    )

    print(
        f"Duplicate text rows:"
        f" {duplicate_text_rows:,}"
    )

    results[
        "unique_texts"
    ] = unique_texts

    results[
        "duplicate_text_rows"
    ] = duplicate_text_rows

    # --------------------------------------------------------
    # Text length
    # --------------------------------------------------------

    text_lengths = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    word_lengths = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    print(
        "\nText statistics:"
    )

    print(
        f"Average characters:"
        f" {text_lengths.mean():.2f}"
    )

    print(
        f"Median characters:"
        f" {text_lengths.median():.2f}"
    )

    print(
        f"Maximum characters:"
        f" {text_lengths.max():,}"
    )

    print(
        f"95th percentile:"
        f" {text_lengths.quantile(.95):.2f}"
    )

    print(
        f"Average words:"
        f" {word_lengths.mean():.2f}"
    )

    print(
        f"Median words:"
        f" {word_lengths.median():.2f}"
    )

    print(
        f"Maximum words:"
        f" {word_lengths.max():,}"
    )

    print(
        f"95th percentile words:"
        f" {word_lengths.quantile(.95):.2f}"
    )

    results[
        "text_statistics"
    ] = {
        "average_characters":
            float(
                text_lengths.mean()
            ),

        "median_characters":
            float(
                text_lengths.median()
            ),

        "maximum_characters":
            int(
                text_lengths.max()
            ),

        "p95_characters":
            float(
                text_lengths.quantile(
                    0.95
                )
            ),

        "average_words":
            float(
                word_lengths.mean()
            ),

        "median_words":
            float(
                word_lengths.median()
            ),

        "maximum_words":
            int(
                word_lengths.max()
            ),

        "p95_words":
            float(
                word_lengths.quantile(
                    0.95
                )
            ),
    }

    results[
        "text_valid"
    ] = empty_count == 0

    return results


# ============================================================
# LABEL VALIDATION
# ============================================================

def validate_labels(
    df,
    dataset_name,
):

    print_section(
        f"{dataset_name.upper()} LABEL VALIDATION"
    )

    results = {}

    # --------------------------------------------------------
    # Convert safely
    # --------------------------------------------------------

    numeric_labels = pd.to_numeric(
        df["label"],
        errors="coerce",
    )

    invalid_mask = (
        numeric_labels.isna()
        |
        ~numeric_labels.isin(
            [0, 1]
        )
    )

    invalid_count = int(
        invalid_mask.sum()
    )

    print(
        f"Invalid labels:"
        f" {invalid_count:,}"
    )

    results[
        "invalid_labels"
    ] = invalid_count

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print(
        "\nLabel distribution:"
    )

    distribution = {}

    for label in [
        0,
        1,
    ]:

        count = int(
            (
                numeric_labels
                == label
            ).sum()
        )

        percentage = (
            count
            / len(df)
            * 100
            if len(df) > 0
            else 0
        )

        name = LABEL_MAPPING[
            label
        ]

        print(
            f"{name:<20}"
            f" {count:>10,}"
            f" ({percentage:>6.2f}%)"
        )

        distribution[
            str(label)
        ] = {
            "name": name,
            "count": count,
            "percentage": round(
                percentage,
                4,
            ),
        }

    results[
        "distribution"
    ] = distribution

    results[
        "labels_valid"
    ] = invalid_count == 0

    return results


# ============================================================
# SOURCE DISTRIBUTION
# ============================================================

def validate_sources(df):

    print_section(
        "SOURCE DATASET DISTRIBUTION"
    )

    distribution = {}

    counts = (
        df["source_dataset"]
        .value_counts()
    )

    for source, count in (
        counts.items()
    ):

        percentage = (
            count
            / len(df)
            * 100
        )

        print(
            f"{source:<45}"
            f" {count:>10,}"
            f" ({percentage:>6.2f}%)"
        )

        distribution[
            str(source)
        ] = {
            "count": int(count),
            "percentage": round(
                percentage,
                4,
            ),
        }

    return distribution


# ============================================================
# DUPLICATE CHECK
# ============================================================

def validate_duplicates(
    df,
    dataset_name,
):

    print_section(
        f"{dataset_name.upper()} DUPLICATE CHECK"
    )

    # --------------------------------------------------------
    # Exact duplicate rows
    # --------------------------------------------------------

    duplicate_rows = int(
        df.duplicated()
        .sum()
    )

    # --------------------------------------------------------
    # Duplicate texts
    # --------------------------------------------------------

    duplicate_texts = int(
        df["text"]
        .duplicated()
        .sum()
    )

    print(
        f"Exact duplicate rows:"
        f" {duplicate_rows:,}"
    )

    print(
        f"Duplicate text records:"
        f" {duplicate_texts:,}"
    )

    return {
        "duplicate_rows":
            duplicate_rows,

        "duplicate_texts":
            duplicate_texts,

        "passed":
            duplicate_rows == 0
            and duplicate_texts == 0,
    }


# ============================================================
# SPLIT LEAKAGE
# ============================================================

def validate_split_leakage(
    train_df,
    validation_df,
    test_df,
):

    print_section(
        "TRAIN / VALIDATION / TEST LEAKAGE CHECK"
    )

    train_texts = set(
        train_df["text"]
        .astype(str)
    )

    validation_texts = set(
        validation_df["text"]
        .astype(str)
    )

    test_texts = set(
        test_df["text"]
        .astype(str)
    )

    train_validation = len(
        train_texts
        & validation_texts
    )

    train_test = len(
        train_texts
        & test_texts
    )

    validation_test = len(
        validation_texts
        & test_texts
    )

    print(
        f"Train/Validation overlap:"
        f" {train_validation}"
    )

    print(
        f"Train/Test overlap:"
        f" {train_test}"
    )

    print(
        f"Validation/Test overlap:"
        f" {validation_test}"
    )

    passed = (
        train_validation == 0
        and train_test == 0
        and validation_test == 0
    )

    print(
        f"\nLeakage check:"
        f" {'PASS' if passed else 'FAIL'}"
    )

    return {
        "train_validation_overlap":
            train_validation,

        "train_test_overlap":
            train_test,

        "validation_test_overlap":
            validation_test,

        "passed":
            passed,
    }


# ============================================================
# SPLIT DISTRIBUTION
# ============================================================

def validate_split_distribution(
    train_df,
    validation_df,
    test_df,
):

    print_section(
        "SPLIT DISTRIBUTION"
    )

    result = {}

    for name, df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        print(
            f"\n{name.upper()}"
        )

        counts = (
            df["label"]
            .value_counts()
            .sort_index()
        )

        result[name] = {
            "records":
                int(len(df)),
        }

        for label in [
            0,
            1,
        ]:

            count = int(
                counts.get(
                    label,
                    0,
                )
            )

            percentage = (
                count
                / len(df)
                * 100
                if len(df) > 0
                else 0
            )

            print(
                f"  "
                f"{LABEL_MAPPING[label]:<18}"
                f" {count:>10,}"
                f" ({percentage:>6.2f}%)"
            )

            result[name][
                str(label)
            ] = {
                "count": count,
                "percentage":
                    round(
                        percentage,
                        4,
                    ),
            }

    return result


# ============================================================
# CLASS BALANCE
# ============================================================

def calculate_balance(
    df,
    name,
):

    counts = (
        df["label"]
        .value_counts()
    )

    negative = int(
        counts.get(
            0,
            0,
        )
    )

    positive = int(
        counts.get(
            1,
            0,
        )
    )

    if positive > 0:

        ratio = (
            negative
            / positive
        )

    else:

        ratio = None

    print(
        f"{name:<15}"
        f" negative/positive ratio:"
        f" {ratio:.4f}"
        if ratio is not None
        else
        f"{name:<15}"
        f" negative/positive ratio:"
        f" unavailable"
    )

    return {
        "negative":
            negative,

        "positive":
            positive,

        "negative_positive_ratio":
            ratio,
    }


# ============================================================
# SAMPLE DATA
# ============================================================

def print_samples(
    df,
    name,
):

    print_section(
        f"{name.upper()} SAMPLE RECORDS"
    )

    samples = df.head(5)

    for index, row in (
        samples.iterrows()
    ):

        text = str(
            row["text"]
        )

        if len(text) > 250:

            text = (
                text[:250]
                + "..."
            )

        label = int(
            row["label"]
        )

        print(
            f"\nSample {index + 1}"
        )

        print(
            f"Label : "
            f"{label} "
            f"({LABEL_MAPPING[label]})"
        )

        print(
            f"Source: "
            f"{row['source_dataset']}"
        )

        print(
            f"Text  : "
            f"{text}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("Final Depression Detection Dataset Validation")
    print("=" * 70)

    print(
        "\nLoading processed datasets..."
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    train_df = load_dataset_file(
        TRAIN_FILE
    )

    validation_df = load_dataset_file(
        VALIDATION_FILE
    )

    test_df = load_dataset_file(
        TEST_FILE
    )

    combined_df = load_dataset_file(
        COMBINED_FILE
    )

    print(
        f"\nTraining records   : "
        f"{len(train_df):,}"
    )

    print(
        f"Validation records : "
        f"{len(validation_df):,}"
    )

    print(
        f"Test records       : "
        f"{len(test_df):,}"
    )

    print(
        f"Combined records   : "
        f"{len(combined_df):,}"
    )

    # --------------------------------------------------------
    # Validate individual splits
    # --------------------------------------------------------

    validation_results = {}

    for name, df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        basic = validate_basic(
            df,
            name,
        )

        text = validate_text(
            df,
            name,
        )

        labels = validate_labels(
            df,
            name,
        )

        duplicates = validate_duplicates(
            df,
            name,
        )

        validation_results[
            name
        ] = {
            "basic": basic,
            "text": text,
            "labels": labels,
            "duplicates": duplicates,
        }

    # --------------------------------------------------------
    # Source analysis
    # --------------------------------------------------------

    source_distribution = (
        validate_sources(
            combined_df
        )
    )

    # --------------------------------------------------------
    # Split distribution
    # --------------------------------------------------------

    split_distribution = (
        validate_split_distribution(
            train_df,
            validation_df,
            test_df,
        )
    )

    # --------------------------------------------------------
    # Class balance
    # --------------------------------------------------------

    print_section(
        "CLASS BALANCE ANALYSIS"
    )

    class_balance = {}

    class_balance[
        "train"
    ] = calculate_balance(
        train_df,
        "Train",
    )

    class_balance[
        "validation"
    ] = calculate_balance(
        validation_df,
        "Validation",
    )

    class_balance[
        "test"
    ] = calculate_balance(
        test_df,
        "Test",
    )

    # --------------------------------------------------------
    # Leakage
    # --------------------------------------------------------

    leakage = (
        validate_split_leakage(
            train_df,
            validation_df,
            test_df,
        )
    )

    # --------------------------------------------------------
    # Samples
    # --------------------------------------------------------

    print_samples(
        train_df,
        "Training",
    )

    print_samples(
        validation_df,
        "Validation",
    )

    print_samples(
        test_df,
        "Test",
    )

    # --------------------------------------------------------
    # Overall integrity
    # --------------------------------------------------------

    print_section(
        "FINAL DATASET INTEGRITY"
    )

    all_columns_valid = all(
        result[
            "basic"
        ][
            "columns_valid"
        ]
        for result
        in validation_results.values()
    )

    no_missing_values = all(
        result[
            "basic"
        ][
            "no_missing_values"
        ]
        for result
        in validation_results.values()
    )

    text_valid = all(
        result[
            "text"
        ][
            "text_valid"
        ]
        for result
        in validation_results.values()
    )

    labels_valid = all(
        result[
            "labels"
        ][
            "labels_valid"
        ]
        for result
        in validation_results.values()
    )

    no_duplicates = all(
        result[
            "duplicates"
        ][
            "passed"
        ]
        for result
        in validation_results.values()
    )

    integrity_pass = (
        all_columns_valid
        and no_missing_values
        and text_valid
        and labels_valid
        and no_duplicates
        and leakage["passed"]
    )

    print(
        f"columns_valid"
        f"{'PASS':>30}"
        if all_columns_valid
        else
        f"columns_valid"
        f"{'FAIL':>30}"
    )

    print(
        f"no_missing_values"
        f"{'PASS':>27}"
        if no_missing_values
        else
        f"no_missing_values"
        f"{'FAIL':>27}"
    )

    print(
        f"text_valid"
        f"{'PASS':>34}"
        if text_valid
        else
        f"text_valid"
        f"{'FAIL':>34}"
    )

    print(
        f"labels_are_binary"
        f"{'PASS':>27}"
        if labels_valid
        else
        f"labels_are_binary"
        f"{'FAIL':>27}"
    )

    print(
        f"no_duplicate_texts"
        f"{'PASS':>25}"
        if no_duplicates
        else
        f"no_duplicate_texts"
        f"{'FAIL':>25}"
    )

    print(
        f"split_leakage_check"
        f"{'PASS':>24}"
        if leakage["passed"]
        else
        f"split_leakage_check"
        f"{'FAIL':>24}"
    )

    print(
        "\nOverall dataset integrity:"
        f" {'PASS' if integrity_pass else 'FAIL'}"
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {

        "project":
            "MindAdapt-XAI",

        "task":
            "Depression Detection",

        "label_mapping":
            {
                "0":
                    "Non-depressed",
                "1":
                    "Depressed",
            },

        "dataset_sizes": {
            "combined":
                int(
                    len(combined_df)
                ),
            "train":
                int(
                    len(train_df)
                ),
            "validation":
                int(
                    len(validation_df)
                ),
            "test":
                int(
                    len(test_df)
                ),
        },

        "validation_results":
            validation_results,

        "source_distribution":
            source_distribution,

        "split_distribution":
            split_distribution,

        "class_balance":
            class_balance,

        "leakage":
            leakage,

        "overall_integrity":
            integrity_pass,
    }

    with open(
        REPORT_FILE,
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

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "DEPRESSION DETECTION VALIDATION COMPLETE"
    )
    print("=" * 70)

    print(
        "\nDataset:"
    )

    print(
        f"  Total examples : "
        f"{len(combined_df):,}"
    )

    print(
        f"  Training       : "
        f"{len(train_df):,}"
    )

    print(
        f"  Validation     : "
        f"{len(validation_df):,}"
    )

    print(
        f"  Test           : "
        f"{len(test_df):,}"
    )

    print(
        "\nValidation report:"
    )

    print(
        REPORT_FILE
    )

    print(
        "\nSource datasets were not modified."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()