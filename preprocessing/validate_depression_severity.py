import json
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Final Depression Severity Dataset Validation
#
# Inspection only.
# No source or processed dataset will be modified.
# ============================================================


PROCESSED_DIR = Path(
    "data/downstream/depression_severity/processed"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_severity"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


TRAIN_FILE = (
    PROCESSED_DIR
    / "depression_severity_train.csv"
)

VALIDATION_FILE = (
    PROCESSED_DIR
    / "depression_severity_validation.csv"
)

TEST_FILE = (
    PROCESSED_DIR
    / "depression_severity_test.csv"
)

ALL_FILE = (
    PROCESSED_DIR
    / "depression_severity_all.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

REQUIRED_COLUMNS = [
    "text",
    "severity",
    "severity_id",
]

EXPECTED_LABELS = {
    "minimum": 0,
    "mild": 1,
    "moderate": 2,
    "severe": 3,
}


# ============================================================
# HELPERS
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def normalize_text(text):

    if pd.isna(text):
        return ""

    return " ".join(
        str(text).strip().split()
    ).lower()


def load_dataset(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    return pd.read_csv(
        path
    )


def validate_columns(
    df,
    dataset_name,
):

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        print(
            f"{dataset_name}: FAIL"
        )

        print(
            f"Missing columns: {missing}"
        )

        return False

    print(
        f"{dataset_name}: PASS"
    )

    return True


def class_distribution(df):

    result = {}

    total = len(df)

    for label, label_id in EXPECTED_LABELS.items():

        count = int(
            (
                df["severity"]
                == label
            ).sum()
        )

        result[label] = {
            "id": label_id,
            "count": count,
            "percentage": (
                round(
                    count / total * 100,
                    4,
                )
                if total > 0
                else 0
            ),
        }

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Final Depression Severity Dataset Validation"
    )
    print("=" * 70)

    print(
        "\nLoading processed datasets..."
    )

    all_df = load_dataset(
        ALL_FILE
    )

    train_df = load_dataset(
        TRAIN_FILE
    )

    validation_df = load_dataset(
        VALIDATION_FILE
    )

    test_df = load_dataset(
        TEST_FILE
    )

    print(
        f"\nAll records        : {len(all_df):,}"
    )

    print(
        f"Training records   : {len(train_df):,}"
    )

    print(
        f"Validation records : {len(validation_df):,}"
    )

    print(
        f"Test records       : {len(test_df):,}"
    )

    # ========================================================
    # COLUMN VALIDATION
    # ========================================================

    print_section(
        "COLUMN VALIDATION"
    )

    column_results = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        column_results[name] = (
            validate_columns(
                df,
                name,
            )
        )

    # ========================================================
    # MISSING VALUE CHECK
    # ========================================================

    print_section(
        "MISSING VALUE CHECK"
    )

    missing_results = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        missing = (
            df[
                REQUIRED_COLUMNS
            ]
            .isnull()
            .sum()
        )

        total_missing = int(
            missing.sum()
        )

        missing_results[name] = {
            column: int(
                value
            )
            for column, value
            in missing.items()
        }

        print(
            f"\n{name}:"
        )

        for column, value in missing.items():

            print(
                f"  {column:<15}: "
                f"{int(value)}"
            )

        print(
            f"  Total missing: "
            f"{total_missing}"
        )

    # ========================================================
    # EMPTY TEXT CHECK
    # ========================================================

    print_section(
        "EMPTY TEXT CHECK"
    )

    empty_results = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        normalized = (
            df["text"]
            .apply(
                normalize_text
            )
        )

        empty_count = int(
            (
                normalized.str.len()
                == 0
            ).sum()
        )

        empty_results[name] = (
            empty_count
        )

        print(
            f"{name:<12}: "
            f"{empty_count} empty texts"
        )

    # ========================================================
    # DUPLICATE TEXT CHECK
    # ========================================================

    print_section(
        "DUPLICATE TEXT CHECK"
    )

    duplicate_results = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        normalized = (
            df["text"]
            .apply(
                normalize_text
            )
        )

        unique_count = (
            normalized.nunique()
        )

        duplicate_count = (
            len(df)
            - unique_count
        )

        duplicate_results[name] = {
            "unique_texts": int(
                unique_count
            ),
            "duplicate_records": int(
                duplicate_count
            ),
        }

        print(
            f"\n{name}:"
        )

        print(
            f"  Records       : "
            f"{len(df):,}"
        )

        print(
            f"  Unique texts  : "
            f"{unique_count:,}"
        )

        print(
            f"  Duplicate rows: "
            f"{duplicate_count:,}"
        )

    # ========================================================
    # LABEL VALIDATION
    # ========================================================

    print_section(
        "LABEL VALUE VALIDATION"
    )

    label_results = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        invalid_severity = (
            ~df["severity"]
            .isin(
                EXPECTED_LABELS.keys()
            )
        )

        invalid_ids = (
            ~df["severity_id"]
            .isin(
                EXPECTED_LABELS.values()
            )
        )

        # Check mapping consistency.
        mapping_invalid = (
            df.apply(
                lambda row:
                EXPECTED_LABELS.get(
                    row["severity"]
                )
                != row["severity_id"],
                axis=1,
            )
        )

        result = {
            "invalid_severity": int(
                invalid_severity.sum()
            ),
            "invalid_ids": int(
                invalid_ids.sum()
            ),
            "mapping_errors": int(
                mapping_invalid.sum()
            ),
        }

        label_results[name] = result

        print(
            f"\n{name}:"
        )

        print(
            f"  Invalid severity labels: "
            f"{result['invalid_severity']}"
        )

        print(
            f"  Invalid severity IDs   : "
            f"{result['invalid_ids']}"
        )

        print(
            f"  Mapping errors         : "
            f"{result['mapping_errors']}"
        )

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    print_section(
        "FINAL CLASS DISTRIBUTION"
    )

    distributions = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        distribution = class_distribution(
            df
        )

        distributions[name] = (
            distribution
        )

        print(
            f"\n{name}:"
        )

        for label, values in distribution.items():

            print(
                f"  {label:<12}"
                f" {values['count']:>7,}"
                f" ({values['percentage']:>6.2f}%)"
            )

    # ========================================================
    # TEXT LENGTH ANALYSIS
    # ========================================================

    print_section(
        "TEXT LENGTH ANALYSIS"
    )

    text_statistics = {}

    for name, df in [
        ("All", all_df),
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:

        text_lengths = (
            df["text"]
            .astype(str)
            .str.len()
        )

        word_lengths = (
            df["text"]
            .astype(str)
            .str.split()
            .str.len()
        )

        stats = {
            "average_characters": round(
                float(
                    text_lengths.mean()
                ),
                2,
            ),
            "median_characters": round(
                float(
                    text_lengths.median()
                ),
                2,
            ),
            "p95_characters": round(
                float(
                    text_lengths.quantile(
                        0.95
                    )
                ),
                2,
            ),
            "average_words": round(
                float(
                    word_lengths.mean()
                ),
                2,
            ),
            "median_words": round(
                float(
                    word_lengths.median()
                ),
                2,
            ),
            "p95_words": round(
                float(
                    word_lengths.quantile(
                        0.95
                    )
                ),
                2,
            ),
        }

        text_statistics[name] = (
            stats
        )

        print(
            f"\n{name}:"
        )

        print(
            f"  Average characters : "
            f"{stats['average_characters']}"
        )

        print(
            f"  Median characters  : "
            f"{stats['median_characters']}"
        )

        print(
            f"  95th percentile    : "
            f"{stats['p95_characters']}"
        )

        print(
            f"  Average words      : "
            f"{stats['average_words']}"
        )

        print(
            f"  Median words       : "
            f"{stats['median_words']}"
        )

        print(
            f"  95th percentile    : "
            f"{stats['p95_words']}"
        )

    # ========================================================
    # CROSS-SPLIT LEAKAGE CHECK
    # ========================================================

    print_section(
        "CROSS-SPLIT DATA LEAKAGE CHECK"
    )

    train_texts = set(
        train_df["text"]
        .apply(
            normalize_text
        )
    )

    validation_texts = set(
        validation_df["text"]
        .apply(
            normalize_text
        )
    )

    test_texts = set(
        test_df["text"]
        .apply(
            normalize_text
        )
    )

    train_validation_overlap = (
        train_texts
        & validation_texts
    )

    train_test_overlap = (
        train_texts
        & test_texts
    )

    validation_test_overlap = (
        validation_texts
        & test_texts
    )

    leakage_results = {
        "train_validation": int(
            len(
                train_validation_overlap
            )
        ),
        "train_test": int(
            len(
                train_test_overlap
            )
        ),
        "validation_test": int(
            len(
                validation_test_overlap
            )
        ),
    }

    print(
        f"Train/Validation overlap: "
        f"{leakage_results['train_validation']}"
    )

    print(
        f"Train/Test overlap: "
        f"{leakage_results['train_test']}"
    )

    print(
        f"Validation/Test overlap: "
        f"{leakage_results['validation_test']}"
    )

    leakage_pass = all(
        value == 0
        for value
        in leakage_results.values()
    )

    if leakage_pass:

        print(
            "\nLeakage check: PASS"
        )

    else:

        print(
            "\nLeakage check: FAIL"
        )

    # ========================================================
    # SOURCE DISTRIBUTION
    # ========================================================

    print_section(
        "SOURCE DATASET DISTRIBUTION"
    )

    source_results = {}

    if "source_dataset" in all_df.columns:

        source_counts = (
            all_df[
                "source_dataset"
            ]
            .value_counts(
                dropna=False
            )
        )

        for source, count in (
            source_counts.items()
        ):

            print(
                f"{str(source):<20}"
                f" {int(count):>8,}"
            )

            source_results[
                str(source)
            ] = int(count)

    else:

        print(
            "source_dataset column "
            "not present."
        )

    # ========================================================
    # SPLIT SIZE CHECK
    # ========================================================

    print_section(
        "SPLIT SIZE VALIDATION"
    )

    total_split_records = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    split_size_pass = (
        total_split_records
        == len(all_df)
    )

    print(
        f"All dataset records : "
        f"{len(all_df):,}"
    )

    print(
        f"Combined split records: "
        f"{total_split_records:,}"
    )

    if split_size_pass:

        print(
            "Split size check: PASS"
        )

    else:

        print(
            "Split size check: FAIL"
        )

    # ========================================================
    # FINAL INTEGRITY
    # ========================================================

    print_section(
        "FINAL DATASET INTEGRITY"
    )

    columns_pass = all(
        column_results.values()
    )

    missing_pass = all(
        sum(
            values.values()
        ) == 0
        for values
        in missing_results.values()
    )

    empty_pass = all(
        value == 0
        for value
        in empty_results.values()
    )

    duplicate_pass = all(
        value[
            "duplicate_records"
        ] == 0
        for value
        in duplicate_results.values()
    )

    labels_pass = all(
        all(
            value == 0
            for value
            in result.values()
        )
        for result
        in label_results.values()
    )

    overall_pass = all(
        [
            columns_pass,
            missing_pass,
            empty_pass,
            duplicate_pass,
            labels_pass,
            leakage_pass,
            split_size_pass,
            len(all_df) > 0,
        ]
    )

    checks = {
        "columns_valid": columns_pass,
        "no_missing_required_values": (
            missing_pass
        ),
        "no_empty_text": empty_pass,
        "no_duplicate_texts": (
            duplicate_pass
        ),
        "labels_valid": labels_pass,
        "leakage_check": leakage_pass,
        "split_sizes_valid": (
            split_size_pass
        ),
        "has_examples": (
            len(all_df) > 0
        ),
    }

    for check, result in checks.items():

        print(
            f"{check:<32}"
            f"{'PASS' if result else 'FAIL'}"
        )

    print()

    if overall_pass:

        print(
            "Overall dataset integrity: PASS"
        )

    else:

        print(
            "Overall dataset integrity: FAIL"
        )

    # ========================================================
    # SAVE VALIDATION REPORT
    # ========================================================

    report = {
        "project": "MindAdapt-XAI",
        "task": (
            "Depression Severity Prediction"
        ),
        "dataset_sizes": {
            "all": int(
                len(all_df)
            ),
            "train": int(
                len(train_df)
            ),
            "validation": int(
                len(validation_df)
            ),
            "test": int(
                len(test_df)
            ),
        },
        "required_columns": (
            REQUIRED_COLUMNS
        ),
        "expected_labels": (
            EXPECTED_LABELS
        ),
        "column_validation": (
            column_results
        ),
        "missing_values": (
            missing_results
        ),
        "empty_text": (
            empty_results
        ),
        "duplicates": (
            duplicate_results
        ),
        "label_validation": (
            label_results
        ),
        "class_distribution": (
            distributions
        ),
        "text_statistics": (
            text_statistics
        ),
        "source_distribution": (
            source_results
        ),
        "leakage_check": (
            leakage_results
        ),
        "split_size_check": {
            "all_records": int(
                len(all_df)
            ),
            "split_records": int(
                total_split_records
            ),
            "passed": (
                split_size_pass
            ),
        },
        "integrity_checks": checks,
        "overall_pass": (
            overall_pass
        ),
    }

    report_path = (
        RESULTS_DIR
        / "severity_final_validation.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    # ========================================================
    # FINAL
    # ========================================================

    print_section(
        "DEPRESSION SEVERITY VALIDATION COMPLETE"
    )

    print(
        f"Dataset:"
    )

    print(
        f"  Examples : {len(all_df):,}"
    )

    print(
        f"  Labels   : 4"
    )

    print(
        f"  Train    : {len(train_df):,}"
    )

    print(
        f"  Validation: {len(validation_df):,}"
    )

    print(
        f"  Test     : {len(test_df):,}"
    )

    print(
        "\nValidation report:"
    )

    print(
        f"  {report_path}"
    )

    print(
        "\nNo dataset was modified."
    )

    print("=" * 70)


if __name__ == "__main__":

    main()