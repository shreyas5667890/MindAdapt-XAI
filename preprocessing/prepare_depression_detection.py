import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# MindAdapt-XAI
# Depression Detection Dataset Preparation
#
# FINAL TARGET:
#   0 = Non-depressed
#   1 = Depressed
#
# IMPORTANT:
# Original downloaded datasets are NEVER modified.
# ============================================================


# ============================================================
# SOURCE DATASETS
# ============================================================

DATASETS = {
    "Jillian_Depression_detection_reddit": {
        "files": [
            (
                "data/downstream/depression_detection/"
                "Jillian_Depression_detection_reddit/train.jsonl"
            ),
            (
                "data/downstream/depression_detection/"
                "Jillian_Depression_detection_reddit/test.jsonl"
            ),
        ],
        "text_column": "input",
        "label_column": "output",
    },

    "ShreyaR_DepressionDetection": {
        "files": [
            (
                "data/downstream/depression_detection/"
                "ShreyaR_DepressionDetection/train.jsonl"
            ),
        ],
        "text_column": "clean_text",
        "label_column": "is_depression",
    },

    "thePixel42_depression_detection": {
        "files": [
            (
                "data/downstream/depression_detection/"
                "thePixel42_depression_detection/train.jsonl"
            ),
            (
                "data/downstream/depression_detection/"
                "thePixel42_depression_detection/test.jsonl"
            ),
        ],
        "text_column": "text",
        "label_column": "label",
    },

    "Moriacrafter_test_DepressionDetection_json": {
        "files": [
            (
                "data/downstream/depression_detection/"
                "Moriacrafter_test_DepressionDetection_json/test.jsonl"
            ),
        ],
        "text_column": "input",
        "label_column": "output",
    },
}


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR = Path(
    "data/downstream/depression_detection/processed"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_detection"
)


# ============================================================
# OUTPUT FILES
# ============================================================

COMBINED_FILE = (
    OUTPUT_DIR /
    "depression_detection_all.csv"
)

TRAIN_FILE = (
    OUTPUT_DIR /
    "depression_detection_train.csv"
)

VALIDATION_FILE = (
    OUTPUT_DIR /
    "depression_detection_validation.csv"
)

TEST_FILE = (
    OUTPUT_DIR /
    "depression_detection_test.csv"
)

REPORT_FILE = (
    RESULTS_DIR /
    "depression_detection_preprocessing_report.json"
)

LABEL_MAPPING_FILE = (
    RESULTS_DIR /
    "depression_detection_label_mapping.json"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

TRAIN_SIZE = 0.80

VALIDATION_SIZE = 0.10

TEST_SIZE = 0.10


# ============================================================
# PRINTING
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):

    if value is None:

        return ""

    # Handle NaN safely.
    try:

        if pd.isna(value):

            return ""

    except (
        TypeError,
        ValueError,
    ):

        pass

    # Structured values should not normally occur
    # in the text column, but handle them safely.
    if isinstance(value, (dict, list, tuple)):

        try:

            value = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

        except Exception:

            value = str(value)

    else:

        value = str(value)

    # Normalize whitespace only.
    #
    # We intentionally DO NOT:
    # - lowercase
    # - remove punctuation
    # - remove stopwords
    # - stem
    # - lemmatize
    #
    value = re.sub(
        r"\s+",
        " ",
        value,
    ).strip()

    return value


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(value):

    """
    Convert source-specific labels into:

        0 = non-depressed
        1 = depressed

    Returns None when a label cannot be confidently mapped.
    """

    if value is None:

        return None

    try:

        if pd.isna(value):

            return None

    except (
        TypeError,
        ValueError,
    ):

        pass

    # --------------------------------------------------------
    # Numeric labels
    # --------------------------------------------------------

    if isinstance(
        value,
        bool,
    ):

        return int(value)

    if isinstance(
        value,
        (int, float),
    ):

        if value == 0:

            return 0

        if value == 1:

            return 1

    # --------------------------------------------------------
    # String labels
    # --------------------------------------------------------

    label = str(value).strip().lower()

    # Remove common surrounding characters.
    label = label.strip(
        "\"'[](){}"
    )

    # Numeric strings.
    if label in {
        "0",
        "0.0",
    }:

        return 0

    if label in {
        "1",
        "1.0",
    }:

        return 1

    # --------------------------------------------------------
    # Non-depressed / normal
    # --------------------------------------------------------

    non_depressed_labels = {
        "normal",
        "non-depressed",
        "non depressed",
        "not depressed",
        "no depression",
        "negative",
        "no",
        "false",
        "none",
        "healthy",
        "control",
        "not_depressed",
        "notdepressed",
    }

    if label in non_depressed_labels:

        return 0

    # --------------------------------------------------------
    # Depressed
    # --------------------------------------------------------

    depressed_labels = {
        "depressed",
        "depression",
        "positive",
        "yes",
        "true",
        "depressive",
        "major depression",
        "major_depression",
    }

    if label in depressed_labels:

        return 1

    return None


# ============================================================
# LOAD JSONL
# ============================================================

def load_jsonl(
    file_path,
    dataset_name,
):

    print(
        f"\nLoading:"
        f"\n  {file_path}"
    )

    file_path = Path(
        file_path
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found: "
            f"{file_path}"
        )

    df = pd.read_json(
        file_path,
        lines=True,
    )

    print(
        f"Records loaded: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(
    dataset_name,
    file_path,
    text_column,
    label_column,
):

    df = load_jsonl(
        file_path,
        dataset_name,
    )

    # --------------------------------------------------------
    # Verify columns
    # --------------------------------------------------------

    if text_column not in df.columns:

        raise ValueError(
            f"\nText column '{text_column}' "
            f"not found in {file_path}\n"
            f"Available columns: "
            f"{list(df.columns)}"
        )

    if label_column not in df.columns:

        raise ValueError(
            f"\nLabel column '{label_column}' "
            f"not found in {file_path}\n"
            f"Available columns: "
            f"{list(df.columns)}"
        )

    original_count = len(df)

    # --------------------------------------------------------
    # Keep only required information
    # --------------------------------------------------------

    processed = pd.DataFrame()

    processed["text"] = (
        df[text_column]
        .apply(normalize_text)
    )

    processed["raw_label"] = (
        df[label_column]
    )

    processed["label"] = (
        df[label_column]
        .apply(normalize_label)
    )

    processed["source_dataset"] = (
        dataset_name
    )

    processed["source_file"] = (
        str(file_path)
    )

    # --------------------------------------------------------
    # Statistics before filtering
    # --------------------------------------------------------

    missing_text = int(
        (
            processed["text"]
            .str.len()
            == 0
        ).sum()
    )

    invalid_labels = int(
        processed["label"]
        .isna()
        .sum()
    )

    # --------------------------------------------------------
    # Remove empty text
    # --------------------------------------------------------

    processed = processed[
        processed["text"].str.len() > 0
    ].copy()

    # --------------------------------------------------------
    # Remove invalid labels
    # --------------------------------------------------------

    processed = processed[
        processed["label"].notna()
    ].copy()

    processed["label"] = (
        processed["label"]
        .astype(int)
    )

    after_basic_cleaning = len(
        processed
    )

    # --------------------------------------------------------
    # Duplicate count within this file
    # --------------------------------------------------------

    duplicate_text_rows = int(
        processed["text"]
        .duplicated()
        .sum()
    )

    # Remove exact duplicate texts
    processed = (
        processed
        .drop_duplicates(
            subset=["text"],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    final_count = len(
        processed
    )

    statistics = {
        "dataset": dataset_name,
        "file": str(file_path),
        "original_records": original_count,
        "empty_text_records": missing_text,
        "invalid_label_records": invalid_labels,
        "records_after_basic_cleaning": (
            after_basic_cleaning
        ),
        "duplicate_text_rows_removed": (
            duplicate_text_rows
        ),
        "final_records": final_count,
        "label_distribution": {
            "0": int(
                (
                    processed["label"]
                    == 0
                ).sum()
            ),
            "1": int(
                (
                    processed["label"]
                    == 1
                ).sum()
            ),
        },
    }

    return processed, statistics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("Depression Detection Dataset Preparation")
    print("=" * 70)

    print(
        "\nTarget labels:"
    )

    print(
        "  0 = Non-depressed"
    )

    print(
        "  1 = Depressed"
    )

    print(
        "\nRandom seed:"
        f" {RANDOM_SEED}"
    )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_frames = []

    file_statistics = []

    # --------------------------------------------------------
    # Process every dataset
    # --------------------------------------------------------

    print_section(
        "PROCESSING SOURCE DATASETS"
    )

    for dataset_name, config in (
        DATASETS.items()
    ):

        print_section(
            dataset_name
        )

        for file_path in config[
            "files"
        ]:

            processed, statistics = (
                process_file(
                    dataset_name=dataset_name,
                    file_path=file_path,
                    text_column=config[
                        "text_column"
                    ],
                    label_column=config[
                        "label_column"
                    ],
                )
            )

            all_frames.append(
                processed
            )

            file_statistics.append(
                statistics
            )

            print(
                f"\nFinal records from file:"
                f" {len(processed):,}"
            )

    # --------------------------------------------------------
    # Combine datasets
    # --------------------------------------------------------

    print_section(
        "COMBINING DATASETS"
    )

    combined = pd.concat(
        all_frames,
        ignore_index=True,
    )

    print(
        f"Combined records before "
        f"cross-dataset deduplication:"
        f" {len(combined):,}"
    )

    # --------------------------------------------------------
    # Cross-dataset duplicate analysis
    # --------------------------------------------------------

    print_section(
        "CROSS-DATASET DUPLICATE ANALYSIS"
    )

    duplicate_mask = (
        combined["text"]
        .duplicated(
            keep=False
        )
    )

    duplicate_records = combined[
        duplicate_mask
    ].copy()

    print(
        f"Records involved in "
        f"cross-dataset/exact duplicates:"
        f" {len(duplicate_records):,}"
    )

    duplicate_texts = (
        duplicate_records[
            "text"
        ]
        .nunique()
    )

    print(
        f"Unique duplicated texts:"
        f" {duplicate_texts:,}"
    )

    # --------------------------------------------------------
    # Source overlap
    # --------------------------------------------------------

    if not duplicate_records.empty:

        source_overlap = (
            duplicate_records
            .groupby("text")[
                "source_dataset"
            ]
            .nunique()
        )

        cross_dataset_texts = (
            source_overlap[
                source_overlap > 1
            ]
        )

        print(
            f"Texts appearing in multiple "
            f"source datasets:"
            f" {len(cross_dataset_texts):,}"
        )

    else:

        print(
            "Texts appearing in multiple "
            "source datasets: 0"
        )

    # --------------------------------------------------------
    # Remove global exact duplicates
    # --------------------------------------------------------

    before_global_dedup = len(
        combined
    )

    combined = (
        combined
        .drop_duplicates(
            subset=["text"],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    removed_global = (
        before_global_dedup
        - len(combined)
    )

    print(
        f"\nGlobal exact duplicates removed:"
        f" {removed_global:,}"
    )

    print(
        f"Unique final records:"
        f" {len(combined):,}"
    )

    # --------------------------------------------------------
    # Check duplicate text with conflicting labels
    # --------------------------------------------------------

    print_section(
        "DUPLICATE LABEL CONSISTENCY"
    )

    label_counts = (
        combined
        .groupby("text")[
            "label"
        ]
        .nunique()
    )

    conflicting_texts = (
        label_counts[
            label_counts > 1
        ]
    )

    print(
        "Conflicting labels among "
        "remaining unique texts:"
        f" {len(conflicting_texts):,}"
    )

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    print_section(
        "FINAL CLASS DISTRIBUTION"
    )

    class_counts = (
        combined[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    total = len(
        combined
    )

    for label in [
        0,
        1,
    ]:

        count = int(
            class_counts.get(
                label,
                0,
            )
        )

        percentage = (
            count
            / total
            * 100
            if total > 0
            else 0
        )

        if label == 0:

            name = (
                "Non-depressed"
            )

        else:

            name = "Depressed"

        print(
            f"{name:<20}"
            f" {count:>10,}"
            f" ({percentage:>6.2f}%)"
        )

    # --------------------------------------------------------
    # Text statistics
    # --------------------------------------------------------

    print_section(
        "FINAL TEXT STATISTICS"
    )

    text_lengths = (
        combined["text"]
        .str.len()
    )

    word_lengths = (
        combined["text"]
        .str.split()
        .str.len()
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
        f"95th percentile characters:"
        f" {text_lengths.quantile(.95):.2f}"
    )

    print(
        f"99th percentile characters:"
        f" {text_lengths.quantile(.99):.2f}"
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
        f"95th percentile words:"
        f" {word_lengths.quantile(.95):.2f}"
    )

    # --------------------------------------------------------
    # FINAL COLUMN ORDER
    # --------------------------------------------------------

    combined = combined[
        [
            "text",
            "label",
            "source_dataset",
            "source_file",
        ]
    ]

    # --------------------------------------------------------
    # Save combined dataset
    # --------------------------------------------------------

    combined.to_csv(
        COMBINED_FILE,
        index=False,
        encoding="utf-8",
    )

    print(
        "\nCombined dataset saved to:"
    )

    print(
        COMBINED_FILE
    )

    # --------------------------------------------------------
    # Stratified split
    # --------------------------------------------------------

    print_section(
        "CREATING TRAIN / VALIDATION / TEST SPLIT"
    )

    # First:
    # 80% train
    # 20% temporary
    train_df, temp_df = (
        train_test_split(
            combined,
            test_size=(
                VALIDATION_SIZE
                + TEST_SIZE
            ),
            random_state=RANDOM_SEED,
            stratify=combined[
                "label"
            ],
        )
    )

    # Second:
    # Temporary -> 50% validation
    #             50% test
    validation_df, test_df = (
        train_test_split(
            temp_df,
            test_size=0.5,
            random_state=RANDOM_SEED,
            stratify=temp_df[
                "label"
            ],
        )
    )

    # --------------------------------------------------------
    # Reset indices
    # --------------------------------------------------------

    train_df = (
        train_df
        .reset_index(drop=True)
    )

    validation_df = (
        validation_df
        .reset_index(drop=True)
    )

    test_df = (
        test_df
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Save splits
    # --------------------------------------------------------

    train_df.to_csv(
        TRAIN_FILE,
        index=False,
        encoding="utf-8",
    )

    validation_df.to_csv(
        VALIDATION_FILE,
        index=False,
        encoding="utf-8",
    )

    test_df.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8",
    )

    print(
        f"Training records   : "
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

    # --------------------------------------------------------
    # Split distributions
    # --------------------------------------------------------

    print_section(
        "SPLIT CLASS DISTRIBUTION"
    )

    split_distribution = {}

    for split_name, split_df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        counts = (
            split_df["label"]
            .value_counts()
            .sort_index()
        )

        split_distribution[
            split_name
        ] = {}

        print(
            f"\n{split_name.upper()}"
        )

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
                / len(split_df)
                * 100
                if len(split_df) > 0
                else 0
            )

            split_distribution[
                split_name
            ][str(label)] = count

            name = (
                "Non-depressed"
                if label == 0
                else "Depressed"
            )

            print(
                f"  {name:<18}"
                f" {count:>8,}"
                f" ({percentage:.2f}%)"
            )

    # --------------------------------------------------------
    # Leakage check
    # --------------------------------------------------------

    print_section(
        "DATA LEAKAGE CHECK"
    )

    train_texts = set(
        train_df["text"]
    )

    validation_texts = set(
        validation_df["text"]
    )

    test_texts = set(
        test_df["text"]
    )

    train_validation_overlap = (
        len(
            train_texts
            & validation_texts
        )
    )

    train_test_overlap = (
        len(
            train_texts
            & test_texts
        )
    )

    validation_test_overlap = (
        len(
            validation_texts
            & test_texts
        )
    )

    print(
        "Train/Validation overlap:"
        f" {train_validation_overlap}"
    )

    print(
        "Train/Test overlap:"
        f" {train_test_overlap}"
    )

    print(
        "Validation/Test overlap:"
        f" {validation_test_overlap}"
    )

    leakage_pass = (
        train_validation_overlap == 0
        and train_test_overlap == 0
        and validation_test_overlap == 0
    )

    print(
        "\nLeakage check:"
        f" {'PASS' if leakage_pass else 'FAIL'}"
    )

    # --------------------------------------------------------
    # Label mapping
    # --------------------------------------------------------

    label_mapping = {
        "0": "Non-depressed",
        "1": "Depressed",
    }

    with open(
        LABEL_MAPPING_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            label_mapping,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = {

        "project":
            "MindAdapt-XAI",

        "task":
            "Depression Detection",

        "random_seed":
            RANDOM_SEED,

        "target_label_mapping":
            label_mapping,

        "source_file_statistics":
            file_statistics,

        "combined_records_before_global_dedup":
            before_global_dedup,

        "global_duplicate_records_removed":
            removed_global,

        "final_unique_records":
            len(combined),

        "final_class_distribution": {
            "non_depressed": int(
                (
                    combined[
                        "label"
                    ]
                    == 0
                ).sum()
            ),
            "depressed": int(
                (
                    combined[
                        "label"
                    ]
                    == 1
                ).sum()
            ),
        },

        "text_statistics": {
            "average_characters":
                float(
                    text_lengths.mean()
                ),
            "median_characters":
                float(
                    text_lengths.median()
                ),
            "p95_characters":
                float(
                    text_lengths.quantile(
                        0.95
                    )
                ),
            "p99_characters":
                float(
                    text_lengths.quantile(
                        0.99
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
            "p95_words":
                float(
                    word_lengths.quantile(
                        0.95
                    )
                ),
        },

        "split_sizes": {
            "train":
                len(train_df),
            "validation":
                len(validation_df),
            "test":
                len(test_df),
        },

        "split_class_distribution":
            split_distribution,

        "leakage_check": {
            "train_validation_overlap":
                train_validation_overlap,
            "train_test_overlap":
                train_test_overlap,
            "validation_test_overlap":
                validation_test_overlap,
            "passed":
                leakage_pass,
        },

        "output_files": {
            "combined":
                str(COMBINED_FILE),
            "train":
                str(TRAIN_FILE),
            "validation":
                str(VALIDATION_FILE),
            "test":
                str(TEST_FILE),
        },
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

    print_section(
        "DEPRESSION DETECTION PREPROCESSING COMPLETE"
    )

    print(
        f"Original combined records:"
        f" {before_global_dedup:,}"
    )

    print(
        f"Duplicate records removed:"
        f" {removed_global:,}"
    )

    print(
        f"Final unique records:"
        f" {len(combined):,}"
    )

    print(
        "\nOutput files:"
    )

    print(
        f"  Combined:"
        f"\n    {COMBINED_FILE}"
    )

    print(
        f"  Train:"
        f"\n    {TRAIN_FILE}"
    )

    print(
        f"  Validation:"
        f"\n    {VALIDATION_FILE}"
    )

    print(
        f"  Test:"
        f"\n    {TEST_FILE}"
    )

    print(
        "\nReport:"
    )

    print(
        REPORT_FILE
    )

    print(
        "\nLabel mapping:"
    )

    print(
        LABEL_MAPPING_FILE
    )

    print(
        "\nOriginal source datasets were not modified."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()