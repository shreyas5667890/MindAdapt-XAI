import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# MindAdapt-XAI
# Depression Severity Dataset Preparation
#
# Sources:
#   1. siyangliu
#   2. jordanfan
#   3. gaurkumarsoni
#
# The Luyen-Sang dataset is excluded because no local
# data files were found during inspection.
#
# IMPORTANT:
# This script creates NEW processed datasets.
# Original source datasets are NOT modified.
# ============================================================


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "data/downstream/depression_severity"
)

OUTPUT_DIR = (
    BASE_DIR / "processed"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_severity"
)


# ============================================================
# DATASET LOCATIONS
# ============================================================

DATASETS = {
    "siyangliu": (
        BASE_DIR
        / "siyangliu_Depression_Severity_Dataset"
    ),

    "jordanfan": (
        BASE_DIR
        / "jordanfan_depression_severity_all"
    ),

    "gaurkumarsoni": (
        BASE_DIR
        / "gaurkumarsoni_Depression_Severity_Dataset"
    ),
}


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

TEST_SIZE = 0.20

VALIDATION_SIZE_FROM_REMAINING = 0.125

MIN_TEXT_LENGTH = 3


# ============================================================
# LABEL MAPPING
# ============================================================

LABEL_MAPPING = {
    "minimum": 0,
    "mild": 1,
    "moderate": 2,
    "severe": 3,
}


REVERSE_LABEL_MAPPING = {
    str(value): key
    for key, value in LABEL_MAPPING.items()
}


VALID_LABELS = set(
    LABEL_MAPPING.keys()
)


# ============================================================
# PRINT HELPERS
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    # Remove leading/trailing whitespace.
    text = text.strip()

    # Case-insensitive duplicate detection.
    return text.lower()


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(label):

    if pd.isna(label):
        return None

    # Handle integer labels if encountered.
    if isinstance(
        label,
        (int, float),
    ):

        if float(label).is_integer():

            numeric_label = int(label)

            if numeric_label in [
                0,
                1,
                2,
                3,
            ]:

                return REVERSE_LABEL_MAPPING[
                    str(numeric_label)
                ]

    label = str(label).strip().lower()

    # Remove accidental surrounding characters.
    label = label.strip(
        "\"' "
    )

    # Normalize common variants.
    aliases = {
        "minimal": "minimum",
        "min": "minimum",
        "mild depression": "mild",
        "moderate depression": "moderate",
        "severe depression": "severe",
    }

    label = aliases.get(
        label,
        label,
    )

    return label


# ============================================================
# TEXT COLUMN DETECTION
# ============================================================

def detect_text_column(df):

    candidates = [
        "text",
        "clean_text",
        "sentence",
        "content",
        "input",
        "post",
        "body",
    ]

    for column in candidates:

        if column in df.columns:

            return column

    raise ValueError(
        "Could not identify text column. "
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# LABEL COLUMN DETECTION
# ============================================================

def detect_label_column(df):

    candidates = [
        "label",
        "labels",
        "severity",
        "class",
        "target",
    ]

    for column in candidates:

        if column in df.columns:

            return column

    raise ValueError(
        "Could not identify label column. "
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# LOAD ONE FILE
# ============================================================

def load_file(
    file_path,
    dataset_name,
):

    print(
        f"\nLoading:"
        f"\n  {file_path}"
    )

    suffix = file_path.suffix.lower()

    if suffix == ".jsonl":

        df = pd.read_json(
            file_path,
            lines=True,
        )

    elif suffix == ".csv":

        df = pd.read_csv(
            file_path
        )

    elif suffix == ".json":

        with open(
            file_path,
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        if isinstance(
            data,
            list,
        ):

            df = pd.DataFrame(
                data
            )

        elif isinstance(
            data,
            dict,
        ):

            if "data" in data:

                df = pd.DataFrame(
                    data["data"]
                )

            else:

                df = pd.DataFrame(
                    data
                )

        else:

            raise ValueError(
                "Unsupported JSON structure."
            )

    else:

        raise ValueError(
            f"Unsupported file type: {suffix}"
        )

    print(
        f"Records loaded: {len(df):,}"
    )

    text_column = detect_text_column(
        df
    )

    label_column = detect_label_column(
        df
    )

    print(
        f"Text column : {text_column}"
    )

    print(
        f"Label column: {label_column}"
    )

    result = pd.DataFrame()

    result["text"] = (
        df[text_column]
        .astype(str)
    )

    # IMPORTANT:
    # Keep source labels separate from the final
    # resolved "severity" label.
    result["severity_original"] = (
        df[label_column]
        .apply(
            normalize_label
        )
    )

    result["source_dataset"] = (
        dataset_name
    )

    result["source_file"] = (
        str(file_path)
    )

    result["text_normalized"] = (
        result["text"]
        .apply(
            normalize_text
        )
    )

    return result


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(
    dataset_name,
    dataset_dir,
):

    print_section(
        f"PROCESSING SOURCE: {dataset_name}"
    )

    if not dataset_dir.exists():

        print(
            f"WARNING: Directory not found:"
            f"\n{dataset_dir}"
        )

        return pd.DataFrame()

    files = []

    for path in dataset_dir.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in [
            ".jsonl",
            ".json",
            ".csv",
        ]:
            continue

        # Ignore metadata.
        if path.name.lower() == "metadata.json":
            continue

        files.append(path)

    files = sorted(files)

    if not files:

        print(
            "No supported data files found."
        )

        return pd.DataFrame()

    frames = []

    for file_path in files:

        try:

            frame = load_file(
                file_path,
                dataset_name,
            )

            frames.append(
                frame
            )

        except Exception as e:

            print(
                f"\nERROR processing:"
                f"\n{file_path}"
            )

            print(
                f"Reason: {e}"
            )

    if not frames:

        return pd.DataFrame()

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    return combined


# ============================================================
# BASIC CLEANING
# ============================================================

def clean_records(
    df,
):

    print_section(
        "BASIC CLEANING"
    )

    original_count = len(df)

    # --------------------------------------------------------
    # Remove missing / empty text
    # --------------------------------------------------------

    valid_text = (
        df["text_normalized"].str.len()
        >= MIN_TEXT_LENGTH
    )

    removed_empty_text = int(
        (~valid_text).sum()
    )

    df = df[
        valid_text
    ].copy()

    # --------------------------------------------------------
    # Remove invalid labels
    # --------------------------------------------------------

    valid_labels = (
        df[
            "severity_original"
        ].isin(
            VALID_LABELS
        )
    )

    invalid_label_count = int(
        (~valid_labels).sum()
    )

    df = df[
        valid_labels
    ].copy()

    print(
        f"Original records        : "
        f"{original_count:,}"
    )

    print(
        f"Empty/short text removed : "
        f"{removed_empty_text:,}"
    )

    print(
        f"Invalid labels removed  : "
        f"{invalid_label_count:,}"
    )

    print(
        f"Remaining records       : "
        f"{len(df):,}"
    )

    return (
        df,
        {
            "original_records": original_count,
            "empty_text_removed": (
                removed_empty_text
            ),
            "invalid_labels_removed": (
                invalid_label_count
            ),
        },
    )


# ============================================================
# CROSS-SOURCE DEDUPLICATION
# ============================================================

def resolve_duplicates(
    df,
):

    print_section(
        "CROSS-SOURCE DEDUPLICATION"
    )

    grouped = (
        df.groupby(
            "text_normalized",
            sort=False,
        )
    )

    final_records = []

    conflict_records = []

    duplicate_groups = 0

    duplicate_rows_removed = 0

    exact_duplicate_groups = 0

    for text, group in grouped:

        if len(group) > 1:

            duplicate_groups += 1

            duplicate_rows_removed += (
                len(group) - 1
            )

        labels = (
            group[
                "severity_original"
            ]
            .tolist()
        )

        label_counts = Counter(
            labels
        )

        # ----------------------------------------------------
        # Agreement
        # ----------------------------------------------------

        if len(label_counts) == 1:

            selected_label = (
                labels[0]
            )

            resolution = (
                "all_sources_agree"
            )

        # ----------------------------------------------------
        # Conflict
        # ----------------------------------------------------

        else:

            # Determine majority label.
            most_common = (
                label_counts
                .most_common()
            )

            highest_count = (
                most_common[0][1]
            )

            winners = [
                label
                for label, count
                in most_common
                if count == highest_count
            ]

            if len(winners) == 1:

                selected_label = (
                    winners[0]
                )

                resolution = (
                    "majority_label"
                )

            else:

                # No majority.
                # Keep the record but resolve using
                # deterministic source priority.
                #
                # Jordanfan > Siyangliu > Gaurkumarsoni

                source_priority = [
                    "jordanfan",
                    "siyangliu",
                    "gaurkumarsoni",
                ]

                selected_label = None

                for source in source_priority:

                    source_rows = group[
                        group[
                            "source_dataset"
                        ] == source
                    ]

                    if len(source_rows) > 0:

                        selected_label = (
                            source_rows.iloc[0][
                                "severity_original"
                            ]
                        )

                        break

                resolution = (
                    "source_priority_no_majority"
                )

                conflict_records.append(
                    {
                        "text": text,
                        "labels": labels,
                        "sources": group[
                            "source_dataset"
                        ].tolist(),
                        "resolution": resolution,
                        "selected_label": (
                            selected_label
                        ),
                    }
                )

        # ----------------------------------------------------
        # Select canonical source row
        # ----------------------------------------------------

        selected_rows = group[
            group[
                "severity_original"
            ] == selected_label
        ]

        if len(selected_rows) == 0:

            selected_row = (
                group.iloc[0]
            )

        else:

            # Prefer Jordanfan when available
            # because it is the largest source.

            jordan_rows = (
                selected_rows[
                    selected_rows[
                        "source_dataset"
                    ] == "jordanfan"
                ]
            )

            if len(jordan_rows) > 0:

                selected_row = (
                    jordan_rows.iloc[0]
                )

            else:

                selected_row = (
                    selected_rows.iloc[0]
                )

        record = {
            "text": selected_row["text"],

            # Final resolved label.
            "severity": selected_label,

            # Numeric class ID.
            "severity_id": LABEL_MAPPING[
                selected_label
            ],

            "source_dataset": (
                selected_row[
                    "source_dataset"
                ]
            ),

            "source_count": len(group),

            "source_datasets": "|".join(
                sorted(
                    set(
                        group[
                            "source_dataset"
                        ]
                    )
                )
            ),

            "text_normalized": text,

            "resolution": resolution,
        }

        final_records.append(
            record
        )

    final_df = pd.DataFrame(
        final_records
    )

    # --------------------------------------------------------
    # Count exact duplicate groups
    # --------------------------------------------------------

    exact_duplicate_groups = sum(
        1
        for _, group
        in grouped
        if len(group) > 1
        and len(
            set(
                group[
                    "severity_original"
                ]
            )
        ) == 1
    )

    print(
        f"Input records:"
        f" {len(df):,}"
    )

    print(
        f"Unique text groups:"
        f" {len(final_df):,}"
    )

    print(
        f"Duplicate text groups:"
        f" {duplicate_groups:,}"
    )

    print(
        f"Exact duplicate groups:"
        f" {exact_duplicate_groups:,}"
    )

    print(
        f"Duplicate records collapsed:"
        f" {duplicate_rows_removed:,}"
    )

    print(
        f"Conflicting text groups:"
        f" {len(conflict_records):,}"
    )

    return (
        final_df,
        conflict_records,
        duplicate_groups,
        duplicate_rows_removed,
        exact_duplicate_groups,
    )


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

def print_distribution(
    df,
    title,
    label_column="severity",
):

    print_section(
        title
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Before deduplication:
    #     severity_original
    #
    # After deduplication:
    #     severity
    #
    # This parameter allows the same function to handle
    # both cases safely.
    # --------------------------------------------------------

    if label_column not in df.columns:

        raise KeyError(
            f"Label column '{label_column}' "
            f"not found. "
            f"Available columns: {list(df.columns)}"
        )

    counts = (
        df[
            label_column
        ]
        .value_counts()
    )

    total = len(df)

    print(
        f"\nUsing label column: "
        f"{label_column}"
    )

    print()

    for label in [
        "minimum",
        "mild",
        "moderate",
        "severe",
    ]:

        count = int(
            counts.get(
                label,
                0,
            )
        )

        percentage = (
            count / total * 100
            if total > 0
            else 0
        )

        print(
            f"{label:<15}"
            f"{count:>8,}"
            f" ({percentage:>6.2f}%)"
        )


# ============================================================
# SPLIT DATA
# ============================================================

def create_splits(
    df,
):

    print_section(
        "CREATING TRAIN / VALIDATION / TEST SPLIT"
    )

    # First:
    # 80% train+validation
    # 20% test

    train_val, test = (
        train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            stratify=df[
                "severity_id"
            ],
        )
    )

    # From the remaining 80%:
    # 12.5% becomes validation.
    #
    # This results in:
    # 70% train
    # 10% validation
    # 20% test

    train, validation = (
        train_test_split(
            train_val,
            test_size=VALIDATION_SIZE_FROM_REMAINING,
            random_state=RANDOM_SEED,
            stratify=train_val[
                "severity_id"
            ],
        )
    )

    train = train.reset_index(
        drop=True
    )

    validation = (
        validation.reset_index(
            drop=True
        )
    )

    test = test.reset_index(
        drop=True
    )

    print(
        f"Training records   : "
        f"{len(train):,}"
    )

    print(
        f"Validation records : "
        f"{len(validation):,}"
    )

    print(
        f"Test records       : "
        f"{len(test):,}"
    )

    return (
        train,
        validation,
        test,
    )


# ============================================================
# LEAKAGE CHECK
# ============================================================

def check_leakage(
    train,
    validation,
    test,
):

    print_section(
        "DATA LEAKAGE CHECK"
    )

    train_texts = set(
        train[
            "text_normalized"
        ]
    )

    validation_texts = set(
        validation[
            "text_normalized"
        ]
    )

    test_texts = set(
        test[
            "text_normalized"
        ]
    )

    train_val = (
        train_texts
        & validation_texts
    )

    train_test = (
        train_texts
        & test_texts
    )

    val_test = (
        validation_texts
        & test_texts
    )

    print(
        f"Train/Validation overlap:"
        f" {len(train_val):,}"
    )

    print(
        f"Train/Test overlap:"
        f" {len(train_test):,}"
    )

    print(
        f"Validation/Test overlap:"
        f" {len(val_test):,}"
    )

    passed = (
        len(train_val) == 0
        and len(train_test) == 0
        and len(val_test) == 0
    )

    print()

    if passed:

        print(
            "Leakage check: PASS"
        )

    else:

        print(
            "Leakage check: FAIL"
        )

    return {
        "train_validation_overlap": len(
            train_val
        ),
        "train_test_overlap": len(
            train_test
        ),
        "validation_test_overlap": len(
            val_test
        ),
        "passed": passed,
    }


# ============================================================
# SAVE CSV
# ============================================================

def save_dataset(
    df,
    path,
):

    # Only keep useful columns.
    output = df[
        [
            "text",
            "severity",
            "severity_id",
            "source_dataset",
            "source_count",
            "source_datasets",
            "resolution",
        ]
    ].copy()

    output.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "Depression Severity Dataset Preparation"
    )

    print("=" * 70)

    print(
        "\nSeverity label mapping:"
    )

    for label, value in LABEL_MAPPING.items():

        print(
            f"  {value} = {label}"
        )

    print(
        f"\nRandom seed: {RANDOM_SEED}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOAD SOURCES
    # ========================================================

    print_section(
        "LOADING SOURCE DATASETS"
    )

    all_frames = []

    source_statistics = {}

    for dataset_name, dataset_dir in DATASETS.items():

        df = load_dataset(
            dataset_name,
            dataset_dir,
        )

        if len(df) == 0:

            continue

        all_frames.append(
            df
        )

        source_statistics[
            dataset_name
        ] = {
            "records": int(
                len(df)
            ),
            "unique_texts": int(
                df[
                    "text_normalized"
                ].nunique()
            ),
        }

    if not all_frames:

        raise RuntimeError(
            "No severity datasets could be loaded."
        )

    combined = pd.concat(
        all_frames,
        ignore_index=True,
    )

    print(
        f"\nCombined records:"
        f" {len(combined):,}"
    )

    # ========================================================
    # CLEAN
    # ========================================================

    combined, cleaning_stats = (
        clean_records(
            combined
        )
    )

    # ========================================================
    # DISTRIBUTION BEFORE DEDUP
    # ========================================================

    # FIX:
    # Before deduplication the label is stored as
    # "severity_original", not "severity".

    print_distribution(
        combined,
        "COMBINED CLASS DISTRIBUTION BEFORE DEDUPLICATION",
        label_column="severity_original",
    )

    # ========================================================
    # DEDUPLICATION + CONFLICT RESOLUTION
    # ========================================================

    (
        final_df,
        conflicts,
        duplicate_groups,
        duplicate_rows_removed,
        exact_duplicate_groups,
    ) = resolve_duplicates(
        combined
    )

    # ========================================================
    # DISTRIBUTION AFTER DEDUP
    # ========================================================

    # After deduplication the final resolved label
    # is stored as "severity".

    print_distribution(
        final_df,
        "FINAL CLASS DISTRIBUTION",
        label_column="severity",
    )

    # ========================================================
    # SAVE CONFLICT REPORT
    # ========================================================

    conflicts_path = (
        OUTPUT_DIR
        / "severity_conflicting_annotations.csv"
    )

    if conflicts:

        conflict_df = (
            pd.DataFrame(
                conflicts
            )
        )

        conflict_df.to_csv(
            conflicts_path,
            index=False,
            encoding="utf-8",
        )

    else:

        pd.DataFrame(
            columns=[
                "text",
                "labels",
                "sources",
                "resolution",
                "selected_label",
            ]
        ).to_csv(
            conflicts_path,
            index=False,
            encoding="utf-8",
        )

    # ========================================================
    # CREATE SPLITS
    # ========================================================

    train, validation, test = (
        create_splits(
            final_df
        )
    )

    # ========================================================
    # SPLIT DISTRIBUTIONS
    # ========================================================

    print_distribution(
        train,
        "TRAIN DISTRIBUTION",
        label_column="severity",
    )

    print_distribution(
        validation,
        "VALIDATION DISTRIBUTION",
        label_column="severity",
    )

    print_distribution(
        test,
        "TEST DISTRIBUTION",
        label_column="severity",
    )

    # ========================================================
    # LEAKAGE
    # ========================================================

    leakage = check_leakage(
        train,
        validation,
        test,
    )

    if not leakage["passed"]:

        raise RuntimeError(
            "Data leakage detected. "
            "Processing stopped."
        )

    # ========================================================
    # SAVE DATASETS
    # ========================================================

    print_section(
        "SAVING PROCESSED DATASETS"
    )

    all_path = (
        OUTPUT_DIR
        / "depression_severity_all.csv"
    )

    train_path = (
        OUTPUT_DIR
        / "depression_severity_train.csv"
    )

    validation_path = (
        OUTPUT_DIR
        / "depression_severity_validation.csv"
    )

    test_path = (
        OUTPUT_DIR
        / "depression_severity_test.csv"
    )

    save_dataset(
        final_df,
        all_path,
    )

    save_dataset(
        train,
        train_path,
    )

    save_dataset(
        validation,
        validation_path,
    )

    save_dataset(
        test,
        test_path,
    )

    print(
        f"All       : {all_path}"
    )

    print(
        f"Train     : {train_path}"
    )

    print(
        f"Validation: {validation_path}"
    )

    print(
        f"Test      : {test_path}"
    )

    # ========================================================
    # SAVE LABEL MAPPING
    # ========================================================

    label_mapping_path = (
        RESULTS_DIR
        / "severity_label_mapping.json"
    )

    with open(
        label_mapping_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "label_to_id": LABEL_MAPPING,
                "id_to_label": REVERSE_LABEL_MAPPING,
            },
            f,
            indent=2,
        )

    # ========================================================
    # BUILD REPORT
    # ========================================================

    def distribution_dict(
        frame
    ):

        counts = (
            frame[
                "severity"
            ]
            .value_counts()
        )

        total = len(frame)

        result = {}

        for label in [
            "minimum",
            "mild",
            "moderate",
            "severe",
        ]:

            count = int(
                counts.get(
                    label,
                    0,
                )
            )

            result[label] = {
                "count": count,
                "percentage": (
                    round(
                        count
                        / total
                        * 100,
                        4,
                    )
                    if total
                    else 0
                ),
            }

        return result

    report = {

        "project": "MindAdapt-XAI",

        "task": (
            "Depression Severity Prediction"
        ),

        "random_seed": RANDOM_SEED,

        "label_mapping": LABEL_MAPPING,

        "sources_used": list(
            source_statistics.keys()
        ),

        "excluded_sources": {
            "paper-Luyen-Sang": (
                "No local data files found "
                "during inspection."
            )
        },

        "source_statistics": (
            source_statistics
        ),

        "cleaning": cleaning_stats,

        "combined_records_before_dedup": (
            int(len(combined))
        ),

        "final_unique_records": (
            int(len(final_df))
        ),

        # FIX:
        # Previously this incorrectly reported
        # the number of unique text groups.
        "duplicate_text_groups": (
            int(duplicate_groups)
        ),

        "duplicate_records_collapsed": (
            int(duplicate_rows_removed)
        ),

        "exact_duplicate_groups": (
            int(exact_duplicate_groups)
        ),

        "conflicting_text_groups": (
            int(len(conflicts))
        ),

        "final_distribution": (
            distribution_dict(
                final_df
            )
        ),

        "split_sizes": {

            "train": int(
                len(train)
            ),

            "validation": int(
                len(validation)
            ),

            "test": int(
                len(test)
            ),
        },

        "split_distribution": {

            "train": distribution_dict(
                train
            ),

            "validation": distribution_dict(
                validation
            ),

            "test": distribution_dict(
                test
            ),
        },

        "leakage_check": leakage,

        "outputs": {

            "all": str(
                all_path
            ),

            "train": str(
                train_path
            ),

            "validation": str(
                validation_path
            ),

            "test": str(
                test_path
            ),

            "conflicts": str(
                conflicts_path
            ),

            "label_mapping": str(
                label_mapping_path
            ),
        },
    }

    report_path = (
        RESULTS_DIR
        / "severity_preprocessing_report.json"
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
    # FINAL SUMMARY
    # ========================================================

    print_section(
        "DEPRESSION SEVERITY PREPROCESSING COMPLETE"
    )

    print(
        f"Combined records:"
        f" {len(combined):,}"
    )

    print(
        f"Final unique records:"
        f" {len(final_df):,}"
    )

    print(
        f"Duplicate text groups:"
        f" {duplicate_groups:,}"
    )

    print(
        f"Duplicate records collapsed:"
        f" {duplicate_rows_removed:,}"
    )

    print(
        f"Exact duplicate groups:"
        f" {exact_duplicate_groups:,}"
    )

    print(
        f"Conflicting groups:"
        f" {len(conflicts):,}"
    )

    print(
        f"Train:"
        f" {len(train):,}"
    )

    print(
        f"Validation:"
        f" {len(validation):,}"
    )

    print(
        f"Test:"
        f" {len(test):,}"
    )

    print(
        "\nOutput files:"
    )

    print(
        f"  {all_path}"
    )

    print(
        f"  {train_path}"
    )

    print(
        f"  {validation_path}"
    )

    print(
        f"  {test_path}"
    )

    print(
        f"\nConflict report:"
    )

    print(
        f"  {conflicts_path}"
    )

    print(
        f"\nPreprocessing report:"
    )

    print(
        f"  {report_path}"
    )

    print(
        "\nOriginal source datasets were not modified."
    )

    print("=" * 70)


if __name__ == "__main__":

    main()