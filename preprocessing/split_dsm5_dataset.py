import json
import random
from pathlib import Path

import pandas as pd


# ============================================================
# MindAdapt-XAI
# DSM-5 Post-Level Train / Validation / Test Split
# ============================================================
#
# IMPORTANT:
# Splitting is performed at POST LEVEL.
#
# This prevents sentences from the same Reddit post appearing
# in different splits and causing data leakage.
#
# Split:
#   Train      : 70%
#   Validation : 15%
#   Test       : 15%
#
# Random seed:
#   42
#
# Input:
#   data/downstream/dsm5_symptoms/processed/dsm5_all.csv
#
# Output:
#   data/downstream/dsm5_symptoms/splits/
#
# ============================================================


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    "data/downstream/dsm5_symptoms/"
    "processed/dsm5_all.csv"
)

OUTPUT_DIR = Path(
    "data/downstream/dsm5_symptoms/splits"
)

RESULTS_DIR = Path(
    "results/downstream_analysis"
)

SPLIT_STATISTICS_FILE = (
    RESULTS_DIR /
    "dsm5_split_statistics.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.70

VALIDATION_RATIO = 0.15

TEST_RATIO = 0.15


DSM5_LABELS = [
    "DEPRESSED_MOOD",
    "ANHEDONIA",
    "APPETITE_CHANGE",
    "SLEEP_ISSUES",
    "PSYCHOMOTOR",
    "FATIGUE",
    "WORTHLESSNESS",
    "COGNITIVE_ISSUES",
    "SUICIDAL_THOUGHTS",
]


# ============================================================
# VALIDATE CONFIGURATION
# ============================================================

def validate_configuration():

    total_ratio = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total_ratio - 1.0) > 1e-8:

        raise ValueError(
            "Train/validation/test ratios "
            "must sum to 1.0"
        )


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    print(
        "\nLoading DSM-5 dataset..."
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nInput dataset not found:\n"
            f"{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        f"Total sentences: "
        f"{len(df):,}"
    )

    print(
        f"Total posts: "
        f"{df['post_id'].nunique():,}"
    )

    return df


# ============================================================
# VALIDATE DATA
# ============================================================

def validate_dataset(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "DATASET VALIDATION"
    )

    print(
        "=" * 70
    )

    required_columns = [
        "post_id",
        "sentence_id",
        "sentence_text",
    ] + DSM5_LABELS

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(
                missing_columns
            )
        )

    if df["post_id"].isna().any():

        raise ValueError(
            "Missing post_id values found."
        )

    if df["sentence_id"].isna().any():

        raise ValueError(
            "Missing sentence_id values found."
        )

    if df["sentence_id"].duplicated().any():

        raise ValueError(
            "Duplicate sentence_id values found."
        )

    for label in DSM5_LABELS:

        unique_values = set(
            df[label]
            .dropna()
            .unique()
            .tolist()
        )

        if not unique_values.issubset(
            {0, 1}
        ):

            raise ValueError(
                f"Invalid values found "
                f"in {label}: "
                f"{unique_values}"
            )

    print(
        "Dataset validation: PASS"
    )


# ============================================================
# CREATE POST-LEVEL SPLIT
# ============================================================

def create_post_level_split(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "CREATING POST-LEVEL SPLIT"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Get unique posts
    # --------------------------------------------------------

    posts = (
        df["post_id"]
        .drop_duplicates()
        .tolist()
    )

    print(
        f"Unique posts: "
        f"{len(posts):,}"
    )

    # --------------------------------------------------------
    # Deterministic shuffle
    # --------------------------------------------------------

    random.seed(
        RANDOM_SEED
    )

    random.shuffle(
        posts
    )

    total_posts = len(posts)

    # --------------------------------------------------------
    # Calculate split sizes
    # --------------------------------------------------------

    train_count = int(
        total_posts
        * TRAIN_RATIO
    )

    validation_count = int(
        total_posts
        * VALIDATION_RATIO
    )

    test_count = (
        total_posts
        - train_count
        - validation_count
    )

    # --------------------------------------------------------
    # Split post IDs
    # --------------------------------------------------------

    train_posts = set(
        posts[
            :train_count
        ]
    )

    validation_posts = set(
        posts[
            train_count:
            train_count
            + validation_count
        ]
    )

    test_posts = set(
        posts[
            train_count
            + validation_count:
        ]
    )

    print(
        "\nPost distribution:"
    )

    print(
        f"Training posts    : "
        f"{len(train_posts):,}"
    )

    print(
        f"Validation posts  : "
        f"{len(validation_posts):,}"
    )

    print(
        f"Test posts        : "
        f"{len(test_posts):,}"
    )

    # --------------------------------------------------------
    # Assign rows
    # --------------------------------------------------------

    train_df = df[
        df["post_id"]
        .isin(train_posts)
    ].copy()

    validation_df = df[
        df["post_id"]
        .isin(validation_posts)
    ].copy()

    test_df = df[
        df["post_id"]
        .isin(test_posts)
    ].copy()

    return (
        train_df,
        validation_df,
        test_df,
        train_posts,
        validation_posts,
        test_posts,
    )


# ============================================================
# CHECK SPLIT LEAKAGE
# ============================================================

def check_split_leakage(
    train_posts,
    validation_posts,
    test_posts,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "CHECKING POST-LEVEL LEAKAGE"
    )

    print(
        "=" * 70
    )

    train_validation_overlap = (
        train_posts
        & validation_posts
    )

    train_test_overlap = (
        train_posts
        & test_posts
    )

    validation_test_overlap = (
        validation_posts
        & test_posts
    )

    print(
        f"Train ∩ Validation : "
        f"{len(train_validation_overlap)}"
    )

    print(
        f"Train ∩ Test       : "
        f"{len(train_test_overlap)}"
    )

    print(
        f"Validation ∩ Test  : "
        f"{len(validation_test_overlap)}"
    )

    if (
        train_validation_overlap
        or train_test_overlap
        or validation_test_overlap
    ):

        raise RuntimeError(
            "POST-LEVEL DATA LEAKAGE DETECTED!"
        )

    print(
        "\nPost-level leakage check: PASS"
    )


# ============================================================
# ANALYZE SPLIT
# ============================================================

def analyze_split(
    name,
    split_df,
):

    print(
        "\n" + "-" * 70
    )

    print(
        f"{name.upper()} SPLIT"
    )

    print(
        "-" * 70
    )

    sentence_count = len(
        split_df
    )

    post_count = (
        split_df["post_id"]
        .nunique()
    )

    print(
        f"Sentences : "
        f"{sentence_count:,}"
    )

    print(
        f"Posts     : "
        f"{post_count:,}"
    )

    label_distribution = {}

    print(
        "\nLabel distribution:"
    )

    for label in DSM5_LABELS:

        positive = int(
            split_df[label]
            .sum()
        )

        negative = (
            sentence_count
            - positive
        )

        percentage = (
            positive
            / sentence_count
            * 100
            if sentence_count > 0
            else 0
        )

        label_distribution[label] = {
            "positive": positive,
            "negative": negative,
            "positive_percentage":
                round(
                    percentage,
                    4,
                ),
        }

        print(
            f"{label:<22} "
            f"positive={positive:>5,} "
            f"negative={negative:>5,} "
            f"positive%={percentage:>6.2f}%"
        )

    # --------------------------------------------------------
    # Number of labels per sentence
    # --------------------------------------------------------

    label_counts = (
        split_df[
            DSM5_LABELS
        ]
        .sum(axis=1)
    )

    zero_labels = int(
        (
            label_counts == 0
        ).sum()
    )

    single_label = int(
        (
            label_counts == 1
        ).sum()
    )

    multi_label = int(
        (
            label_counts > 1
        ).sum()
    )

    print(
        "\nLabel structure:"
    )

    print(
        f"Zero-label sentences : "
        f"{zero_labels:,}"
    )

    print(
        f"Single-label sentences : "
        f"{single_label:,}"
    )

    print(
        f"Multi-label sentences : "
        f"{multi_label:,}"
    )

    return {
        "sentences":
            sentence_count,
        "posts":
            post_count,
        "label_distribution":
            label_distribution,
        "zero_label_sentences":
            zero_labels,
        "single_label_sentences":
            single_label,
        "multi_label_sentences":
            multi_label,
    }


# ============================================================
# SAVE SPLITS
# ============================================================

def save_splits(
    train_df,
    validation_df,
    test_df,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SAVING DATASETS"
    )

    print(
        "=" * 70
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_file = (
        OUTPUT_DIR /
        "dsm5_train.csv"
    )

    validation_file = (
        OUTPUT_DIR /
        "dsm5_validation.csv"
    )

    test_file = (
        OUTPUT_DIR /
        "dsm5_test.csv"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    train_df.to_csv(
        train_file,
        index=False,
    )

    validation_df.to_csv(
        validation_file,
        index=False,
    )

    test_df.to_csv(
        test_file,
        index=False,
    )

    print(
        f"\nTraining file:"
        f"\n{train_file}"
    )

    print(
        f"\nValidation file:"
        f"\n{validation_file}"
    )

    print(
        f"\nTest file:"
        f"\n{test_file}"
    )

    return (
        train_file,
        validation_file,
        test_file,
    )


# ============================================================
# SAVE STATISTICS
# ============================================================

def save_statistics(
    train_stats,
    validation_stats,
    test_stats,
    total_sentences,
    total_posts,
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics = {

        "dataset":
            "MindAdapt-XAI DSM-5",

        "random_seed":
            RANDOM_SEED,

        "split_ratios": {
            "train":
                TRAIN_RATIO,
            "validation":
                VALIDATION_RATIO,
            "test":
                TEST_RATIO,
        },

        "total_sentences":
            total_sentences,

        "total_posts":
            total_posts,

        "train":
            train_stats,

        "validation":
            validation_stats,

        "test":
            test_stats,

        "leakage_prevention":
            "Post-level split using post_id",

        "models_using_split": [
            "RoBERTa",
            "DeBERTa-v3",
            "ModernBERT",
        ],
    }

    with open(
        SPLIT_STATISTICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4,
        )

    print(
        f"\nSplit statistics saved to:"
        f"\n{SPLIT_STATISTICS_FILE}"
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
        "DSM-5 Post-Level Dataset Split"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    validate_configuration()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_dataset(
        df
    )

    # --------------------------------------------------------
    # Create split
    # --------------------------------------------------------

    (
        train_df,
        validation_df,
        test_df,
        train_posts,
        validation_posts,
        test_posts,
    ) = create_post_level_split(
        df
    )

    # --------------------------------------------------------
    # Leakage check
    # --------------------------------------------------------

    check_split_leakage(
        train_posts,
        validation_posts,
        test_posts,
    )

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    train_stats = analyze_split(
        "Training",
        train_df,
    )

    validation_stats = analyze_split(
        "Validation",
        validation_df,
    )

    test_stats = analyze_split(
        "Test",
        test_df,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_splits(
        train_df,
        validation_df,
        test_df,
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    save_statistics(
        train_stats,
        validation_stats,
        test_stats,
        total_sentences=len(df),
        total_posts=df[
            "post_id"
        ].nunique(),
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 SPLIT COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nFinal sentence distribution:"
    )

    print(
        f"Training   : "
        f"{len(train_df):,} "
        f"({len(train_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Validation : "
        f"{len(validation_df):,} "
        f"({len(validation_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Test       : "
        f"{len(test_df):,} "
        f"({len(test_df) / len(df) * 100:.2f}%)"
    )

    print(
        "\nFinal post distribution:"
    )

    print(
        f"Training   : "
        f"{len(train_posts):,}"
    )

    print(
        f"Validation : "
        f"{len(validation_posts):,}"
    )

    print(
        f"Test       : "
        f"{len(test_posts):,}"
    )

    print(
        "\nRandom seed:"
        f" {RANDOM_SEED}"
    )

    print(
        "\nPost-level leakage prevention: PASS"
    )

    print(
        "\nThe same split will be used for:"
    )

    print(
        "  - RoBERTa"
    )

    print(
        "  - DeBERTa-v3"
    )

    print(
        "  - ModernBERT"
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