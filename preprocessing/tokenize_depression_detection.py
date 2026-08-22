import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer


# ============================================================
# MindAdapt-XAI
# Depression Detection Tokenization
#
# Same train / validation / test split is used for:
#   1. RoBERTa
#   2. DeBERTa-v3
#   3. ModernBERT
#
# Sequence length:
#   512 tokens
#
# IMPORTANT:
# Original CSV datasets are NOT modified.
# ============================================================


# ============================================================
# MODELS
# ============================================================

MODELS = {
    "roberta": "roberta-base",

    "deberta": "microsoft/deberta-v3-base",

    "modernbert": "answerdotai/ModernBERT-base",
}


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "data/downstream/depression_detection"
)

PROCESSED_DIR = (
    BASE_DIR / "processed"
)

TOKENIZED_DIR = (
    BASE_DIR / "tokenized"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_detection"
)


# ============================================================
# INPUT FILES
# ============================================================

TRAIN_FILE = (
    PROCESSED_DIR /
    "depression_detection_train.csv"
)

VALIDATION_FILE = (
    PROCESSED_DIR /
    "depression_detection_validation.csv"
)

TEST_FILE = (
    PROCESSED_DIR /
    "depression_detection_test.csv"
)


# ============================================================
# OUTPUT
# ============================================================

STATISTICS_FILE = (
    TOKENIZED_DIR /
    "tokenization_statistics.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_LENGTH = 512

TEXT_COLUMN = "text"

LABEL_COLUMN = "label"

SEED = 42

TOKENIZATION_BATCH_SIZE = 1000


# ============================================================
# PRINTING
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD CSV
# ============================================================

def load_split(
    file_path,
    split_name,
):

    print(
        f"\nLoading {split_name} dataset..."
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n"
            f"{file_path}"
        )

    dataset = Dataset.from_csv(
        str(file_path)
    )

    print(
        f"{split_name.capitalize()} records:"
        f" {len(dataset):,}"
    )

    # --------------------------------------------------------
    # Verify required columns
    # --------------------------------------------------------

    required_columns = [
        TEXT_COLUMN,
        LABEL_COLUMN,
    ]

    for column in required_columns:

        if column not in dataset.column_names:

            raise ValueError(
                f"Required column "
                f"'{column}' not found in "
                f"{file_path}\n"
                f"Available columns: "
                f"{dataset.column_names}"
            )

    return dataset


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_dataset(
    dataset,
    tokenizer,
    split_name,
):

    print(
        f"\nTokenizing {split_name}..."
    )

    def tokenize_batch(examples):

        return tokenizer(
            examples[TEXT_COLUMN],

            truncation=True,

            max_length=MAX_LENGTH,

            padding=False,

            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(
        tokenize_batch,

        batched=True,

        batch_size=TOKENIZATION_BATCH_SIZE,

        desc=(
            f"Tokenizing {split_name}"
        ),

        remove_columns=[
            TEXT_COLUMN,
            "source_dataset",
            "source_file",
        ],

        load_from_cache_file=False,
    )

    # --------------------------------------------------------
    # Keep label
    # --------------------------------------------------------

    if LABEL_COLUMN not in tokenized.column_names:

        raise ValueError(
            "Label column disappeared "
            "during tokenization."
        )

    # --------------------------------------------------------
    # Set label type
    # --------------------------------------------------------

    tokenized = tokenized.cast_column(
        LABEL_COLUMN,
        tokenized.features[
            LABEL_COLUMN
        ],
    )

    return tokenized


# ============================================================
# TOKEN STATISTICS
# ============================================================

def calculate_token_statistics(
    dataset,
    tokenizer,
    split_name,
):

    print(
        f"\nAnalyzing token lengths:"
        f" {split_name}"
    )

    lengths = []

    for example in dataset:

        input_ids = example[
            "input_ids"
        ]

        lengths.append(
            len(input_ids)
        )

    if not lengths:

        return {
            "records": 0,
            "average_tokens": 0,
            "median_tokens": 0,
            "minimum_tokens": 0,
            "maximum_tokens": 0,
            "p90_tokens": 0,
            "p95_tokens": 0,
            "p99_tokens": 0,
            "truncated_at_max_length": 0,
            "truncated_percentage": 0,
        }

    lengths_array = np.array(
        lengths
    )

    # --------------------------------------------------------
    # NOTE:
    # A sequence reaching exactly 512 tokens is treated as
    # potentially truncated.
    # --------------------------------------------------------

    truncated_count = int(
        np.sum(
            lengths_array
            >= MAX_LENGTH
        )
    )

    statistics = {

        "records":
            int(len(lengths)),

        "average_tokens":
            round(
                float(
                    np.mean(
                        lengths_array
                    )
                ),
                2,
            ),

        "median_tokens":
            round(
                float(
                    np.median(
                        lengths_array
                    )
                ),
                2,
            ),

        "minimum_tokens":
            int(
                np.min(
                    lengths_array
                )
            ),

        "maximum_tokens":
            int(
                np.max(
                    lengths_array
                )
            ),

        "p90_tokens":
            round(
                float(
                    np.percentile(
                        lengths_array,
                        90,
                    )
                ),
                2,
            ),

        "p95_tokens":
            round(
                float(
                    np.percentile(
                        lengths_array,
                        95,
                    )
                ),
                2,
            ),

        "p99_tokens":
            round(
                float(
                    np.percentile(
                        lengths_array,
                        99,
                    )
                ),
                2,
            ),

        "truncated_at_max_length":
            truncated_count,

        "truncated_percentage":
            round(
                truncated_count
                / len(lengths)
                * 100,
                4,
            ),
    }

    print(
        f"Average tokens:"
        f" {statistics['average_tokens']}"
    )

    print(
        f"Median tokens:"
        f" {statistics['median_tokens']}"
    )

    print(
        f"P95 tokens:"
        f" {statistics['p95_tokens']}"
    )

    print(
        f"P99 tokens:"
        f" {statistics['p99_tokens']}"
    )

    print(
        f"Maximum tokens:"
        f" {statistics['maximum_tokens']}"
    )

    print(
        f"At 512 tokens:"
        f" {statistics['truncated_at_max_length']:,}"
        f" ({statistics['truncated_percentage']:.2f}%)"
    )

    return statistics


# ============================================================
# LABEL STATISTICS
# ============================================================

def calculate_label_statistics(
    dataset
):

    labels = dataset[
        LABEL_COLUMN
    ]

    label_array = np.array(
        labels
    )

    negative = int(
        np.sum(
            label_array == 0
        )
    )

    positive = int(
        np.sum(
            label_array == 1
        )
    )

    return {
        "non_depressed": negative,
        "depressed": positive,
        "total": len(label_array),
    }


# ============================================================
# VERIFY SPLIT ORDER
# ============================================================

def verify_split_integrity(
    original_dataset,
    tokenized_dataset,
    split_name,
):

    print(
        f"\nChecking {split_name} "
        f"integrity..."
    )

    if len(
        original_dataset
    ) != len(
        tokenized_dataset
    ):

        raise RuntimeError(
            f"{split_name} record count "
            f"changed during tokenization."
        )

    original_labels = np.array(
        original_dataset[
            LABEL_COLUMN
        ]
    )

    tokenized_labels = np.array(
        tokenized_dataset[
            LABEL_COLUMN
        ]
    )

    if not np.array_equal(
        original_labels,
        tokenized_labels,
    ):

        raise RuntimeError(
            f"{split_name} labels changed "
            f"during tokenization."
        )

    print(
        f"{split_name.capitalize()} integrity: PASS"
    )


# ============================================================
# SAVE DATASET
# ============================================================

def save_tokenized_dataset(
    dataset,
    model_name,
    split_name,
):

    output_path = (
        TOKENIZED_DIR
        / model_name
        / split_name
    )

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\nSaving {model_name} "
        f"{split_name}..."
    )

    dataset.save_to_disk(
        str(output_path)
    )

    print(
        f"Saved to:"
        f"\n{output_path}"
    )

    return output_path


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Depression Detection Tokenization"
    )
    print("=" * 70)

    print(
        "\nConfiguration:"
    )

    print(
        f"Sequence length : "
        f"{MAX_LENGTH}"
    )

    print(
        f"Random seed     : "
        f"{SEED}"
    )

    print(
        f"Models          : "
        f"{len(MODELS)}"
    )

    print(
        "\nModels:"
    )

    for name, model_id in (
        MODELS.items()
    ):

        print(
            f"  {name:<12} -> "
            f"{model_id}"
        )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    TOKENIZED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load original splits
    # --------------------------------------------------------

    print_section(
        "LOADING PROCESSED DATASETS"
    )

    train_dataset = load_split(
        TRAIN_FILE,
        "train",
    )

    validation_dataset = load_split(
        VALIDATION_FILE,
        "validation",
    )

    test_dataset = load_split(
        TEST_FILE,
        "test",
    )

    # --------------------------------------------------------
    # Expected sizes
    # --------------------------------------------------------

    expected_sizes = {
        "train":
            len(train_dataset),

        "validation":
            len(validation_dataset),

        "test":
            len(test_dataset),
    }

    print_section(
        "DATASET SUMMARY"
    )

    print(
        f"Training:"
        f" {expected_sizes['train']:,}"
    )

    print(
        f"Validation:"
        f" {expected_sizes['validation']:,}"
    )

    print(
        f"Test:"
        f" {expected_sizes['test']:,}"
    )

    # --------------------------------------------------------
    # Statistics container
    # --------------------------------------------------------

    all_statistics = {

        "project":
            "MindAdapt-XAI",

        "task":
            "Depression Detection",

        "sequence_length":
            MAX_LENGTH,

        "random_seed":
            SEED,

        "dataset_sizes":
            expected_sizes,

        "models": {},
    }

    # --------------------------------------------------------
    # Process each model
    # --------------------------------------------------------

    for model_name, model_id in (
        MODELS.items()
    ):

        print_section(
            f"MODEL: "
            f"{model_name.upper()}"
        )

        print(
            f"Loading tokenizer:"
            f" {model_id}"
        )

        tokenizer = (
            AutoTokenizer.from_pretrained(
                model_id,
                use_fast=True,
            )
        )

        # ----------------------------------------------------
        # Tokenize train
        # ----------------------------------------------------

        tokenized_train = tokenize_dataset(
            train_dataset,
            tokenizer,
            "train",
        )

        # ----------------------------------------------------
        # Tokenize validation
        # ----------------------------------------------------

        tokenized_validation = (
            tokenize_dataset(
                validation_dataset,
                tokenizer,
                "validation",
            )
        )

        # ----------------------------------------------------
        # Tokenize test
        # ----------------------------------------------------

        tokenized_test = tokenize_dataset(
            test_dataset,
            tokenizer,
            "test",
        )

        # ----------------------------------------------------
        # Integrity checks
        # ----------------------------------------------------

        verify_split_integrity(
            train_dataset,
            tokenized_train,
            "train",
        )

        verify_split_integrity(
            validation_dataset,
            tokenized_validation,
            "validation",
        )

        verify_split_integrity(
            test_dataset,
            tokenized_test,
            "test",
        )

        # ----------------------------------------------------
        # Token statistics
        # ----------------------------------------------------

        train_stats = (
            calculate_token_statistics(
                tokenized_train,
                tokenizer,
                "train",
            )
        )

        validation_stats = (
            calculate_token_statistics(
                tokenized_validation,
                tokenizer,
                "validation",
            )
        )

        test_stats = (
            calculate_token_statistics(
                tokenized_test,
                tokenizer,
                "test",
            )
        )

        # ----------------------------------------------------
        # Label statistics
        # ----------------------------------------------------

        label_stats = {

            "train":
                calculate_label_statistics(
                    tokenized_train
                ),

            "validation":
                calculate_label_statistics(
                    tokenized_validation
                ),

            "test":
                calculate_label_statistics(
                    tokenized_test
                ),
        }

        # ----------------------------------------------------
        # Save datasets
        # ----------------------------------------------------

        train_output = (
            save_tokenized_dataset(
                tokenized_train,
                model_name,
                "train",
            )
        )

        validation_output = (
            save_tokenized_dataset(
                tokenized_validation,
                model_name,
                "validation",
            )
        )

        test_output = (
            save_tokenized_dataset(
                tokenized_test,
                model_name,
                "test",
            )
        )

        # ----------------------------------------------------
        # Save tokenizer
        # ----------------------------------------------------

        tokenizer_output = (
            TOKENIZED_DIR
            / model_name
            / "tokenizer"
        )

        tokenizer_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        tokenizer.save_pretrained(
            str(tokenizer_output)
        )

        # ----------------------------------------------------
        # Save model statistics
        # ----------------------------------------------------

        all_statistics[
            "models"
        ][model_name] = {

            "huggingface_model":
                model_id,

            "tokenizer_class":
                tokenizer.__class__.__name__,

            "vocabulary_size":
                len(tokenizer),

            "train":
                train_stats,

            "validation":
                validation_stats,

            "test":
                test_stats,

            "label_statistics":
                label_stats,

            "output_paths": {

                "train":
                    str(
                        train_output
                    ),

                "validation":
                    str(
                        validation_output
                    ),

                "test":
                    str(
                        test_output
                    ),

                "tokenizer":
                    str(
                        tokenizer_output
                    ),
            },
        }

        print_section(
            f"{model_name.upper()} TOKENIZATION COMPLETE"
        )

        print(
            f"Train:"
            f" {len(tokenized_train):,}"
        )

        print(
            f"Validation:"
            f" {len(tokenized_validation):,}"
        )

        print(
            f"Test:"
            f" {len(tokenized_test):,}"
        )

    # --------------------------------------------------------
    # Save statistics
    # --------------------------------------------------------

    with open(
        STATISTICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_statistics,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "DEPRESSION DETECTION TOKENIZATION COMPLETE"
    )
    print("=" * 70)

    print(
        "\nModels processed:"
    )

    print(
        "  ✓ RoBERTa"
    )

    print(
        "  ✓ DeBERTa-v3"
    )

    print(
        "  ✓ ModernBERT"
    )

    print(
        f"\nSequence length:"
        f" {MAX_LENGTH} tokens"
    )

    print(
        "\nSame downstream split used "
        "for all three models."
    )

    print(
        "\nTokenized datasets saved under:"
    )

    print(
        TOKENIZED_DIR
    )

    print(
        "\nTokenization statistics:"
    )

    print(
        STATISTICS_FILE
    )

    print(
        "\nOriginal CSV datasets were "
        "not modified."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()