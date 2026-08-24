import json
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer


# ============================================================
# MindAdapt-XAI
# Depression Severity Tokenization
#
# Models:
#   1. RoBERTa
#   2. DeBERTa-v3
#   3. ModernBERT
#
# Same train/validation/test split is used for all models.
# Original CSV datasets are NOT modified.
# ============================================================


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "data/downstream/depression_severity"
)

PROCESSED_DIR = (
    BASE_DIR / "processed"
)

OUTPUT_DIR = (
    BASE_DIR / "tokenized"
)

RESULTS_DIR = Path(
    "results/downstream_analysis/depression_severity"
)


# ============================================================
# DATA FILES
# ============================================================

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


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {

    "roberta": (
        "roberta-base"
    ),

    "deberta": (
        "microsoft/deberta-v3-base"
    ),

    "modernbert": (
        "answerdotai/ModernBERT-base"
    ),
}


MAX_LENGTH = 512

RANDOM_SEED = 42


# ============================================================
# LABEL MAPPING
# ============================================================

LABEL_MAPPING = {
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


def load_csv(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    import pandas as pd

    df = pd.read_csv(
        path
    )

    required = [
        "text",
        "severity_id",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path}: "
            f"{missing}"
        )

    return df


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_dataset(
    df,
    tokenizer,
):

    dataset = Dataset.from_pandas(
        df[
            [
                "text",
                "severity_id",
            ]
        ],
        preserve_index=False,
    )

    def tokenize_batch(batch):

        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

        encoded["labels"] = (
            batch["severity_id"]
        )

        return encoded

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        desc="Tokenizing",
    )

    # Keep only model-required columns.
    keep_columns = [
        "input_ids",
        "attention_mask",
        "labels",
    ]

    if (
        "token_type_ids"
        in tokenized.column_names
    ):

        # DeBERTa may provide this depending
        # on tokenizer configuration.
        keep_columns.append(
            "token_type_ids"
        )

    remove_columns = [
        column
        for column
        in tokenized.column_names
        if column not in keep_columns
    ]

    if remove_columns:

        tokenized = tokenized.remove_columns(
            remove_columns
        )

    return tokenized


# ============================================================
# TOKENIZATION STATISTICS
# ============================================================

def calculate_statistics(
    df,
    tokenized_train,
    tokenized_validation,
    tokenized_test,
):

    statistics = {

        "train_examples": len(
            tokenized_train
        ),

        "validation_examples": len(
            tokenized_validation
        ),

        "test_examples": len(
            tokenized_test
        ),

        "total_examples": (
            len(tokenized_train)
            + len(tokenized_validation)
            + len(tokenized_test)
        ),

        "max_sequence_length": (
            MAX_LENGTH
        ),

        "label_distribution": {},
    }

    for label, label_id in LABEL_MAPPING.items():

        statistics[
            "label_distribution"
        ][label] = {

            "id": label_id,

            "total": int(
                (
                    df["severity_id"]
                    == label_id
                ).sum()
            ),

        }

    # --------------------------------------------------------
    # Token length statistics
    # --------------------------------------------------------

    for split_name, tokenized in [
        (
            "train",
            tokenized_train,
        ),
        (
            "validation",
            tokenized_validation,
        ),
        (
            "test",
            tokenized_test,
        ),
    ]:

        lengths = []

        for ids in tokenized[
            "input_ids"
        ]:

            # Count non-padding tokens.
            pad_id = (
                tokenized.features[
                    "input_ids"
                ].feature
                if False
                else None
            )

            lengths.append(
                len(ids)
            )

        statistics[
            f"{split_name}_sequence_length"
        ] = {

            "examples": len(
                lengths
            ),

            "max": max(
                lengths
            )
            if lengths
            else 0,

            "fixed_length": (
                MAX_LENGTH
            ),
        }

    return statistics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Depression Severity Tokenization"
    )
    print("=" * 70)

    print(
        "\nConfiguration:"
    )

    print(
        f"Maximum sequence length: "
        f"{MAX_LENGTH}"
    )

    print(
        f"Random seed: "
        f"{RANDOM_SEED}"
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load processed datasets
    # --------------------------------------------------------

    print_section(
        "LOADING VALIDATED DATASETS"
    )

    train_df = load_csv(
        TRAIN_FILE
    )

    validation_df = load_csv(
        VALIDATION_FILE
    )

    test_df = load_csv(
        TEST_FILE
    )

    print(
        f"Train:"
        f" {len(train_df):,}"
    )

    print(
        f"Validation:"
        f" {len(validation_df):,}"
    )

    print(
        f"Test:"
        f" {len(test_df):,}"
    )

    # --------------------------------------------------------
    # Verify label values
    # --------------------------------------------------------

    for name, df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        invalid = (
            ~df["severity_id"]
            .isin(
                LABEL_MAPPING.values()
            )
        )

        if invalid.any():

            raise ValueError(
                f"Invalid severity IDs "
                f"found in {name}."
            )

    # --------------------------------------------------------
    # Process each model
    # --------------------------------------------------------

    all_statistics = {}

    for model_name, model_checkpoint in (
        MODELS.items()
    ):

        print_section(
            f"PROCESSING MODEL: "
            f"{model_name.upper()}"
        )

        print(
            f"Checkpoint:"
            f" {model_checkpoint}"
        )

        print(
            "\nLoading tokenizer..."
        )

        tokenizer = (
            AutoTokenizer.from_pretrained(
                model_checkpoint,
                use_fast=True,
            )
        )

        print(
            f"Tokenizer:"
            f" {tokenizer.__class__.__name__}"
        )

        # ----------------------------------------------------
        # Tokenize splits
        # ----------------------------------------------------

        print(
            "\nTokenizing train..."
        )

        tokenized_train = (
            tokenize_dataset(
                train_df,
                tokenizer,
            )
        )

        print(
            "\nTokenizing validation..."
        )

        tokenized_validation = (
            tokenize_dataset(
                validation_df,
                tokenizer,
            )
        )

        print(
            "\nTokenizing test..."
        )

        tokenized_test = (
            tokenize_dataset(
                test_df,
                tokenizer,
            )
        )

        # ----------------------------------------------------
        # Output directory
        # ----------------------------------------------------

        model_output_dir = (
            OUTPUT_DIR
            / model_name
        )

        model_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Save datasets
        # ----------------------------------------------------

        print(
            "\nSaving tokenized datasets..."
        )

        tokenized_train.save_to_disk(
            str(
                model_output_dir
                / "train"
            )
        )

        tokenized_validation.save_to_disk(
            str(
                model_output_dir
                / "validation"
            )
        )

        tokenized_test.save_to_disk(
            str(
                model_output_dir
                / "test"
            )
        )

        # ----------------------------------------------------
        # Save tokenizer
        # ----------------------------------------------------

        tokenizer.save_pretrained(
            str(
                model_output_dir
            )
        )

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        statistics = (
            calculate_statistics(
                train_df,
                tokenized_train,
                tokenized_validation,
                tokenized_test,
            )
        )

        statistics[
            "model"
        ] = model_name

        statistics[
            "checkpoint"
        ] = model_checkpoint

        statistics[
            "tokenizer_class"
        ] = (
            tokenizer.__class__.__name__
        )

        statistics[
            "max_length"
        ] = MAX_LENGTH

        all_statistics[
            model_name
        ] = statistics

        print(
            "\nModel tokenization complete:"
        )

        print(
            f"  Train      : "
            f"{len(tokenized_train):,}"
        )

        print(
            f"  Validation : "
            f"{len(tokenized_validation):,}"
        )

        print(
            f"  Test       : "
            f"{len(tokenized_test):,}"
        )

        print(
            f"  Output     : "
            f"{model_output_dir}"
        )

    # ========================================================
    # SAVE GLOBAL STATISTICS
    # ========================================================

    statistics_path = (
        OUTPUT_DIR
        / "tokenization_statistics.json"
    )

    with open(
        statistics_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "project": (
                    "MindAdapt-XAI"
                ),
                "task": (
                    "Depression Severity"
                ),
                "max_sequence_length": (
                    MAX_LENGTH
                ),
                "label_mapping": (
                    LABEL_MAPPING
                ),
                "same_downstream_split": True,
                "models": (
                    all_statistics
                ),
            },
            f,
            indent=2,
        )

    # ========================================================
    # FINAL
    # ========================================================

    print_section(
        "DEPRESSION SEVERITY TOKENIZATION COMPLETE"
    )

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
        f"  {OUTPUT_DIR}"
    )

    print(
        "\nTokenization statistics:"
    )

    print(
        f"  {statistics_path}"
    )

    print(
        "\nOriginal CSV datasets "
        "were not modified."
    )

    print("=" * 70)


if __name__ == "__main__":

    main()