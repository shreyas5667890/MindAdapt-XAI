# ============================================================
# MindAdapt-XAI
# DAPT Dataset Tokenization
#
# Supports:
#   RoBERTa-base
#   DeBERTa-v3-base
#
# Input:
#   mentalreddit_train.jsonl
#   mentalreddit_validation.jsonl
#
# Output:
#   data/processed/tokenized/roberta/train
#   data/processed/tokenized/roberta/validation
#
#   data/processed/tokenized/deberta/train
#   data/processed/tokenized/deberta/validation
#
# ============================================================

import os

# ------------------------------------------------------------
# CPU THREAD CONTROL
# ------------------------------------------------------------

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# MODELS
# ============================================================

MODELS = {

    "roberta":
        "roberta-base",

    "deberta":
        "microsoft/deberta-v3-base",
}


# ============================================================
# INPUT DATA
# ============================================================

TRAIN_FILE = Path(
    "data/processed/Model_traning_data/"
    "mentalreddit_train.jsonl"
)

VALIDATION_FILE = Path(
    "data/processed/Model_traning_data/"
    "mentalreddit_validation.jsonl"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_BASE = Path(
    "data/processed/tokenized"
)


# ============================================================
# TOKENIZATION CONFIGURATION
# ============================================================

MAX_LENGTH = 512

BATCH_SIZE = 1000

NUM_PROC = 16


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI DAPT tokenization"
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "roberta",
            "deberta",
        ],
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "Maximum number of training "
            "examples to tokenize."
        ),
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=None,
        help=(
            "Maximum number of validation "
            "examples to tokenize."
        ),
    )

    parser.add_argument(
        "--num_proc",
        type=int,
        default=NUM_PROC,
        help="Number of CPU processes.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    model_id = MODELS[
        args.model
    ]

    print("\n" + "=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "DAPT Dataset Tokenization"
    )

    print("=" * 70)

    print(
        f"Model       : {args.model}"
    )

    print(
        f"HuggingFace : {model_id}"
    )

    print(
        f"Max length  : {MAX_LENGTH}"
    )

    print(
        f"Batch size  : {BATCH_SIZE}"
    )

    print(
        f"CPU processes: {args.num_proc}"
    )

    print("=" * 70)

    # ========================================================
    # CHECK INPUT FILES
    # ========================================================

    if not TRAIN_FILE.exists():

        raise FileNotFoundError(
            f"\nTraining file not found:\n"
            f"{TRAIN_FILE}"
        )

    if not VALIDATION_FILE.exists():

        raise FileNotFoundError(
            f"\nValidation file not found:\n"
            f"{VALIDATION_FILE}"
        )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print(
        "\nLoading tokenizer..."
    )

    # --------------------------------------------------------
    # DeBERTa-v3
    #
    # use_fast=False avoids the SentencePiece -> fast
    # tokenizer conversion problem you encountered earlier.
    # --------------------------------------------------------

    if args.model == "deberta":

        tokenizer = (
            AutoTokenizer.from_pretrained(
                model_id,
                use_fast=False,
            )
        )

    else:

        tokenizer = (
            AutoTokenizer.from_pretrained(
                model_id,
                use_fast=True,
            )
        )

    print(
        "Tokenizer loaded successfully."
    )

    print(
        f"Vocabulary size: "
        f"{len(tokenizer):,}"
    )

    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    output_dir = (
        OUTPUT_BASE
        / args.model
    )

    train_output = (
        output_dir
        / "train"
    )

    validation_output = (
        output_dir
        / "validation"
    )

    train_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # TRAIN DATA
    # ========================================================

    print(
        "\nLoading training JSONL..."
    )

    train_dataset = load_dataset(
        "json",
        data_files=str(
            TRAIN_FILE
        ),
        split="train",
    )

    print(
        f"Full training dataset: "
        f"{len(train_dataset):,}"
    )

    if (
        args.max_train_samples
        is not None
    ):

        count = min(
            args.max_train_samples,
            len(train_dataset),
        )

        train_dataset = (
            train_dataset.select(
                range(count)
            )
        )

    print(
        f"Training examples to tokenize: "
        f"{len(train_dataset):,}"
    )

    # ========================================================
    # TOKENIZATION FUNCTION
    # ========================================================

    def tokenize_batch(examples):

        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            return_special_tokens_mask=True,
        )

    # ========================================================
    # TOKENIZE TRAIN
    # ========================================================

    print(
        "\nTokenizing training dataset..."
    )

    tokenized_train = train_dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=BATCH_SIZE,
        num_proc=args.num_proc,
        remove_columns=[
            column
            for column in train_dataset.column_names
        ],
        desc=(
            f"Tokenizing {args.model} "
            "training data"
        ),
    )

    # ========================================================
    # SAVE TRAIN
    # ========================================================

    print(
        "\nSaving tokenized training dataset..."
    )

    tokenized_train.save_to_disk(
        str(train_output)
    )

    print(
        f"Saved to:\n"
        f"{train_output}"
    )

    # Free memory before validation
    del train_dataset
    del tokenized_train

    # ========================================================
    # VALIDATION DATA
    # ========================================================

    print(
        "\nLoading validation JSONL..."
    )

    validation_dataset = load_dataset(
        "json",
        data_files=str(
            VALIDATION_FILE
        ),
        split="train",
    )

    print(
        f"Full validation dataset: "
        f"{len(validation_dataset):,}"
    )

    if (
        args.max_validation_samples
        is not None
    ):

        count = min(
            args.max_validation_samples,
            len(validation_dataset),
        )

        validation_dataset = (
            validation_dataset.select(
                range(count)
            )
        )

    print(
        f"Validation examples to tokenize: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # TOKENIZE VALIDATION
    # ========================================================

    print(
        "\nTokenizing validation dataset..."
    )

    tokenized_validation = (
        validation_dataset.map(
            tokenize_batch,
            batched=True,
            batch_size=BATCH_SIZE,
            num_proc=args.num_proc,
            remove_columns=[
                column
                for column
                in validation_dataset.column_names
            ],
            desc=(
                f"Tokenizing {args.model} "
                "validation data"
            ),
        )
    )

    # ========================================================
    # SAVE VALIDATION
    # ========================================================

    print(
        "\nSaving tokenized validation dataset..."
    )

    tokenized_validation.save_to_disk(
        str(validation_output)
    )

    print(
        f"Saved to:\n"
        f"{validation_output}"
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "TOKENIZATION COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"Model:"
    )

    print(
        model_id
    )

    print(
        "\nTrain dataset:"
    )

    print(
        train_output
    )

    print(
        "\nValidation dataset:"
    )

    print(
        validation_output
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()