import os
from pathlib import Path

from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer


# ============================================================
# MindAdapt-XAI
# ModernBERT Dataset Tokenization
# ============================================================

MODEL_ID = "answerdotai/ModernBERT-base"

# ------------------------------------------------------------
# INPUT DATA
# ------------------------------------------------------------

TRAIN_FILE = (
    "data/processed/Model_traning_data/"
    "mentalreddit_train.jsonl"
)

VALIDATION_FILE = (
    "data/processed/Model_traning_data/"
    "mentalreddit_validation.jsonl"
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

OUTPUT_BASE = Path(
    "data/processed/tokenized/modernbert"
)

TRAIN_OUTPUT = (
    OUTPUT_BASE / "train"
)

VALIDATION_OUTPUT = (
    OUTPUT_BASE / "validation"
)

# ------------------------------------------------------------
# TOKENIZATION
# ------------------------------------------------------------

MAX_LENGTH = 512

# Number of CPU processes.
# Start with 4 on your college PC.
NUM_PROC = 16

# Number of examples processed by each map call.
BATCH_SIZE = 1000


# ============================================================
# TOKENIZER
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("ModernBERT Dataset Tokenization")
    print("=" * 70)

    print(
        f"\nModel: {MODEL_ID}"
    )

    print(
        f"Maximum sequence length: {MAX_LENGTH}"
    )

    print(
        f"CPU processes: {NUM_PROC}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    # --------------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------------

    OUTPUT_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print("\nLoading ModernBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True,
    )

    print("Tokenizer loaded successfully.")

    print(
        f"Vocabulary size: "
        f"{len(tokenizer):,}"
    )

    # ========================================================
    # TOKENIZATION FUNCTION
    # ========================================================

    def tokenize_function(examples):

        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            return_special_tokens_mask=True,
        )

    # ========================================================
    # TRAIN DATASET
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING TRAINING DATASET")
    print("=" * 70)

    train_dataset = load_dataset(
        "json",
        data_files=TRAIN_FILE,
        split="train",
    )

    print(
        f"Training examples: "
        f"{len(train_dataset):,}"
    )

    # ========================================================
    # TOKENIZE TRAINING DATA
    # ========================================================

    if TRAIN_OUTPUT.exists():

        print(
            "\nWARNING:"
            "\nTokenized training dataset already exists:"
        )

        print(
            TRAIN_OUTPUT
        )

        print(
            "\nSkipping training tokenization."
        )

    else:

        print("\nTokenizing ENTIRE training dataset...")

        print(
            "\nThis may take a considerable amount of time."
        )

        tokenized_train = train_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=BATCH_SIZE,
            num_proc=NUM_PROC,
            remove_columns=train_dataset.column_names,
            desc="Tokenizing ModernBERT training data",
        )

        print(
            "\nTraining tokenization completed."
        )

        print(
            f"Tokenized training examples: "
            f"{len(tokenized_train):,}"
        )

        print(
            "\nSaving tokenized training dataset..."
        )

        tokenized_train.save_to_disk(
            str(TRAIN_OUTPUT)
        )

        print(
            f"Saved to:\n{TRAIN_OUTPUT}"
        )

        # Free memory
        del tokenized_train

    # ========================================================
    # VALIDATION DATASET
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING VALIDATION DATASET")
    print("=" * 70)

    validation_dataset = load_dataset(
        "json",
        data_files=VALIDATION_FILE,
        split="train",
    )

    print(
        f"Validation examples: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # TOKENIZE VALIDATION DATA
    # ========================================================

    if VALIDATION_OUTPUT.exists():

        print(
            "\nWARNING:"
            "\nTokenized validation dataset already exists:"
        )

        print(
            VALIDATION_OUTPUT
        )

        print(
            "\nSkipping validation tokenization."
        )

    else:

        print(
            "\nTokenizing ENTIRE validation dataset..."
        )

        tokenized_validation = (
            validation_dataset.map(
                tokenize_function,
                batched=True,
                batch_size=BATCH_SIZE,
                num_proc=NUM_PROC,
                remove_columns=(
                    validation_dataset.column_names
                ),
                desc=(
                    "Tokenizing ModernBERT validation data"
                ),
            )
        )

        print(
            "\nValidation tokenization completed."
        )

        print(
            f"Tokenized validation examples: "
            f"{len(tokenized_validation):,}"
        )

        print(
            "\nSaving tokenized validation dataset..."
        )

        tokenized_validation.save_to_disk(
            str(VALIDATION_OUTPUT)
        )

        print(
            f"Saved to:\n{VALIDATION_OUTPUT}"
        )

        del tokenized_validation

    # ========================================================
    # FINAL CHECK
    # ========================================================

    print("\n" + "=" * 70)
    print("TOKENIZATION COMPLETED")
    print("=" * 70)

    print(
        "\nModernBERT tokenized datasets:"
    )

    print(
        f"\nTRAIN:"
        f"\n{TRAIN_OUTPUT}"
    )

    print(
        f"\nVALIDATION:"
        f"\n{VALIDATION_OUTPUT}"
    )

    print(
        "\nYou can now load these datasets directly"
        "\nfor DAPT without tokenizing again."
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()