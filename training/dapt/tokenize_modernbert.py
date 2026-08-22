import shutil
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# MindAdapt-XAI
# ModernBERT Dataset Tokenization
# 1,000,000 Training Examples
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

TRAIN_OUTPUT = OUTPUT_BASE / "train"
VALIDATION_OUTPUT = OUTPUT_BASE / "validation"

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

MAX_LENGTH = 512

# Number of CPU processes
NUM_PROC = 16

# Examples processed per batch
BATCH_SIZE = 1000

# IMPORTANT:
# Only tokenize this many training examples
MAX_TRAIN_SAMPLES = 1_000_000


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("ModernBERT Dataset Tokenization")
    print("=" * 70)

    print(f"\nModel: {MODEL_ID}")
    print(f"Maximum sequence length: {MAX_LENGTH}")
    print(f"CPU processes: {NUM_PROC}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Training samples: {MAX_TRAIN_SAMPLES:,}")

    # ========================================================
    # DELETE EXISTING TOKENIZED DATA
    # ========================================================

    if OUTPUT_BASE.exists():

        print("\n" + "=" * 70)
        print("DELETING EXISTING MODERNBERT TOKENIZED DATA")
        print("=" * 70)

        print(f"\nDeleting:")
        print(OUTPUT_BASE)

        shutil.rmtree(OUTPUT_BASE)

        print("\nExisting ModernBERT tokenized data deleted.")

    else:

        print("\nNo existing ModernBERT tokenized dataset found.")

    # Recreate output directory
    OUTPUT_BASE.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # LOAD TOKENIZER
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING MODERNBERT TOKENIZER")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True,
    )

    print("\nTokenizer loaded successfully.")

    print(
        f"Vocabulary size: {len(tokenizer):,}"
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
    # LOAD TRAINING DATA
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING TRAINING DATASET")
    print("=" * 70)

    train_dataset = load_dataset(
        "json",
        data_files=TRAIN_FILE,
        split="train",
    )

    total_train = len(train_dataset)

    print(
        f"\nTotal training examples available: "
        f"{total_train:,}"
    )

    # ========================================================
    # SELECT 1,000,000 EXAMPLES
    # ========================================================

    if total_train > MAX_TRAIN_SAMPLES:

        print(
            f"\nSelecting first "
            f"{MAX_TRAIN_SAMPLES:,} examples..."
        )

        train_dataset = train_dataset.select(
            range(MAX_TRAIN_SAMPLES)
        )

    else:

        print(
            "\nDataset contains fewer than "
            f"{MAX_TRAIN_SAMPLES:,} examples."
        )

        print(
            "Using the complete training dataset."
        )

    print(
        f"\nTraining examples selected: "
        f"{len(train_dataset):,}"
    )

    # ========================================================
    # TOKENIZE TRAINING DATA
    # ========================================================

    print("\n" + "=" * 70)
    print("TOKENIZING TRAINING DATA")
    print("=" * 70)

    print(
        f"\nTokenizing {len(train_dataset):,} examples..."
    )

    print(
        "\nThis may take some time depending on CPU speed."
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

    # ========================================================
    # SAVE TRAINING DATA
    # ========================================================

    print(
        "\nSaving tokenized training dataset..."
    )

    tokenized_train.save_to_disk(
        str(TRAIN_OUTPUT)
    )

    print(
        f"\nTraining dataset saved to:"
        f"\n{TRAIN_OUTPUT}"
    )

    # Free memory
    del train_dataset
    del tokenized_train

    # ========================================================
    # LOAD VALIDATION DATASET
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
        f"\nValidation examples: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # TOKENIZE VALIDATION DATA
    # ========================================================

    print("\n" + "=" * 70)
    print("TOKENIZING VALIDATION DATA")
    print("=" * 70)

    tokenized_validation = validation_dataset.map(
        tokenize_function,
        batched=True,
        batch_size=BATCH_SIZE,
        num_proc=NUM_PROC,
        remove_columns=validation_dataset.column_names,
        desc="Tokenizing ModernBERT validation data",
    )

    print(
        "\nValidation tokenization completed."
    )

    print(
        f"Tokenized validation examples: "
        f"{len(tokenized_validation):,}"
    )

    # ========================================================
    # SAVE VALIDATION DATA
    # ========================================================

    print(
        "\nSaving tokenized validation dataset..."
    )

    tokenized_validation.save_to_disk(
        str(VALIDATION_OUTPUT)
    )

    print(
        f"\nValidation dataset saved to:"
        f"\n{VALIDATION_OUTPUT}"
    )

    # ========================================================
    # FINAL CHECK
    # ========================================================

    print("\n" + "=" * 70)
    print("MODERNBERT TOKENIZATION COMPLETED")
    print("=" * 70)

    print("\nTraining:")
    print(
        f"  Examples: {MAX_TRAIN_SAMPLES:,}"
    )

    print(
        f"  Location: {TRAIN_OUTPUT}"
    )

    print("\nValidation:")
    print(
        f"  Examples: {len(validation_dataset):,}"
    )

    print(
        f"  Location: {VALIDATION_OUTPUT}"
    )

    print("\nModernBERT tokenized dataset is ready for DAPT.")

    print("\n" + "=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()