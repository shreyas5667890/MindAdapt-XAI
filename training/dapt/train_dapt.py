import argparse
import math
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


# ============================================================
# MindAdapt-XAI
# Domain-Adaptive Pretraining
#
# Supported models:
#   RoBERTa
#   DeBERTa-v3
#   ModernBERT
#
# Important:
#   Training uses dynamic MLM masking.
#   Validation uses deterministic MLM masking.
# ============================================================


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "modernbert": "answerdotai/ModernBERT-base",
}


# ============================================================
# PATHS
# ============================================================

TRAIN_FILE = (
    "data/processed/domain_adaptation/"
    "mentalreddit_train.jsonl"
)

VALIDATION_FILE = (
    "data/processed/domain_adaptation/"
    "mentalreddit_validation.jsonl"
)

OUTPUT_BASE = Path("models/dapt")


# ============================================================
# CONSTANTS
# ============================================================

MAX_LENGTH = 512

MLM_PROBABILITY = 0.15

TRAIN_BATCH_SIZE = 1

EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 16

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="MindAdapt-XAI Domain Adaptive Pretraining"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "roberta",
            "deberta",
            "modernbert",
        ],
        help="Model to use for DAPT",
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Maximum number of training examples",
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=1000,
        help="Maximum number of validation examples",
    )

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
        help="Number of training epochs",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Custom output directory",
    )

    return parser.parse_args()


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_information():

    print("\n" + "=" * 70)
    print("GPU INFORMATION")
    print("=" * 70)

    if torch.cuda.is_available():

        gpu_name = torch.cuda.get_device_name(0)

        total_memory = (
            torch.cuda.get_device_properties(0)
            .total_memory
            / (1024 ** 3)
        )

        allocated = (
            torch.cuda.memory_allocated(0)
            / (1024 ** 3)
        )

        reserved = (
            torch.cuda.memory_reserved(0)
            / (1024 ** 3)
        )

        print(f"GPU              : {gpu_name}")
        print(f"VRAM             : {total_memory:.2f} GB")
        print(f"Allocated memory : {allocated:.2f} GB")
        print(f"Reserved memory  : {reserved:.2f} GB")

    else:

        print("CUDA is NOT available.")

    print("=" * 70)


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_dataset(dataset, tokenizer):

    def tokenize_function(examples):

        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        batch_size=1000,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )

    return tokenized


# ============================================================
# FILTER SHORT EXAMPLES
# ============================================================

def filter_short_examples(dataset, tokenizer):

    """
    Remove examples that do not contain at least one
    usable content token after accounting for special tokens.
    """

    def valid_example(example):

        input_ids = example["input_ids"]

        special_mask = tokenizer.get_special_tokens_mask(
            input_ids,
            already_has_special_tokens=True,
        )

        valid_positions = [
            token_id
            for token_id, is_special in zip(
                input_ids,
                special_mask,
            )
            if not is_special
            and token_id != tokenizer.pad_token_id
        ]

        return len(valid_positions) >= 1

    before = len(dataset)

    dataset = dataset.filter(
        valid_example,
        desc="Filtering unusable examples",
    )

    after = len(dataset)

    print(
        f"Filtered examples: "
        f"{before - after:,}"
    )

    return dataset


# ============================================================
# DETERMINISTIC MLM VALIDATION COLLATOR
# ============================================================

class DeterministicMLMDataCollator:

    """
    Validation-only MLM collator.

    Unlike DataCollatorForLanguageModeling, this collator:

    1. Uses deterministic masking.
    2. Guarantees at least one masked token.
    3. Never produces an example with zero MLM targets.
    4. Makes validation results reproducible.
    """

    def __init__(
        self,
        tokenizer,
        mlm_probability=0.15,
    ):

        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability

    def __call__(self, examples):

        # ----------------------------------------------------
        # Pad examples
        # ----------------------------------------------------

        batch = self.tokenizer.pad(
            examples,
            return_tensors="pt",
        )

        input_ids = batch["input_ids"].clone()

        labels = input_ids.clone()

        # ----------------------------------------------------
        # Determine special-token positions
        # ----------------------------------------------------

        special_tokens_mask = torch.zeros_like(
            input_ids,
            dtype=torch.bool,
        )

        for row in range(input_ids.size(0)):

            tokens = input_ids[row].tolist()

            mask = self.tokenizer.get_special_tokens_mask(
                tokens,
                already_has_special_tokens=True,
            )

            special_tokens_mask[row] = torch.tensor(
                mask,
                dtype=torch.bool,
            )

        # ----------------------------------------------------
        # Ignore special tokens
        # ----------------------------------------------------

        labels[special_tokens_mask] = -100

        # ----------------------------------------------------
        # Ignore padding
        # ----------------------------------------------------

        if self.tokenizer.pad_token_id is not None:

            labels[
                input_ids == self.tokenizer.pad_token_id
            ] = -100

        # ----------------------------------------------------
        # Deterministic masking
        # ----------------------------------------------------

        for row in range(input_ids.size(0)):

            valid_positions = torch.where(
                labels[row] != -100
            )[0]

            if len(valid_positions) == 0:

                continue

            # Approximately 15% of valid tokens.
            # At least one token is always selected.
            num_to_mask = max(
                1,
                int(
                    len(valid_positions)
                    * self.mlm_probability
                ),
            )

            selected_positions = (
                valid_positions[:num_to_mask]
            )

            # Ignore every other position.
            labels[row, :] = -100

            # Preserve original token as target.
            labels[
                row,
                selected_positions
            ] = input_ids[
                row,
                selected_positions
            ]

            # Replace selected tokens with MASK.
            input_ids[
                row,
                selected_positions
            ] = self.tokenizer.mask_token_id

        batch["input_ids"] = input_ids

        batch["labels"] = labels

        return batch


# ============================================================
# CUSTOM TRAINER
# ============================================================

class DAPTTrainer(Trainer):

    """
    Custom Trainer allowing different MLM collators
    for training and validation.
    """

    def __init__(
        self,
        *args,
        train_collator=None,
        eval_collator=None,
        **kwargs,
    ):

        super().__init__(*args, **kwargs)

        self.train_collator = train_collator

        self.eval_collator = eval_collator

    def get_train_dataloader(self):

        self.data_collator = self.train_collator

        return super().get_train_dataloader()

    def get_eval_dataloader(
        self,
        eval_dataset=None,
    ):

        self.data_collator = self.eval_collator

        return super().get_eval_dataloader(
            eval_dataset
        )


# ============================================================
# PERPLEXITY
# ============================================================

def calculate_perplexity(loss):

    if loss is None:
        return None

    if not math.isfinite(loss):
        return None

    try:

        return math.exp(loss)

    except OverflowError:

        return None


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print("=" * 70)
    print("MindAdapt-XAI")
    print("Domain-Adaptive Pretraining")
    print("=" * 70)

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    print_gpu_information()

    cuda_available = torch.cuda.is_available()

    if not cuda_available:

        print(
            "\nWARNING: CUDA is unavailable."
        )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model_id = MODELS[args.model]

    print(f"\nSelected model: {args.model}")

    print(
        f"Hugging Face model: {model_id}"
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        output_dir = (
            OUTPUT_BASE / args.model
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("Loading model...")

    model = (
        AutoModelForMaskedLM.from_pretrained(
            model_id,
        )
    )

    # --------------------------------------------------------
    # GRADIENT CHECKPOINTING
    # --------------------------------------------------------

    model.gradient_checkpointing_enable()

    # --------------------------------------------------------
    # TRAINING DATASET
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    train_dataset = load_dataset(
        "json",
        data_files=TRAIN_FILE,
        split="train",
    )

    print(
        f"Full training dataset: "
        f"{len(train_dataset):,}"
    )

    if args.max_train_samples is not None:

        sample_count = min(
            args.max_train_samples,
            len(train_dataset),
        )

        train_dataset = (
            train_dataset.select(
                range(sample_count)
            )
        )

    print(
        f"Using training subset: "
        f"{len(train_dataset):,}"
    )

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    print("\nLoading validation dataset...")

    validation_dataset = load_dataset(
        "json",
        data_files=VALIDATION_FILE,
        split="train",
    )

    print(
        f"Full validation dataset: "
        f"{len(validation_dataset):,}"
    )

    if args.max_validation_samples is not None:

        validation_count = min(
            args.max_validation_samples,
            len(validation_dataset),
        )

        validation_dataset = (
            validation_dataset.select(
                range(validation_count)
            )
        )

    print(
        f"Using validation subset: "
        f"{len(validation_dataset):,}"
    )

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    print("\nTokenizing training data...")

    tokenized_train = tokenize_dataset(
        train_dataset,
        tokenizer,
    )

    print("\nTokenizing validation data...")

    tokenized_validation = tokenize_dataset(
        validation_dataset,
        tokenizer,
    )

    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    print(
        "\nChecking training examples..."
    )

    tokenized_train = filter_short_examples(
        tokenized_train,
        tokenizer,
    )

    print(
        "\nChecking validation examples..."
    )

    tokenized_validation = filter_short_examples(
        tokenized_validation,
        tokenizer,
    )

    # --------------------------------------------------------
    # TRAINING MLM COLLATOR
    # --------------------------------------------------------

    print(
        "\nCreating training MLM collator..."
    )

    train_collator = (
        DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    # --------------------------------------------------------
    # VALIDATION MLM COLLATOR
    # --------------------------------------------------------

    print(
        "Creating deterministic validation "
        "MLM collator..."
    )

    validation_collator = (
        DeterministicMLMDataCollator(
            tokenizer=tokenizer,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    # --------------------------------------------------------
    # TRAINING STEPS
    # --------------------------------------------------------

    effective_batch_size = (
        TRAIN_BATCH_SIZE
        * GRADIENT_ACCUMULATION_STEPS
    )

    updates_per_epoch = max(
        1,
        math.ceil(
            len(tokenized_train)
            / effective_batch_size
        ),
    )

    total_training_steps = max(
        1,
        math.ceil(
            updates_per_epoch
            * args.num_train_epochs
        ),
    )

    warmup_steps = max(
        1,
        int(
            total_training_steps
            * WARMUP_RATIO
        ),
    )

    # --------------------------------------------------------
    # TRAINING ARGUMENTS
    # --------------------------------------------------------

    print(
        "\nCreating training configuration..."
    )

    training_args = TrainingArguments(

        output_dir=str(output_dir),


        num_train_epochs=args.num_train_epochs,

        per_device_train_batch_size=(
            TRAIN_BATCH_SIZE
        ),

        per_device_eval_batch_size=(
            EVAL_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        learning_rate=args.learning_rate,

        weight_decay=WEIGHT_DECAY,

        warmup_steps=warmup_steps,

        # ----------------------------------------------------
        # IMPORTANT
        # ----------------------------------------------------
        #
        # We intentionally disable FP16 during this
        # diagnostic stage.
        #
        # Once the MLM pipeline is confirmed stable,
        # we can benchmark FP16 again.
        #
        fp16=False,

        gradient_checkpointing=True,

        logging_steps=10,

        eval_strategy="steps",

        eval_steps=100,

        save_strategy="steps",

        save_steps=100,

        save_total_limit=2,

        report_to="none",

        dataloader_num_workers=0,

        remove_unused_columns=False,

        optim="adamw_torch",

        max_grad_norm=MAX_GRAD_NORM,

        prediction_loss_only=True,
    )

    # --------------------------------------------------------
    # TRAINER
    # --------------------------------------------------------

    trainer = DAPTTrainer(

        model=model,

        args=training_args,

        train_dataset=tokenized_train,

        eval_dataset=tokenized_validation,

        processing_class=tokenizer,

        train_collator=train_collator,

        eval_collator=validation_collator,
    )

    # --------------------------------------------------------
    # CONFIGURATION DISPLAY
    # --------------------------------------------------------

    print()

    print("=" * 70)
    print("DAPT CONFIGURATION")
    print("=" * 70)

    print(
        f"Model                 : {args.model}"
    )

    print(
        f"Sequence length       : {MAX_LENGTH}"
    )

    print(
        f"Training examples     : "
        f"{len(tokenized_train):,}"
    )

    print(
        f"Validation examples   : "
        f"{len(tokenized_validation):,}"
    )

    print(
        f"Batch size             : "
        f"{TRAIN_BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation  : "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Effective batch size   : "
        f"{effective_batch_size}"
    )

    print(
        f"Learning rate          : "
        f"{args.learning_rate}"
    )

    print(
        f"MLM probability        : "
        f"{MLM_PROBABILITY * 100:.0f}%"
    )

    print(
        "FP16                   : False "
        "(diagnostic mode)"
    )

    print(
        "Gradient checkpointing : True"
    )

    print(
        f"Warmup steps           : "
        f"{warmup_steps}"
    )

    print(
        f"Total training steps   : "
        f"{total_training_steps}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # INITIAL VALIDATION
    # --------------------------------------------------------

    print(
        "\nRunning validation BEFORE training..."
    )

    initial_eval = trainer.evaluate()

    initial_loss = initial_eval.get(
        "eval_loss"
    )

    initial_perplexity = (
        calculate_perplexity(
            initial_loss
        )
    )

    print(
        "\nInitial validation results:"
    )

    print(initial_eval)

    if initial_perplexity is not None:

        print(
            f"Initial perplexity: "
            f"{initial_perplexity:.4f}"
        )

    else:

        print(
            "Initial perplexity: unavailable"
        )

    # --------------------------------------------------------
    # STOP IF INITIAL VALIDATION IS INVALID
    # --------------------------------------------------------

    if (
        initial_loss is None
        or not math.isfinite(initial_loss)
    ):

        print("\n" + "=" * 70)
        print("ERROR: INVALID INITIAL VALIDATION LOSS")
        print("=" * 70)

        print(
            "Validation loss is NaN or infinite "
            "BEFORE training."
        )

        print(
            "\nTraining has been stopped."
        )

        print(
            "This prevents wasting GPU time on "
            "an invalid DAPT configuration."
        )

        print("=" * 70)

        return

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print(
        "\nStarting DAPT training...\n"
    )

    train_result = trainer.train()

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print(
        "\nRunning final validation..."
    )

    eval_results = trainer.evaluate()

    final_loss = eval_results.get(
        "eval_loss"
    )

    final_perplexity = (
        calculate_perplexity(
            final_loss
        )
    )

    print(
        "\nFinal validation results:"
    )

    print(eval_results)

    if final_perplexity is not None:

        print(
            f"Final perplexity: "
            f"{final_perplexity:.4f}"
        )

    else:

        print(
            "Final perplexity: unavailable"
        )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    print(
        "\nSaving model..."
    )

    trainer.save_model(
        str(output_dir)
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DAPT TRAINING COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        "\nTraining metrics:"
    )

    print(
        train_result.metrics
    )

    print(
        "\nFinal validation metrics:"
    )

    print(
        eval_results
    )

    print(
        f"\nModel saved to:"
        f"\n{output_dir}"
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()