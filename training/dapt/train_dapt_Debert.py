import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    AutoConfig,
    set_seed,
)


# ============================================================
# MindAdapt-XAI
# ============================================================
# Domain-Adaptive Pretraining
#
# PRE-TOKENIZED DATASET VERSION
#
# Comparative encoder architectures:
#
#   RoBERTa       -> established baseline
#   DeBERTa-v3    -> modern alternative
#   ModernBERT    -> newer encoder architecture
#
# DAPT:
#
#   MentalReddit
#        |
#        v
#   Pre-tokenization
#        |
#        v
#   MLM-based DAPT
#        |
#        v
#   Domain-adapted encoder
#
# IMPORTANT:
#
# The dataset must already be tokenized.
#
# This script does NOT tokenize text.
#
# Expected dataset columns:
#
#   input_ids
#   attention_mask
#
# Optional:
#
#   special_tokens_mask
#
# Training:
#   Dynamic MLM masking
#
# Validation:
#   Deterministic MLM masking
#
# Hardware:
#
#   RTX 4090 24 GB
#   BF16 supported
#   i9-13900K
#   24 cores / 32 threads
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
# PRE-TOKENIZED DATASET PATHS
# ============================================================
#
# IMPORTANT:
#
# These must be directories created using:
#
# dataset.save_to_disk(...)
#
# NOT JSONL files.
#
# Example:
#
# data/tokenized/modernbert/mentalreddit_train
# data/tokenized/modernbert/mentalreddit_validation
#
# ============================================================

TRAIN_DATASET = Path(
    "data/tokenized/modernbert/mentalreddit_train"
)

VALIDATION_DATASET = Path(
    "data/tokenized/modernbert/mentalreddit_validation"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

OUTPUT_BASE = Path(
    "models/dapt"
)

RESULTS_BASE = Path(
    "results/dapt"
)


# ============================================================
# DAPT CONSTANTS
# ============================================================

MAX_LENGTH = 512

MLM_PROBABILITY = 0.15

TRAIN_BATCH_SIZE = 4

EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

DEFAULT_SEED = 42

# CPU:
#
# i9-13900K:
# 24 physical cores
# 32 logical processors
#
# 8 workers is a safe starting point.
#
DATALOADER_WORKERS = 8


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI "
            "DAPT using pre-tokenized datasets"
        )
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "roberta",
            "deberta",
            "modernbert",
        ],
        help="Encoder model used for DAPT",
    )

    # --------------------------------------------------------
    # Dataset size
    # --------------------------------------------------------

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "Maximum number of training "
            "examples. Default: all examples."
        ),
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=1000,
        help=(
            "Maximum number of validation "
            "examples."
        ),
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed.",
    )

    # --------------------------------------------------------
    # Evaluation / saving
    # --------------------------------------------------------

    parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="Evaluate every N optimizer steps.",
    )

    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint every N optimizer steps.",
    )

    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 mixed precision.",
    )

    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable BF16 mixed precision.",
    )

    # --------------------------------------------------------
    # CPU workers
    # --------------------------------------------------------

    parser.add_argument(
        "--num_workers",
        type=int,
        default=DATALOADER_WORKERS,
        help=(
            "Number of CPU DataLoader workers."
        ),
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Custom model output directory."
        ),
    )

    return parser.parse_args()


# ============================================================
# REPRODUCIBILITY
# ============================================================

def initialize_seed(seed):

    print(
        f"\nSetting random seed: {seed}"
    )

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    set_seed(seed)


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_information():

    print("\n" + "=" * 70)
    print("GPU INFORMATION")
    print("=" * 70)

    if torch.cuda.is_available():

        gpu_name = (
            torch.cuda.get_device_name(0)
        )

        total_memory = (
            torch.cuda
            .get_device_properties(0)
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

        print(
            f"GPU              : {gpu_name}"
        )

        print(
            f"VRAM             : "
            f"{total_memory:.2f} GB"
        )

        print(
            f"Allocated memory : "
            f"{allocated:.2f} GB"
        )

        print(
            f"Reserved memory  : "
            f"{reserved:.2f} GB"
        )

        print(
            f"BF16 supported   : "
            f"{torch.cuda.is_bf16_supported()}"
        )

    else:

        print(
            "CUDA is NOT available."
        )

    print("=" * 70)


# ============================================================
# LOAD PRE-TOKENIZED DATASET
# ============================================================

def load_tokenized_dataset(
    dataset_path,
    dataset_name,
):

    print(
        f"\nLoading pre-tokenized "
        f"{dataset_name} dataset..."
    )

    if not dataset_path.exists():

        raise FileNotFoundError(
            "\nPre-tokenized dataset not found:\n"
            f"{dataset_path}\n\n"
            "Create it first using "
            "Dataset.save_to_disk()."
        )

    dataset = load_from_disk(
        str(dataset_path)
    )

    print(
        f"Loaded {dataset_name} dataset:"
    )

    print(
        f"Examples: {len(dataset):,}"
    )

    print(
        f"Columns: {dataset.column_names}"
    )

    return dataset


# ============================================================
# VALIDATE TOKENIZED DATASET
# ============================================================

def validate_tokenized_dataset(
    dataset,
    tokenizer,
    dataset_name,
):

    print(
        f"\nValidating "
        f"{dataset_name} tokenized dataset..."
    )

    required_columns = [
        "input_ids",
        "attention_mask",
    ]

    for column in required_columns:

        if column not in dataset.column_names:

            raise ValueError(
                f"\nERROR: Required column "
                f"'{column}' is missing from "
                f"the {dataset_name} dataset."
            )

    if len(dataset) == 0:

        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    # --------------------------------------------------------
    # Inspect first example
    # --------------------------------------------------------

    example = dataset[0]

    input_ids = example["input_ids"]

    attention_mask = (
        example["attention_mask"]
    )

    print(
        f"First example token count: "
        f"{len(input_ids)}"
    )

    print(
        f"First attention mask length: "
        f"{len(attention_mask)}"
    )

    # --------------------------------------------------------
    # Check lengths
    # --------------------------------------------------------

    if len(input_ids) != len(
        attention_mask
    ):

        raise ValueError(
            f"{dataset_name}: "
            "input_ids and attention_mask "
            "have different lengths."
        )

    # --------------------------------------------------------
    # Check maximum sequence length
    # --------------------------------------------------------

    if len(input_ids) > MAX_LENGTH:

        raise ValueError(
            f"{dataset_name}: tokenized sequence "
            f"length {len(input_ids)} exceeds "
            f"MAX_LENGTH={MAX_LENGTH}."
        )

    # --------------------------------------------------------
    # Special token mask
    # --------------------------------------------------------

    if (
        "special_tokens_mask"
        not in dataset.column_names
    ):

        print(
            "special_tokens_mask not found."
        )

        print(
            "The validation collator will "
            "generate it automatically."
        )

    else:

        special_mask = (
            example["special_tokens_mask"]
        )

        if len(special_mask) != len(
            input_ids
        ):

            raise ValueError(
                f"{dataset_name}: "
                "special_tokens_mask length "
                "does not match input_ids."
            )

    print(
        f"{dataset_name} dataset "
        "validation PASSED."
    )


# ============================================================
# FILTER INVALID EXAMPLES
# ============================================================

def filter_short_examples(
    dataset,
    tokenizer,
):

    """
    Remove examples containing no usable
    non-special tokens.
    """

    def valid_example(example):

        input_ids = example[
            "input_ids"
        ]

        special_mask = (
            example.get(
                "special_tokens_mask"
            )
        )

        # ----------------------------------------------------
        # If special_tokens_mask exists,
        # use it.
        # ----------------------------------------------------

        if special_mask is None:

            special_mask = (
                tokenizer
                .get_special_tokens_mask(
                    input_ids,
                    already_has_special_tokens=True,
                )
            )

        valid_count = 0

        for token_id, is_special in zip(
            input_ids,
            special_mask,
        ):

            if is_special:

                continue

            if (
                tokenizer.pad_token_id
                is not None
                and token_id
                == tokenizer.pad_token_id
            ):

                continue

            valid_count += 1

        return valid_count >= 1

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

    print(
        f"Remaining examples: "
        f"{after:,}"
    )

    return dataset


# ============================================================
# DETERMINISTIC VALIDATION MLM COLLATOR
# ============================================================

class DeterministicMLMDataCollator:

    """
    Validation-only MLM collator.

    The masking pattern is deterministic.

    Therefore the same validation dataset
    produces the same MLM evaluation every time.
    """

    def __init__(
        self,
        tokenizer,
        mlm_probability=0.15,
    ):

        self.tokenizer = tokenizer

        self.mlm_probability = (
            mlm_probability
        )

    def __call__(self, examples):

        # ----------------------------------------------------
        # Padding
        # ----------------------------------------------------

        batch = self.tokenizer.pad(
            examples,
            return_tensors="pt",
        )

        input_ids = (
            batch["input_ids"].clone()
        )

        labels = (
            input_ids.clone()
        )

        # ----------------------------------------------------
        # Special token mask
        # ----------------------------------------------------

        special_tokens_mask = (
            torch.zeros_like(
                input_ids,
                dtype=torch.bool,
            )
        )

        for row in range(
            input_ids.size(0)
        ):

            tokens = (
                input_ids[row].tolist()
            )

            mask = (
                self.tokenizer
                .get_special_tokens_mask(
                    tokens,
                    already_has_special_tokens=True,
                )
            )

            special_tokens_mask[row] = (
                torch.tensor(
                    mask,
                    dtype=torch.bool,
                )
            )

        # ----------------------------------------------------
        # Ignore special tokens
        # ----------------------------------------------------

        labels[
            special_tokens_mask
        ] = -100

        # ----------------------------------------------------
        # Ignore padding
        # ----------------------------------------------------

        if (
            self.tokenizer.pad_token_id
            is not None
        ):

            labels[
                input_ids
                == self.tokenizer.pad_token_id
            ] = -100

        # ----------------------------------------------------
        # Deterministic masking
        # ----------------------------------------------------

        for row in range(
            input_ids.size(0)
        ):

            valid_positions = (
                torch.where(
                    labels[row] != -100
                )[0]
            )

            if (
                len(valid_positions)
                == 0
            ):

                continue

            num_to_mask = max(
                1,
                int(
                    len(valid_positions)
                    * self.mlm_probability
                ),
            )

            selected_positions = (
                valid_positions[
                    :num_to_mask
                ]
            )

            # Ignore all non-selected
            # positions.

            labels[row, :] = -100

            # Keep original tokens
            # as MLM targets.

            labels[
                row,
                selected_positions
            ] = input_ids[
                row,
                selected_positions
            ]

            # Replace selected tokens
            # with MASK.

            input_ids[
                row,
                selected_positions
            ] = (
                self.tokenizer
                .mask_token_id
            )

        batch["input_ids"] = (
            input_ids
        )

        batch["labels"] = (
            labels
        )

        return batch


# ============================================================
# CUSTOM TRAINER
# ============================================================

class DAPTTrainer(Trainer):

    """
    Trainer allowing separate collators
    for training and validation.
    """

    def __init__(
        self,
        *args,
        train_collator=None,
        eval_collator=None,
        **kwargs,
    ):

        super().__init__(
            *args,
            **kwargs,
        )

        self.train_collator = (
            train_collator
        )

        self.eval_collator = (
            eval_collator
        )

    def get_train_dataloader(self):

        self.data_collator = (
            self.train_collator
        )

        return super().get_train_dataloader()

    def get_eval_dataloader(
        self,
        eval_dataset=None,
    ):

        self.data_collator = (
            self.eval_collator
        )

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
# SAVE EXPERIMENT RESULTS
# ============================================================

def save_experiment_results(
    args,
    model_id,
    output_dir,
    initial_eval,
    initial_perplexity,
    train_metrics,
    final_eval,
    final_perplexity,
):

    RESULTS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_file = (
        RESULTS_BASE
        / f"{args.model}_"
        f"{args.max_train_samples or 'full'}_"
        f"seed{args.seed}.json"
    )

    results = {

        "project": "MindAdapt-XAI",

        "experiment": (
            "Domain-Adaptive Pretraining"
        ),

        "timestamp": (
            datetime.now()
            .isoformat()
        ),

        "model": {

            "name": args.model,

            "huggingface_id": model_id,

        },

        "dataset": {

            "type": (
                "pre-tokenized"
            ),

            "train_dataset": (
                str(TRAIN_DATASET)
            ),

            "validation_dataset": (
                str(VALIDATION_DATASET)
            ),

            "max_train_samples": (
                args.max_train_samples
            ),

            "max_validation_samples": (
                args.max_validation_samples
            ),

        },

        "configuration": {

            "max_length": MAX_LENGTH,

            "mlm_probability": (
                MLM_PROBABILITY
            ),

            "train_batch_size": (
                TRAIN_BATCH_SIZE
            ),

            "eval_batch_size": (
                EVAL_BATCH_SIZE
            ),

            "gradient_accumulation_steps": (
                GRADIENT_ACCUMULATION_STEPS
            ),

            "effective_batch_size": (
                TRAIN_BATCH_SIZE
                * GRADIENT_ACCUMULATION_STEPS
            ),

            "learning_rate": (
                args.learning_rate
            ),

            "weight_decay": (
                WEIGHT_DECAY
            ),

            "warmup_ratio": (
                WARMUP_RATIO
            ),

            "num_train_epochs": (
                args.num_train_epochs
            ),

            "seed": args.seed,

            "fp16": (
                args.fp16
            ),

            "bf16": (
                args.bf16
            ),

            "tf32": True,

            "dataloader_workers": (
                args.num_workers
            ),

            "pre_tokenized": True,

        },

        "initial_validation": {

            "metrics": initial_eval,

            "perplexity": (
                initial_perplexity
            ),

        },

        "training": train_metrics,

        "final_validation": {

            "metrics": final_eval,

            "perplexity": (
                final_perplexity
            ),

        },

        "output_directory": str(
            output_dir
        ),

    }

    with open(
        result_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            default=str,
        )

    print(
        f"\nExperiment results saved to:"
        f"\n{result_file}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print("=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "Domain-Adaptive Pretraining"
    )

    print(
        "PRE-TOKENIZED DATASET MODE"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # SEED
    # --------------------------------------------------------

    initialize_seed(
        args.seed
    )

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    print_gpu_information()

    if not torch.cuda.is_available():

        print(
            "\nWARNING: CUDA is unavailable."
        )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model_id = MODELS[
        args.model
    ]

    print(
        f"\nSelected model: "
        f"{args.model}"
    )

    print(
        f"Hugging Face model: "
        f"{model_id}"
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        sample_name = (
            str(
                args.max_train_samples
            )
            if args.max_train_samples
            is not None
            else "full"
        )

        output_dir = (
            OUTPUT_BASE
            / args.model
            / f"{sample_name}_seed{args.seed}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print(
        "\nLoading tokenizer..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
    )

    print(
        f"Tokenizer vocabulary size: "
        f"{len(tokenizer):,}"
    )

    print(
        f"PAD token ID: "
        f"{tokenizer.pad_token_id}"
    )

    print(
        f"MASK token ID: "
        f"{tokenizer.mask_token_id}"
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print(
        "\nLoading model..."
    )

    config = AutoConfig.from_pretrained(
        model_id
    )

    # --------------------------------------------------------
    # DeBERTa compatibility
    # --------------------------------------------------------

    if args.model == "deberta":

        config.legacy = False

    model = (
        AutoModelForMaskedLM
        .from_pretrained(
            model_id,
            config=config,
        )
    )

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    print(
        "\nModel loaded successfully."
    )

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    # --------------------------------------------------------
    # Gradient checkpointing
    #
    # Disabled here for speed.
    #
    # RTX 4090 has enough VRAM for the
    # selected batch configuration.
    # --------------------------------------------------------

    # model.gradient_checkpointing_enable()

    # --------------------------------------------------------
    # TRAIN DATASET
    # --------------------------------------------------------

    train_dataset = (
        load_tokenized_dataset(
            TRAIN_DATASET,
            "training",
        )
    )

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    validation_dataset = (
        load_tokenized_dataset(
            VALIDATION_DATASET,
            "validation",
        )
    )

    # --------------------------------------------------------
    # DATASET SUBSETTING
    # --------------------------------------------------------

    if (
        args.max_train_samples
        is not None
    ):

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
        f"\nUsing training examples: "
        f"{len(train_dataset):,}"
    )

    if (
        args.max_validation_samples
        is not None
    ):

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
        f"Using validation examples: "
        f"{len(validation_dataset):,}"
    )

    # --------------------------------------------------------
    # VALIDATE TOKENIZED DATASET
    # --------------------------------------------------------

    validate_tokenized_dataset(
        train_dataset,
        tokenizer,
        "training",
    )

    validate_tokenized_dataset(
        validation_dataset,
        tokenizer,
        "validation",
    )

    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    print(
        "\nChecking training examples..."
    )

    train_dataset = (
        filter_short_examples(
            train_dataset,
            tokenizer,
        )
    )

    print(
        "\nChecking validation examples..."
    )

    validation_dataset = (
        filter_short_examples(
            validation_dataset,
            tokenizer,
        )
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
            mlm_probability=(
                MLM_PROBABILITY
            ),
        )
    )

    # --------------------------------------------------------
    # VALIDATION MLM COLLATOR
    # --------------------------------------------------------

    print(
        "Creating deterministic "
        "validation MLM collator..."
    )

    validation_collator = (
        DeterministicMLMDataCollator(
            tokenizer=tokenizer,
            mlm_probability=(
                MLM_PROBABILITY
            ),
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
            len(train_dataset)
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

    if args.fp16 and args.bf16:

        raise ValueError(
            "Do not use --fp16 and --bf16 "
            "at the same time."
        )

    if (
        args.bf16
        and not torch.cuda.is_bf16_supported()
    ):

        raise ValueError(
            "BF16 was requested but the "
            "current GPU does not support BF16."
        )

    training_args = TrainingArguments(

        output_dir=str(
            output_dir
        ),

        num_train_epochs=(
            args.num_train_epochs
        ),

        per_device_train_batch_size=(
            TRAIN_BATCH_SIZE
        ),

        per_device_eval_batch_size=(
            EVAL_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        learning_rate=(
            args.learning_rate
        ),

        weight_decay=WEIGHT_DECAY,

        warmup_steps=warmup_steps,

        fp16=(
            args.fp16
            and torch.cuda.is_available()
            and not args.bf16
        ),

        bf16=(
            args.bf16
            and torch.cuda.is_available()
        ),

        tf32=True,

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Gradient checkpointing is disabled
        # for maximum training speed.
        # ----------------------------------------------------

        gradient_checkpointing=False,

        logging_steps=10,

        eval_strategy="steps",

        eval_steps=args.eval_steps,

        save_strategy="steps",

        save_steps=args.save_steps,

        save_total_limit=2,

        report_to="none",

        # ----------------------------------------------------
        # CPU DATA LOADING
        # ----------------------------------------------------

        dataloader_num_workers=(
            args.num_workers
        ),

        dataloader_pin_memory=True,

        dataloader_persistent_workers=(
            args.num_workers > 0
        ),

        # ----------------------------------------------------
        # Dataset already contains the
        # required model inputs.
        # ----------------------------------------------------

        remove_unused_columns=False,

        optim="adamw_torch",

        max_grad_norm=MAX_GRAD_NORM,

        prediction_loss_only=True,

        seed=args.seed,

        data_seed=args.seed,

        load_best_model_at_end=False,

    )

    # --------------------------------------------------------
    # TRAINER
    # --------------------------------------------------------

    trainer = DAPTTrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        train_collator=train_collator,

        eval_collator=validation_collator,

    )

    # --------------------------------------------------------
    # CONFIGURATION DISPLAY
    # --------------------------------------------------------

    print()

    print("=" * 70)

    print(
        "DAPT CONFIGURATION"
    )

    print("=" * 70)

    print(
        f"Model                 : "
        f"{args.model}"
    )

    print(
        f"Sequence length       : "
        f"{MAX_LENGTH}"
    )

    print(
        f"Training examples     : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples   : "
        f"{len(validation_dataset):,}"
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
        f"FP16                   : "
        f"{training_args.fp16}"
    )

    print(
        f"BF16                   : "
        f"{training_args.bf16}"
    )

    print(
        f"TF32                   : "
        f"{training_args.tf32}"
    )

    print(
        f"Gradient checkpointing : "
        f"{training_args.gradient_checkpointing}"
    )

    print(
        f"CPU workers            : "
        f"{args.num_workers}"
    )

    print(
        "Pre-tokenized dataset : "
        "True"
    )

    print(
        f"Warmup steps           : "
        f"{warmup_steps}"
    )

    print(
        f"Total training steps   : "
        f"{total_training_steps}"
    )

    print(
        f"Random seed            : "
        f"{args.seed}"
    )

    print(
        f"Output directory       : "
        f"{output_dir}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # INITIAL VALIDATION
    # --------------------------------------------------------

    print(
        "\nRunning validation "
        "BEFORE training..."
    )

    initial_eval = (
        trainer.evaluate()
    )

    initial_loss = (
        initial_eval.get(
            "eval_loss"
        )
    )

    initial_perplexity = (
        calculate_perplexity(
            initial_loss
        )
    )

    print(
        "\nInitial validation results:"
    )

    print(
        initial_eval
    )

    if (
        initial_perplexity
        is not None
    ):

        print(
            f"Initial perplexity: "
            f"{initial_perplexity:.4f}"
        )

    else:

        print(
            "Initial perplexity: "
            "unavailable"
        )

    # --------------------------------------------------------
    # STOP INVALID VALIDATION
    # --------------------------------------------------------

    if (
        initial_loss is None
        or not math.isfinite(
            initial_loss
        )
    ):

        print(
            "\n" + "=" * 70
        )

        print(
            "ERROR: INVALID "
            "INITIAL VALIDATION LOSS"
        )

        print(
            "=" * 70
        )

        print(
            "Validation loss is NaN "
            "or infinite BEFORE training."
        )

        print(
            "\nTraining has been stopped."
        )

        print(
            "This prevents wasting GPU "
            "time on an invalid experiment."
        )

        print(
            "=" * 70
        )

        return

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print(
        "\nStarting DAPT training...\n"
    )

    train_result = (
        trainer.train()
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print(
        "\nRunning final validation..."
    )

    final_eval = (
        trainer.evaluate()
    )

    final_loss = (
        final_eval.get(
            "eval_loss"
        )
    )

    final_perplexity = (
        calculate_perplexity(
            final_loss
        )
    )

    print(
        "\nFinal validation results:"
    )

    print(
        final_eval
    )

    if (
        final_perplexity
        is not None
    ):

        print(
            f"Final perplexity: "
            f"{final_perplexity:.4f}"
        )

    else:

        print(
            "Final perplexity: "
            "unavailable"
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
    # SAVE RESULTS
    # --------------------------------------------------------

    save_experiment_results(

        args=args,

        model_id=model_id,

        output_dir=output_dir,

        initial_eval=initial_eval,

        initial_perplexity=(
            initial_perplexity
        ),

        train_metrics=(
            train_result.metrics
        ),

        final_eval=final_eval,

        final_perplexity=(
            final_perplexity
        ),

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
        final_eval
    )

    print(
        f"\nFinal perplexity: "
        f"{final_perplexity:.4f}"
        if final_perplexity
        is not None
        else "\nFinal perplexity: unavailable"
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