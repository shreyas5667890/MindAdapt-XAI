# ============================================================
# MindAdapt-XAI
# ModernBERT Domain-Adaptive Pretraining
#
# Optimized for:
#   GPU : NVIDIA RTX 4090 24 GB
#   CPU : Intel i9-13900K
#
# DATA PIPELINE:
#
#   Pre-tokenized dataset
#           |
#           v
#      load_from_disk()
#           |
#           v
#       MLM Collator
#           |
#           v
#        Trainer
#           |
#           v
#        RTX 4090
#
# IMPORTANT:
#   Tokenization is NOT performed here.
#
# Training:
#   Dynamic MLM masking
#
# Validation:
#   Deterministic MLM masking
#
# ============================================================


# ============================================================
# CPU THREAD CONTROL
# IMPORTANT: MUST BE BEFORE NUMPY / TORCH IMPORTS
# ============================================================

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"


# ============================================================
# IMPORTS
# ============================================================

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
    set_seed,
)


# ============================================================
# PROJECT
# ============================================================

PROJECT_NAME = "MindAdapt-XAI"

MODEL_NAME = "answerdotai/ModernBERT-base"


# ============================================================
# PRE-TOKENIZED DATASETS
# ============================================================

TRAIN_DATASET = Path(
    "data/processed/tokenized/modernbert/train"
)

VALIDATION_DATASET = Path(
    "data/processed/tokenized/modernbert/validation"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_BASE = Path(
    "models/dapt/modernbert"
)

RESULTS_BASE = Path(
    "results/dapt"
)


# ============================================================
# DAPT CONFIGURATION
# ============================================================

MAX_LENGTH = 512

MLM_PROBABILITY = 0.15

TRAIN_BATCH_SIZE = 4

EVAL_BATCH_SIZE = 4

GRADIENT_ACCUMULATION_STEPS = 4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

DEFAULT_SEED = 42


# ============================================================
# PERFORMANCE CONFIGURATION
# ============================================================

# Your i9-13900K has 24 physical cores / 32 logical processors.
#
# Keep this moderate because PyTorch, NumPy and OpenBLAS can
# otherwise compete for CPU resources.

DATALOADER_WORKERS = 2

PIN_MEMORY = True

PERSISTENT_WORKERS = True

PREFETCH_FACTOR = 2


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI ModernBERT "
            "Domain-Adaptive Pretraining"
        )
    )

    # --------------------------------------------------------
    # Dataset size
    # --------------------------------------------------------

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "Maximum training examples. "
            "Default: all examples."
        ),
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=1000,
        help=(
            "Maximum validation examples."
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
    # Evaluation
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
        help="Use FP16.",
    )

    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use BF16.",
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Custom output directory.",
    )

    return parser.parse_args()


# ============================================================
# SEED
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

    if not torch.cuda.is_available():

        print(
            "CUDA is NOT available."
        )

        print("=" * 70)

        return

    gpu_name = (
        torch.cuda.get_device_name(0)
    )

    total_memory = (
        torch.cuda
        .get_device_properties(0)
        .total_memory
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
        f"CUDA             : "
        f"{torch.version.cuda}"
    )

    print(
        f"PyTorch          : "
        f"{torch.__version__}"
    )

    print(
        f"BF16 supported   : "
        f"{torch.cuda.is_bf16_supported()}"
    )

    print("=" * 70)


# ============================================================
# DATASET INFORMATION
# ============================================================

def print_dataset_information(
    dataset,
    name,
):

    print("\n" + "=" * 70)

    print(
        f"{name.upper()} DATASET"
    )

    print("=" * 70)

    print(
        f"Examples : {len(dataset):,}"
    )

    print(
        f"Columns  : {dataset.column_names}"
    )

    if len(dataset) > 0:

        print(
            f"Features : {dataset.features}"
        )

        example = dataset[0]

        print(
            "\nFirst example fields:"
        )

        for key, value in example.items():

            if isinstance(value, list):

                print(
                    f"  {key}: "
                    f"list[{len(value)}]"
                )

            else:

                print(
                    f"  {key}: "
                    f"{type(value).__name__}"
                )

    print("=" * 70)


# ============================================================
# SUBSET DATASET
# ============================================================

def select_subset(
    dataset,
    max_samples,
):

    if (
        max_samples is None
        or max_samples >= len(dataset)
    ):

        return dataset

    print(
        f"\nSelecting first "
        f"{max_samples:,} examples..."
    )

    return dataset.select(
        range(max_samples)
    )


# ============================================================
# VALIDATE TOKENIZED DATASET
# ============================================================

def validate_tokenized_dataset(
    dataset,
    dataset_name,
):

    required_columns = [
        "input_ids"
    ]

    for column in required_columns:

        if column not in dataset.column_names:

            raise ValueError(
                f"\n{dataset_name} dataset "
                f"does not contain required "
                f"column: '{column}'\n\n"
                f"Available columns: "
                f"{dataset.column_names}\n\n"
                f"The dataset must be "
                f"tokenized before DAPT."
            )

    if len(dataset) == 0:

        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    print(
        f"\n{dataset_name} tokenized dataset "
        f"validation: OK"
    )

    print(
        f"input_ids column: FOUND"
    )


# ============================================================
# DETERMINISTIC VALIDATION MLM COLLATOR
# ============================================================

class DeterministicMLMDataCollator:

    """
    Validation-only MLM collator.

    Uses the same masking positions for every
    validation run.

    This makes validation loss and perplexity
    reproducible.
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

    def __call__(
        self,
        examples,
    ):

        # ----------------------------------------------------
        # Dynamic padding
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
        # Special-token mask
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

            if len(valid_positions) == 0:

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

            # Ignore all other positions
            labels[row, :] = -100

            # Keep original token as target
            labels[
                row,
                selected_positions
            ] = input_ids[
                row,
                selected_positions
            ]

            # Replace target tokens with MASK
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
    Allows separate collators:

    Training:
        Dynamic MLM

    Validation:
        Deterministic MLM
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

        return (
            super()
            .get_train_dataloader()
        )

    def get_eval_dataloader(
        self,
        eval_dataset=None,
    ):

        self.data_collator = (
            self.eval_collator
        )

        return (
            super()
            .get_eval_dataloader(
                eval_dataset
            )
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
# SAVE RESULTS
# ============================================================

def save_experiment_results(
    args,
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

    sample_name = (
        str(args.max_train_samples)
        if args.max_train_samples
        is not None
        else "full"
    )

    result_file = (
        RESULTS_BASE
        / f"modernbert_"
        f"{sample_name}_"
        f"seed{args.seed}.json"
    )

    results = {

        "project": PROJECT_NAME,

        "experiment": (
            "ModernBERT Domain-Adaptive "
            "Pretraining"
        ),

        "timestamp": (
            datetime.now().isoformat()
        ),

        "model": {
            "name": "ModernBERT-base",
            "huggingface_id": MODEL_NAME,
        },

        "dataset": {

            "train_dataset": str(
                TRAIN_DATASET
            ),

            "validation_dataset": str(
                VALIDATION_DATASET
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
                training_args.fp16
                if "training_args"
                in globals()
                else args.fp16
            ),

            "bf16": (
                training_args.bf16
                if "training_args"
                in globals()
                else args.bf16
            ),

            "tf32": True,

            "dataloader_workers": (
                DATALOADER_WORKERS
            ),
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
        "\nExperiment results saved to:"
    )

    print(
        result_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    global training_args

    args = parse_args()

    # ========================================================
    # HEADER
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "ModernBERT Domain-Adaptive Pretraining"
    )

    print("=" * 70)

    # ========================================================
    # SEED
    # ========================================================

    initialize_seed(
        args.seed
    )

    # ========================================================
    # CPU CONFIGURATION
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "CPU / THREAD CONFIGURATION"
    )

    print("=" * 70)

    print(
        f"OMP_NUM_THREADS       : "
        f"{os.environ.get('OMP_NUM_THREADS')}"
    )

    print(
        f"OPENBLAS_NUM_THREADS  : "
        f"{os.environ.get('OPENBLAS_NUM_THREADS')}"
    )

    print(
        f"MKL_NUM_THREADS       : "
        f"{os.environ.get('MKL_NUM_THREADS')}"
    )

    print(
        f"Dataloader workers    : "
        f"{DATALOADER_WORKERS}"
    )

    print("=" * 70)

    # ========================================================
    # GPU
    # ========================================================

    print_gpu_information()

    if not torch.cuda.is_available():

        raise RuntimeError(
            "\nCUDA is not available. "
            "ModernBERT DAPT should be run "
            "on your RTX 4090."
        )

    # ========================================================
    # BF16 VALIDATION
    # ========================================================

    if args.bf16:

        if not torch.cuda.is_bf16_supported():

            raise RuntimeError(
                "BF16 was requested but "
                "your GPU does not report "
                "BF16 support."
            )

    if args.fp16 and args.bf16:

        raise ValueError(
            "Use either --fp16 or --bf16, "
            "not both."
        )

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        sample_name = (
            str(args.max_train_samples)
            if args.max_train_samples
            is not None
            else "full"
        )

        output_dir = (
            OUTPUT_BASE
            / f"{sample_name}_seed{args.seed}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print(
        "\nLoading ModernBERT tokenizer..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME,
            use_fast=True,
        )
    )

    print(
        "Tokenizer loaded."
    )

    print(
        f"Tokenizer vocabulary size: "
        f"{len(tokenizer):,}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    print(
        "\nLoading ModernBERT model..."
    )

    model = (
        AutoModelForMaskedLM
        .from_pretrained(
            MODEL_NAME,
        )
    )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # GRADIENT CHECKPOINTING
    # ========================================================

    # IMPORTANT:
    #
    # Gradient checkpointing reduces VRAM usage but
    # increases computation.
    #
    # Because your RTX 4090 has 24 GB, we disable it
    # for maximum training speed.
    #
    # If VRAM becomes insufficient, enable:
    #
    # model.gradient_checkpointing_enable()

    print(
        "\nGradient checkpointing: DISABLED"
    )

    # ========================================================
    # TRAIN DATASET
    # ========================================================

    print(
        "\nLoading PRE-TOKENIZED training dataset..."
    )

    if not TRAIN_DATASET.exists():

        raise FileNotFoundError(
            f"\nTraining dataset not found:\n"
            f"{TRAIN_DATASET}"
        )

    train_dataset = load_from_disk(
        str(TRAIN_DATASET)
    )

    print_dataset_information(
        train_dataset,
        "Training",
    )

    validate_tokenized_dataset(
        train_dataset,
        "Training",
    )

    # ========================================================
    # VALIDATION DATASET
    # ========================================================

    print(
        "\nLoading PRE-TOKENIZED validation dataset..."
    )

    if not VALIDATION_DATASET.exists():

        raise FileNotFoundError(
            f"\nValidation dataset not found:\n"
            f"{VALIDATION_DATASET}"
        )

    validation_dataset = load_from_disk(
        str(VALIDATION_DATASET)
    )

    print_dataset_information(
        validation_dataset,
        "Validation",
    )

    validate_tokenized_dataset(
        validation_dataset,
        "Validation",
    )

    # ========================================================
    # SUBSETS
    # ========================================================

    print(
        "\nFull training examples:"
    )

    print(
        f"{len(train_dataset):,}"
    )

    train_dataset = select_subset(
        train_dataset,
        args.max_train_samples,
    )

    print(
        f"Training examples used: "
        f"{len(train_dataset):,}"
    )

    print(
        "\nFull validation examples:"
    )

    print(
        f"{len(validation_dataset):,}"
    )

    validation_dataset = select_subset(
        validation_dataset,
        args.max_validation_samples,
    )

    print(
        f"Validation examples used: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # TRAINING COLLATOR
    # ========================================================

    print(
        "\nCreating dynamic MLM training collator..."
    )

    train_collator = (
        DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    # ========================================================
    # VALIDATION COLLATOR
    # ========================================================

    print(
        "Creating deterministic MLM "
        "validation collator..."
    )

    validation_collator = (
        DeterministicMLMDataCollator(
            tokenizer=tokenizer,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    # ========================================================
    # TRAINING STEPS
    # ========================================================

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

    # ========================================================
    # TRAINING ARGUMENTS
    # ========================================================

    print(
        "\nCreating TrainingArguments..."
    )

    training_args = TrainingArguments(

        output_dir=str(
            output_dir
        ),

        num_train_epochs=(
            args.num_train_epochs
        ),

        # ----------------------------------------------------
        # BATCHING
        # ----------------------------------------------------

        per_device_train_batch_size=(
            TRAIN_BATCH_SIZE
        ),

        per_device_eval_batch_size=(
            EVAL_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        learning_rate=(
            args.learning_rate
        ),

        weight_decay=WEIGHT_DECAY,

        warmup_steps=warmup_steps,

        optim="adamw_torch",

        max_grad_norm=MAX_GRAD_NORM,

        # ----------------------------------------------------
        # PRECISION
        # ----------------------------------------------------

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
        # PERFORMANCE
        # ----------------------------------------------------

        dataloader_num_workers=(
            DATALOADER_WORKERS
        ),

        dataloader_pin_memory=(
            PIN_MEMORY
        ),

        dataloader_persistent_workers=(
            PERSISTENT_WORKERS
        ),

        dataloader_prefetch_factor=(
            PREFETCH_FACTOR
        ),

        # ----------------------------------------------------
        # LOGGING
        # ----------------------------------------------------

        logging_steps=10,

        logging_first_step=True,

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        eval_strategy="steps",

        eval_steps=args.eval_steps,

        # ----------------------------------------------------
        # CHECKPOINTS
        # ----------------------------------------------------

        save_strategy="steps",

        save_steps=args.save_steps,

        save_total_limit=2,

        # ----------------------------------------------------
        # OTHER
        # ----------------------------------------------------

        report_to="none",

        remove_unused_columns=False,

        prediction_loss_only=True,

        seed=args.seed,

        data_seed=args.seed,

        load_best_model_at_end=False,

        # Avoid evaluation-related memory buildup
        eval_accumulation_steps=1,
    )

    # ========================================================
    # TRAINER
    # ========================================================

    trainer = DAPTTrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        train_collator=train_collator,

        eval_collator=validation_collator,
    )

    # ========================================================
    # CONFIGURATION DISPLAY
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "MODERNBERT DAPT CONFIGURATION"
    )

    print("=" * 70)

    print(
        f"Model                    : "
        f"{MODEL_NAME}"
    )

    print(
        f"Sequence length          : "
        f"{MAX_LENGTH}"
    )

    print(
        f"Training examples        : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples      : "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Train batch size         : "
        f"{TRAIN_BATCH_SIZE}"
    )

    print(
        f"Eval batch size          : "
        f"{EVAL_BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation    : "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Effective batch size     : "
        f"{effective_batch_size}"
    )

    print(
        f"Learning rate            : "
        f"{args.learning_rate}"
    )

    print(
        f"MLM probability          : "
        f"{MLM_PROBABILITY * 100:.0f}%"
    )

    print(
        f"BF16                     : "
        f"{training_args.bf16}"
    )

    print(
        f"FP16                     : "
        f"{training_args.fp16}"
    )

    print(
        f"TF32                     : "
        f"{training_args.tf32}"
    )

    print(
        f"Gradient checkpointing   : "
        f"False"
    )

    print(
        f"Dataloader workers       : "
        f"{DATALOADER_WORKERS}"
    )

    print(
        f"Pin memory               : "
        f"{PIN_MEMORY}"
    )

    print(
        f"Persistent workers       : "
        f"{PERSISTENT_WORKERS}"
    )

    print(
        f"Prefetch factor          : "
        f"{PREFETCH_FACTOR}"
    )

    print(
        f"Warmup steps             : "
        f"{warmup_steps}"
    )

    print(
        f"Total optimizer steps    : "
        f"{total_training_steps:,}"
    )

    print(
        f"Random seed              : "
        f"{args.seed}"
    )

    print(
        f"Output directory         : "
        f"{output_dir}"
    )

    print("=" * 70)

    # ========================================================
    # INITIAL VALIDATION
    # ========================================================

    print(
        "\nRunning validation BEFORE training..."
    )

    initial_eval = trainer.evaluate()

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

    if initial_perplexity is not None:

        print(
            f"Initial perplexity: "
            f"{initial_perplexity:.4f}"
        )

    else:

        print(
            "Initial perplexity: unavailable"
        )

    # ========================================================
    # VALIDATION SAFETY CHECK
    # ========================================================

    if (
        initial_loss is None
        or not math.isfinite(
            initial_loss
        )
    ):

        raise RuntimeError(
            "\n"
            "==================================================\n"
            "INVALID INITIAL VALIDATION LOSS\n"
            "==================================================\n"
            f"Loss: {initial_loss}\n\n"
            "Training has been stopped."
        )

    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "\nStarting ModernBERT DAPT training..."
    )

    print(
        "Dynamic MLM masking is enabled."
    )

    print(
        "Pre-tokenized dataset is being used."
    )

    print(
        "BF16 is enabled."
        if training_args.bf16
        else "BF16 is NOT enabled."
    )

    print()

    train_result = trainer.train()

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print(
        "\nRunning FINAL validation..."
    )

    final_eval = trainer.evaluate()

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

    if final_perplexity is not None:

        print(
            f"Final perplexity: "
            f"{final_perplexity:.4f}"
        )

    else:

        print(
            "Final perplexity: unavailable"
        )

    # ========================================================
    # IMPROVEMENT
    # ========================================================

    if (
        initial_loss is not None
        and final_loss is not None
    ):

        loss_change = (
            initial_loss
            - final_loss
        )

        print(
            "\n" + "=" * 70
        )

        print(
            "DAPT IMPROVEMENT"
        )

        print("=" * 70)

        print(
            f"Initial loss       : "
            f"{initial_loss:.4f}"
        )

        print(
            f"Final loss         : "
            f"{final_loss:.4f}"
        )

        print(
            f"Loss improvement   : "
            f"{loss_change:.4f}"
        )

        if initial_perplexity is not None:

            print(
                f"Initial perplexity : "
                f"{initial_perplexity:.4f}"
            )

        if final_perplexity is not None:

            print(
                f"Final perplexity   : "
                f"{final_perplexity:.4f}"
            )

        if (
            initial_perplexity is not None
            and final_perplexity is not None
            and initial_perplexity > 0
        ):

            percentage = (
                (
                    initial_perplexity
                    - final_perplexity
                )
                / initial_perplexity
                * 100
            )

            print(
                f"Perplexity reduction: "
                f"{percentage:.2f}%"
            )

        print("=" * 70)

    # ========================================================
    # SAVE MODEL
    # ========================================================

    print(
        "\nSaving final ModernBERT model..."
    )

    trainer.save_model(
        str(output_dir)
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    print(
        f"Model saved to:\n"
        f"{output_dir}"
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_experiment_results(
        args=args,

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

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "MODERNBERT DAPT COMPLETED"
    )

    print("=" * 70)

    print(
        "\nTraining metrics:"
    )

    print(
        train_result.metrics
    )

    print(
        "\nFinal validation:"
    )

    print(
        final_eval
    )

    if final_perplexity is not None:

        print(
            f"\nFinal perplexity: "
            f"{final_perplexity:.4f}"
        )

    print(
        "\nModel:"
    )

    print(
        output_dir
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()