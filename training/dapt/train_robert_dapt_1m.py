# ============================================================
# MindAdapt-XAI
# 1M Sample DAPT
#
# Supported:
#   RoBERTa-base
#   ModernBERT-base
#
# Uses PRE-TOKENIZED datasets.
# ============================================================

import os

# ============================================================
# CPU THREAD CONTROL
# ============================================================

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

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
# MODELS
# ============================================================

MODELS = {

    "roberta":
        "roberta-base",

    "modernbert":
        "answerdotai/ModernBERT-base",
}


# ============================================================
# TOKENIZED DATASETS
# ============================================================

TOKENIZED_DATASETS = {

    "roberta": {

        "train":
            Path(
                "data/processed/tokenized/"
                "roberta/train"
            ),

        "validation":
            Path(
                "data/processed/tokenized/"
                "roberta/validation"
            ),
    },

    "modernbert": {

        "train":
            Path(
                "data/processed/tokenized/"
                "modernbert/train"
            ),

        "validation":
            Path(
                "data/processed/tokenized/"
                "modernbert/validation"
            ),
    },
}


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_BASE = Path(
    "models/dapt"
)

RESULTS_BASE = Path(
    "results/dapt"
)


# ============================================================
# DAPT CONFIGURATION
# ============================================================

MAX_LENGTH = 512

MLM_PROBABILITY = 0.15

TRAIN_BATCH_SIZE = 16

EVAL_BATCH_SIZE = 4

GRADIENT_ACCUMULATION_STEPS = 2

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

DEFAULT_SEED = 42


# ============================================================
# PERFORMANCE
# ============================================================

DATALOADER_WORKERS = 2

PIN_MEMORY = True

PERSISTENT_WORKERS = True

PREFETCH_FACTOR = 2


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "roberta",
            "modernbert",
        ],
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=1000000,
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--eval_steps",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--save_steps",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--bf16",
        action="store_true",
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
    )

    return parser.parse_args()


# ============================================================
# SEED
# ============================================================

def initialize_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    set_seed(seed)


# ============================================================
# GPU
# ============================================================

def print_gpu():

    print("\n" + "=" * 70)

    print("GPU INFORMATION")

    print("=" * 70)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    print(
        "VRAM:",
        round(
            torch.cuda
            .get_device_properties(0)
            .total_memory
            / 1024**3,
            2,
        ),
        "GB",
    )

    print(
        "CUDA:",
        torch.version.cuda,
    )

    print(
        "BF16:",
        torch.cuda.is_bf16_supported(),
    )

    print("=" * 70)


# ============================================================
# DETERMINISTIC VALIDATION COLLATOR
# ============================================================

class DeterministicMLMDataCollator:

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

        labels[
            special_tokens_mask
        ] = -100

        if (
            self.tokenizer.pad_token_id
            is not None
        ):

            labels[
                input_ids
                == self.tokenizer.pad_token_id
            ] = -100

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

            labels[row, :] = -100

            labels[
                row,
                selected_positions
            ] = input_ids[
                row,
                selected_positions
            ]

            input_ids[
                row,
                selected_positions
            ] = (
                self.tokenizer
                .mask_token_id
            )

        batch["input_ids"] = input_ids

        batch["labels"] = labels

        return batch


# ============================================================
# TRAINER
# ============================================================

class DAPTTrainer(Trainer):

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

def perplexity(loss):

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

    initialize_seed(
        args.seed
    )

    print("\n" + "=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "1M Sample Domain-Adaptive Pretraining"
    )

    print("=" * 70)

    print(
        f"Model: {args.model}"
    )

    print(
        f"Hugging Face model: "
        f"{MODELS[args.model]}"
    )

    print("=" * 70)

    # ========================================================
    # GPU
    # ========================================================

    print_gpu()

    # ========================================================
    # PRECISION
    # ========================================================

    if args.bf16 and args.fp16:

        raise ValueError(
            "Do not use --bf16 and --fp16 together."
        )

    if args.bf16:

        if not torch.cuda.is_bf16_supported():

            raise RuntimeError(
                "BF16 is not supported."
            )

    # ========================================================
    # DATA PATHS
    # ========================================================

    train_path = (
        TOKENIZED_DATASETS[
            args.model
        ]["train"]
    )

    validation_path = (
        TOKENIZED_DATASETS[
            args.model
        ]["validation"]
    )

    print(
        "\nTraining dataset:"
    )

    print(
        train_path
    )

    print(
        "\nValidation dataset:"
    )

    print(
        validation_path
    )

    if not train_path.exists():

        raise FileNotFoundError(
            f"Training dataset not found:\n"
            f"{train_path}"
        )

    if not validation_path.exists():

        raise FileNotFoundError(
            f"Validation dataset not found:\n"
            f"{validation_path}"
        )

    # ========================================================
    # TOKENIZER
    # ========================================================

    print(
        "\nLoading tokenizer..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODELS[args.model],
            use_fast=True,
        )
    )

    # ========================================================
    # MODEL
    # ========================================================

    print(
        "Loading model..."
    )

    model = (
        AutoModelForMaskedLM
        .from_pretrained(
            MODELS[args.model]
        )
    )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # DATASETS
    # ========================================================

    print(
        "\nLoading pre-tokenized training dataset..."
    )

    train_dataset = load_from_disk(
        str(train_path)
    )

    print(
        f"Full train dataset: "
        f"{len(train_dataset):,}"
    )

    print(
        "\nLoading pre-tokenized validation dataset..."
    )

    validation_dataset = load_from_disk(
        str(validation_path)
    )

    print(
        f"Full validation dataset: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # SELECT 1M
    # ========================================================

    train_count = min(
        args.max_train_samples,
        len(train_dataset),
    )

    validation_count = min(
        args.max_validation_samples,
        len(validation_dataset),
    )

    train_dataset = (
        train_dataset.select(
            range(train_count)
        )
    )

    validation_dataset = (
        validation_dataset.select(
            range(validation_count)
        )
    )

    print(
        f"\nTraining examples used: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples used: "
        f"{len(validation_dataset):,}"
    )

    # ========================================================
    # COLLATORS
    # ========================================================

    train_collator = (
        DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    validation_collator = (
        DeterministicMLMDataCollator(
            tokenizer=tokenizer,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    # ========================================================
    # BATCH CALCULATION
    # ========================================================

    effective_batch_size = (
        TRAIN_BATCH_SIZE
        * GRADIENT_ACCUMULATION_STEPS
    )

    updates_per_epoch = math.ceil(
        len(train_dataset)
        / effective_batch_size
    )

    total_steps = math.ceil(
        updates_per_epoch
        * args.num_train_epochs
    )

    warmup_steps = max(
        1,
        int(
            total_steps
            * WARMUP_RATIO
        ),
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        output_dir = (
            OUTPUT_BASE
            / args.model
            / (
                f"{args.max_train_samples}"
                f"_seed{args.seed}"
            )
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # TRAINING ARGS
    # ========================================================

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
            and not args.bf16
        ),

        bf16=args.bf16,

        tf32=True,

        gradient_checkpointing=False,

        dataloader_num_workers=(
            DATALOADER_WORKERS
        ),

        dataloader_pin_memory=True,

        dataloader_persistent_workers=True,

        dataloader_prefetch_factor=2,

        logging_steps=100,

        logging_first_step=True,

        eval_strategy="steps",

        eval_steps=args.eval_steps,

        save_strategy="steps",

        save_steps=args.save_steps,

        save_total_limit=2,

        report_to="none",

        remove_unused_columns=False,

        optim="adamw_torch",

        max_grad_norm=MAX_GRAD_NORM,

        prediction_loss_only=True,

        seed=args.seed,

        data_seed=args.seed,

        load_best_model_at_end=False,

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
    # CONFIG
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "DAPT CONFIGURATION"
    )

    print("=" * 70)

    print(
        f"Model                  : "
        f"{args.model}"
    )

    print(
        f"Training examples      : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples    : "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Train batch size       : "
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
        f"{MLM_PROBABILITY}"
    )

    print(
        f"Epochs                 : "
        f"{args.num_train_epochs}"
    )

    print(
        f"BF16                   : "
        f"{args.bf16}"
    )

    print(
        f"TF32                   : "
        f"{training_args.tf32}"
    )

    print(
        f"Total optimizer steps  : "
        f"{total_steps:,}"
    )

    print(
        f"Warmup steps           : "
        f"{warmup_steps:,}"
    )

    print(
        f"Output                 : "
        f"{output_dir}"
    )

    print("=" * 70)

    # ========================================================
    # INITIAL VALIDATION
    # ========================================================

    print(
        "\nRunning initial validation..."
    )

    initial_eval = (
        trainer.evaluate()
    )

    initial_loss = (
        initial_eval.get(
            "eval_loss"
        )
    )

    initial_ppl = (
        perplexity(
            initial_loss
        )
    )

    print(
        "\nInitial validation:"
    )

    print(
        initial_eval
    )

    print(
        f"Initial perplexity: "
        f"{initial_ppl:.4f}"
        if initial_ppl is not None
        else "Initial perplexity: unavailable"
    )

    if (
        initial_loss is None
        or not math.isfinite(
            initial_loss
        )
    ):

        raise RuntimeError(
            "Initial validation loss is invalid."
        )

    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "\nStarting DAPT training..."
    )

    train_result = (
        trainer.train()
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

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

    final_ppl = (
        perplexity(
            final_loss
        )
    )

    print(
        "\nFinal validation:"
    )

    print(
        final_eval
    )

    print(
        f"Final perplexity: "
        f"{final_ppl:.4f}"
        if final_ppl is not None
        else "Final perplexity: unavailable"
    )

    # ========================================================
    # IMPROVEMENT
    # ========================================================

    if (
        initial_ppl is not None
        and final_ppl is not None
    ):

        reduction = (
            (
                initial_ppl
                - final_ppl
            )
            / initial_ppl
            * 100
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
            f"Initial perplexity : "
            f"{initial_ppl:.4f}"
        )

        print(
            f"Final perplexity   : "
            f"{final_ppl:.4f}"
        )

        print(
            f"Perplexity reduction: "
            f"{reduction:.2f}%"
        )

        print("=" * 70)

    # ========================================================
    # SAVE MODEL
    # ========================================================

    print(
        "\nSaving model..."
    )

    trainer.save_model(
        str(output_dir)
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    RESULTS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_file = (
        RESULTS_BASE
        / f"{args.model}_"
        f"{args.max_train_samples}_"
        f"seed{args.seed}.json"
    )

    results = {

        "project":
            "MindAdapt-XAI",

        "model":
            args.model,

        "huggingface_model":
            MODELS[args.model],

        "training_samples":
            len(train_dataset),

        "validation_samples":
            len(validation_dataset),

        "epochs":
            args.num_train_epochs,

        "learning_rate":
            args.learning_rate,

        "max_length":
            MAX_LENGTH,

        "mlm_probability":
            MLM_PROBABILITY,

        "train_batch_size":
            TRAIN_BATCH_SIZE,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION_STEPS,

        "effective_batch_size":
            effective_batch_size,

        "bf16":
            args.bf16,

        "seed":
            args.seed,

        "initial_loss":
            initial_loss,

        "final_loss":
            final_loss,

        "initial_perplexity":
            initial_ppl,

        "final_perplexity":
            final_ppl,

        "training_metrics":
            train_result.metrics,

        "output_directory":
            str(output_dir),

        "timestamp":
            datetime.now().isoformat(),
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
        "\nResults saved to:"
    )

    print(
        result_file
    )

    # ========================================================
    # FINAL
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "DAPT TRAINING COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nModel: {args.model}"
    )

    print(
        f"Training samples: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Final loss: "
        f"{final_loss:.4f}"
    )

    print(
        f"Final perplexity: "
        f"{final_ppl:.4f}"
    )

    print(
        f"\nModel saved to:"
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