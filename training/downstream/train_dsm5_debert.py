import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets import load_from_disk

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


# ============================================================
# MindAdapt-XAI
# DSM-5 Multi-Label Downstream Fine-Tuning
#
# Supported models:
#   RoBERTa
#   DeBERTa-v3
#   ModernBERT
#
# Modes:
#
#   DAPT MODE
#       Uses a MentalReddit DAPT checkpoint.
#
#   BASE MODEL MODE
#       Uses the original Hugging Face pretrained model.
#
# Current project strategy:
#   RoBERTa    -> DAPT
#   ModernBERT -> DAPT
#   DeBERTa    -> BASE MODEL (no DAPT)
#
# Task:
#   9-label DSM-5 symptom detection
#
# Loss:
#   Weighted BCEWithLogitsLoss
#
# Seed:
#   42
# ============================================================


# ============================================================
# MODEL CONFIGURATION
# ============================================================

BASE_MODELS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "modernbert": "answerdotai/ModernBERT-base",
}


# ============================================================
# PATHS
# ============================================================

TOKENIZED_BASE = Path(
    "data/downstream/dsm5_symptoms/tokenized"
)

DAPT_BASE = Path(
    "models/dapt"
)

OUTPUT_BASE = Path(
    "models/downstream/dsm5"
)

RESULTS_BASE = Path(
    "results/downstream/dsm5"
)


# ============================================================
# DSM-5 LABELS
# ============================================================

LABELS = [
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

NUM_LABELS = len(LABELS)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

MAX_LENGTH = 512

TRAIN_BATCH_SIZE = 1

EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 16

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

DEFAULT_LEARNING_RATE = 2e-5

DEFAULT_EPOCHS = 3

DEFAULT_THRESHOLD = 0.50

SEED = 42


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI DSM-5 "
            "Multi-Label Fine-Tuning"
        )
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
        help="Model to fine-tune",
    )

    parser.add_argument(
        "--dapt_checkpoint",
        type=str,
        default=None,
        help=(
            "Optional DAPT checkpoint. "
            "If omitted, the original base model "
            "is used."
        ),
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Learning rate",
    )

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs",
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Optional training subset",
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=None,
        help="Optional validation subset",
    )

    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=None,
        help="Optional test subset",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Classification threshold",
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
            f"BF16 supported   : "
            f"{torch.cuda.is_bf16_supported()}"
        )

    else:

        print(
            "CUDA is NOT available."
        )

    print("=" * 70)


# ============================================================
# RESOLVE DAPT CHECKPOINT
# ============================================================

def resolve_dapt_checkpoint(
    model_name,
    checkpoint_argument,
):

    if checkpoint_argument:

        checkpoint = Path(
            checkpoint_argument
        )

    else:

        checkpoint = (
            DAPT_BASE
            / model_name
            / "100000_seed42"
        )

    print(
        "\nDAPT checkpoint:"
    )

    print(
        checkpoint
    )

    if not checkpoint.exists():

        raise FileNotFoundError(
            "\nDAPT checkpoint does not exist:\n"
            f"{checkpoint}"
        )

    if not checkpoint.is_dir():

        raise ValueError(
            "\nDAPT checkpoint is not a directory:\n"
            f"{checkpoint}"
        )

    return checkpoint


# ============================================================
# LOAD TOKENIZED DATASET
# ============================================================

def load_tokenized_dataset(
    model_name,
):

    dataset_path = (
        TOKENIZED_BASE
        / model_name
        / "dataset"
    )

    print(
        "\nLoading tokenized DSM-5 dataset..."
    )

    print(
        f"Dataset path:\n"
        f"{dataset_path}"
    )

    if not dataset_path.exists():

        raise FileNotFoundError(
            "\nTokenized DSM-5 dataset not found:\n"
            f"{dataset_path}"
        )

    dataset = load_from_disk(
        str(dataset_path)
    )

    required_splits = [
        "train",
        "validation",
        "test",
    ]

    for split in required_splits:

        if split not in dataset:

            raise ValueError(
                f"Missing dataset split: {split}"
            )

    print(
        "\nDataset loaded successfully:"
    )

    print(
        dataset
    )

    return dataset


# ============================================================
# LIMIT DATASET
# ============================================================

def limit_dataset(
    dataset,
    split_name,
    maximum,
):

    if maximum is None:

        return dataset

    maximum = min(
        maximum,
        len(dataset),
    )

    print(
        f"{split_name} subset: "
        f"{maximum:,}"
    )

    return dataset.select(
        range(maximum)
    )


# ============================================================
# VALIDATE TOKENIZED DATASET
# ============================================================

def validate_tokenized_dataset(
    dataset,
):

    print(
        "\nValidating tokenized dataset..."
    )

    required_columns = [
        "input_ids",
        "attention_mask",
        "labels",
    ]

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        split = dataset[split_name]

        missing = [
            column
            for column in required_columns
            if column not in split.column_names
        ]

        if missing:

            raise ValueError(
                f"{split_name} missing columns: "
                f"{missing}"
            )

        if len(split) == 0:

            raise ValueError(
                f"{split_name} is empty."
            )

        example = split[0]

        if len(example["labels"]) != NUM_LABELS:

            raise ValueError(
                f"{split_name} contains "
                f"{len(example['labels'])} labels. "
                f"Expected {NUM_LABELS}."
            )

        if len(example["input_ids"]) > MAX_LENGTH:

            raise ValueError(
                f"{split_name} contains a sequence "
                f"longer than {MAX_LENGTH}."
            )

    print(
        "Tokenized dataset validation: PASS"
    )


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

def calculate_pos_weights(
    train_dataset,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "CALCULATING DSM-5 CLASS WEIGHTS"
    )

    print(
        "=" * 70
    )

    positive_counts = np.zeros(
        NUM_LABELS,
        dtype=np.int64,
    )

    negative_counts = np.zeros(
        NUM_LABELS,
        dtype=np.int64,
    )

    for example in train_dataset:

        labels = np.asarray(
            example["labels"],
            dtype=np.int64,
        )

        if len(labels) != NUM_LABELS:

            raise ValueError(
                "Invalid label length encountered."
            )

        positive_counts += labels

        negative_counts += (
            1 - labels
        )

    pos_weights = np.ones(
        NUM_LABELS,
        dtype=np.float32,
    )

    for index in range(NUM_LABELS):

        positive = (
            positive_counts[index]
        )

        negative = (
            negative_counts[index]
        )

        if positive == 0:

            print(
                f"WARNING: {LABELS[index]} "
                "has zero positive examples."
            )

            pos_weights[index] = 1.0

        else:

            pos_weights[index] = (
                negative / positive
            )

    print(
        "\nLabel distribution:"
    )

    print(
        f"{'Label':<25}"
        f"{'Positive':>12}"
        f"{'Negative':>12}"
        f"{'Pos Weight':>15}"
    )

    print(
        "-" * 70
    )

    for index, label in enumerate(
        LABELS
    ):

        print(
            f"{label:<25}"
            f"{positive_counts[index]:>12,}"
            f"{negative_counts[index]:>12,}"
            f"{pos_weights[index]:>15.4f}"
        )

    print(
        "=" * 70
    )

    return torch.tensor(
        pos_weights,
        dtype=torch.float32,
    )


# ============================================================
# LOAD TOKENIZER
# ============================================================

def load_tokenizer(
    model_name,
    source=None,
):

    if source is None:

        source = BASE_MODELS[
            model_name
        ]

    print(
        "\nLoading tokenizer..."
    )

    print(
        f"Tokenizer source: {source}"
    )

    # --------------------------------------------------------
    # Try fast tokenizer first.
    # --------------------------------------------------------

    try:

        tokenizer = (
            AutoTokenizer.from_pretrained(
                str(source),
                use_fast=True,
            )
        )

    except Exception as fast_error:

        print(
            "\nFast tokenizer could not be loaded."
        )

        print(
            "Attempting slow tokenizer..."
        )

        try:

            tokenizer = (
                AutoTokenizer.from_pretrained(
                    str(source),
                    use_fast=False,
                )
            )

        except Exception as slow_error:

            raise RuntimeError(
                "\nCould not load tokenizer.\n\n"
                f"Fast tokenizer error:\n"
                f"{fast_error}\n\n"
                f"Slow tokenizer error:\n"
                f"{slow_error}\n\n"
                "For DeBERTa-v3, make sure "
                "sentencepiece is installed:\n"
                "pip install sentencepiece"
            )

    # --------------------------------------------------------
    # Padding token
    # --------------------------------------------------------

    if tokenizer.pad_token_id is None:

        if tokenizer.eos_token is not None:

            tokenizer.pad_token = (
                tokenizer.eos_token
            )

        elif tokenizer.unk_token is not None:

            tokenizer.pad_token = (
                tokenizer.unk_token
            )

        else:

            raise ValueError(
                "Tokenizer has no usable "
                "padding token."
            )

    return tokenizer


# ============================================================
# BUILD CLASSIFICATION CONFIG
# ============================================================

def build_classification_config(
    model_name,
    source,
):

    print(
        "\nLoading model configuration..."
    )

    config = AutoConfig.from_pretrained(
        str(source)
    )

    # --------------------------------------------------------
    # Multi-label classification
    # --------------------------------------------------------

    config.num_labels = NUM_LABELS

    config.problem_type = (
        "multi_label_classification"
    )

    config.id2label = {
        index: label
        for index, label in enumerate(
            LABELS
        )
    }

    config.label2id = {
        label: index
        for index, label in enumerate(
            LABELS
        )
    }

    return config


# ============================================================
# LOAD BASE MODEL
# ============================================================

def load_base_model(
    model_name,
):

    base_model = BASE_MODELS[
        model_name
    ]

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING BASE MODEL"
    )

    print(
        "=" * 70
    )

    print(
        f"Model: {model_name}"
    )

    print(
        f"Checkpoint: {base_model}"
    )

    config = build_classification_config(
        model_name,
        base_model,
    )

    tokenizer = load_tokenizer(
        model_name,
        base_model,
    )

    # --------------------------------------------------------
    # IMPORTANT
    #
    # Do NOT pass num_labels directly.
    #
    # The classification configuration already
    # contains num_labels = 9.
    # --------------------------------------------------------

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            base_model,
            config=config,
            ignore_mismatched_sizes=True,
        )
    )

    # --------------------------------------------------------
    # Final configuration
    # --------------------------------------------------------

    model.config.num_labels = NUM_LABELS

    model.config.problem_type = (
        "multi_label_classification"
    )

    model.config.id2label = {
        index: label
        for index, label in enumerate(
            LABELS
        )
    }

    model.config.label2id = {
        label: index
        for index, label in enumerate(
            LABELS
        )
    }

    if tokenizer.pad_token_id is not None:

        model.config.pad_token_id = (
            tokenizer.pad_token_id
        )

    # --------------------------------------------------------
    # Gradient checkpointing
    # --------------------------------------------------------

    model.gradient_checkpointing_enable()

    # --------------------------------------------------------
    # Disable cache if supported
    # --------------------------------------------------------

    if hasattr(
        model.config,
        "use_cache",
    ):

        model.config.use_cache = False

    return model, tokenizer


# ============================================================
# LOAD DAPT MODEL
# ============================================================

def load_dapt_model(
    model_name,
    dapt_checkpoint,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING DAPT MODEL"
    )

    print(
        "=" * 70
    )

    print(
        f"DAPT checkpoint:"
    )

    print(
        dapt_checkpoint
    )

    # --------------------------------------------------------
    # Tokenizer
    #
    # Use original model tokenizer.
    # --------------------------------------------------------

    tokenizer = load_tokenizer(
        model_name,
        BASE_MODELS[model_name],
    )

    # --------------------------------------------------------
    # Load DAPT configuration
    # --------------------------------------------------------

    config = AutoConfig.from_pretrained(
        str(dapt_checkpoint),
        local_files_only=True,
    )

    # --------------------------------------------------------
    # Configure downstream task
    # --------------------------------------------------------

    config.num_labels = NUM_LABELS

    config.problem_type = (
        "multi_label_classification"
    )

    config.id2label = {
        index: label
        for index, label in enumerate(
            LABELS
        )
    }

    config.label2id = {
        label: index
        for index, label in enumerate(
            LABELS
        )
    }

    if tokenizer.pad_token_id is not None:

        config.pad_token_id = (
            tokenizer.pad_token_id
        )

    # --------------------------------------------------------
    # Load DAPT encoder weights
    #
    # IMPORTANT:
    #
    # Do not pass num_labels directly to
    # from_pretrained().
    #
    # ModernBERT requires the value
    # through config.
    # --------------------------------------------------------

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(dapt_checkpoint),
            config=config,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )
    )

    # --------------------------------------------------------
    # Reapply configuration
    # --------------------------------------------------------

    model.config.num_labels = NUM_LABELS

    model.config.problem_type = (
        "multi_label_classification"
    )

    model.config.id2label = {
        index: label
        for index, label in enumerate(
            LABELS
        )
    }

    model.config.label2id = {
        label: index
        for index, label in enumerate(
            LABELS
        )
    }

    if tokenizer.pad_token_id is not None:

        model.config.pad_token_id = (
            tokenizer.pad_token_id
        )

    # --------------------------------------------------------
    # Gradient checkpointing
    # --------------------------------------------------------

    model.gradient_checkpointing_enable()

    # --------------------------------------------------------
    # Disable cache
    # --------------------------------------------------------

    if hasattr(
        model.config,
        "use_cache",
    ):

        model.config.use_cache = False

    return model, tokenizer


# ============================================================
# DATA COLLATOR
# ============================================================

class DSM5DataCollator:

    def __init__(
        self,
        tokenizer,
    ):

        self.tokenizer = tokenizer

    def __call__(
        self,
        examples,
    ):

        input_ids = [
            example["input_ids"]
            for example in examples
        ]

        attention_masks = [
            example["attention_mask"]
            for example in examples
        ]

        labels = [
            example["labels"]
            for example in examples
        ]

        max_length = max(
            len(ids)
            for ids in input_ids
        )

        padded_input_ids = []

        padded_attention_masks = []

        for ids, mask in zip(
            input_ids,
            attention_masks,
        ):

            padding_length = (
                max_length
                - len(ids)
            )

            padded_input_ids.append(
                ids
                + [
                    self.tokenizer.pad_token_id
                ] * padding_length
            )

            padded_attention_masks.append(
                mask
                + [0] * padding_length
            )

        return {
            "input_ids": torch.tensor(
                padded_input_ids,
                dtype=torch.long,
            ),

            "attention_mask": torch.tensor(
                padded_attention_masks,
                dtype=torch.long,
            ),

            "labels": torch.tensor(
                labels,
                dtype=torch.float32,
            ),
        }


# ============================================================
# CLASS-WEIGHTED TRAINER
# ============================================================

class WeightedBCETrainer(Trainer):

    def __init__(
        self,
        *args,
        pos_weight=None,
        **kwargs,
    ):

        super().__init__(
            *args,
            **kwargs,
        )

        if pos_weight is None:

            raise ValueError(
                "pos_weight cannot be None."
            )

        self.pos_weight = (
            pos_weight
        )

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):

        labels = inputs.pop(
            "labels"
        )

        outputs = model(
            **inputs
        )

        logits = outputs.logits

        pos_weight = (
            self.pos_weight.to(
                logits.device
            )
        )

        loss_function = (
            nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )
        )

        loss = loss_function(
            logits,
            labels,
        )

        return (
            (loss, outputs)
            if return_outputs
            else loss
        )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    logits,
    labels,
    threshold,
):

    probabilities = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                logits,
                -50,
                50,
            )
        )
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    labels = labels.astype(int)

    metrics = {}

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    metrics["macro_f1"] = float(
        f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    metrics["micro_f1"] = float(
        f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        )
    )

    metrics["weighted_f1"] = float(
        f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    metrics["macro_precision"] = float(
        precision_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    metrics["macro_recall"] = float(
        recall_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    metrics["micro_precision"] = float(
        precision_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        )
    )

    metrics["micro_recall"] = float(
        recall_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        )
    )

    metrics["hamming_loss"] = float(
        hamming_loss(
            labels,
            predictions,
        )
    )

    metrics["exact_match_accuracy"] = float(
        accuracy_score(
            labels,
            predictions,
        )
    )

    # --------------------------------------------------------
    # Per-label metrics
    # --------------------------------------------------------

    per_label_f1 = f1_score(
        labels,
        predictions,
        average=None,
        zero_division=0,
    )

    per_label_precision = (
        precision_score(
            labels,
            predictions,
            average=None,
            zero_division=0,
        )
    )

    per_label_recall = (
        recall_score(
            labels,
            predictions,
            average=None,
            zero_division=0,
        )
    )

    for index, label in enumerate(
        LABELS
    ):

        metrics[
            f"{label}_f1"
        ] = float(
            per_label_f1[index]
        )

        metrics[
            f"{label}_precision"
        ] = float(
            per_label_precision[index]
        )

        metrics[
            f"{label}_recall"
        ] = float(
            per_label_recall[index]
        )

    return metrics


# ============================================================
# HUGGING FACE METRICS
# ============================================================

def build_compute_metrics(
    threshold,
):

    def compute_metrics(
        eval_prediction,
    ):

        logits = (
            eval_prediction.predictions
        )

        labels = (
            eval_prediction.label_ids
        )

        return calculate_metrics(
            logits,
            labels,
            threshold,
        )

    return compute_metrics


# ============================================================
# MODEL PARAMETERS
# ============================================================

def print_model_parameters(
    model,
):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        "\nMODEL PARAMETERS"
    )

    print(
        f"Total parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print(
        "=" * 70
    )

    print(
        "MindAdapt-XAI"
    )

    print(
        "DSM-5 Weighted Multi-Label Fine-Tuning"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(SEED)

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    print_gpu_information()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model_name = args.model

    print(
        f"\nSelected model:"
        f" {model_name}"
    )

    print(
        f"Base model:"
        f" {BASE_MODELS[model_name]}"
    )

    # --------------------------------------------------------
    # Determine training mode
    # --------------------------------------------------------

    use_dapt = (
        args.dapt_checkpoint is not None
    )

    if use_dapt:

        dapt_checkpoint = (
            resolve_dapt_checkpoint(
                model_name,
                args.dapt_checkpoint,
            )
        )

        training_mode = "DAPT"

    else:

        dapt_checkpoint = None

        training_mode = "BASE"

        print(
            "\nNo DAPT checkpoint supplied."
        )

        print(
            "Using original pretrained model."
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = (
        load_tokenized_dataset(
            model_name
        )
    )

    validate_tokenized_dataset(
        dataset
    )

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    train_dataset = (
        dataset["train"]
    )

    validation_dataset = (
        dataset["validation"]
    )

    test_dataset = (
        dataset["test"]
    )

    # --------------------------------------------------------
    # Optional subsets
    # --------------------------------------------------------

    train_dataset = limit_dataset(
        train_dataset,
        "Training",
        args.max_train_samples,
    )

    validation_dataset = limit_dataset(
        validation_dataset,
        "Validation",
        args.max_validation_samples,
    )

    test_dataset = limit_dataset(
        test_dataset,
        "Test",
        args.max_test_samples,
    )

    # --------------------------------------------------------
    # Class weights
    #
    # ONLY training data is used.
    # --------------------------------------------------------

    pos_weight = (
        calculate_pos_weights(
            train_dataset
        )
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    if use_dapt:

        model, tokenizer = (
            load_dapt_model(
                model_name,
                dapt_checkpoint,
            )
        )

    else:

        model, tokenizer = (
            load_base_model(
                model_name
            )
        )

    print_model_parameters(
        model
    )

    # --------------------------------------------------------
    # Data collator
    # --------------------------------------------------------

    data_collator = (
        DSM5DataCollator(
            tokenizer
        )
    )

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        if use_dapt:

            output_dir = (
                OUTPUT_BASE
                / model_name
                / "dapt_seed42"
            )

        else:

            output_dir = (
                OUTPUT_BASE
                / model_name
                / "base_seed42"
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir = (
        RESULTS_BASE
        / model_name
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Training steps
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
    # Precision
    # --------------------------------------------------------

    cuda_available = (
        torch.cuda.is_available()
    )

    bf16_supported = (
        cuda_available
        and torch.cuda.is_bf16_supported()
    )

    use_bf16 = bf16_supported

    use_fp16 = (
        cuda_available
        and not bf16_supported
    )

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    training_args = TrainingArguments(

        output_dir=str(
            output_dir
        ),

        seed=SEED,

        data_seed=SEED,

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

        max_grad_norm=MAX_GRAD_NORM,

        # ----------------------------------------------------
        # Precision
        # ----------------------------------------------------

        fp16=use_fp16,

        bf16=use_bf16,

        tf32=cuda_available,

        # ----------------------------------------------------
        # Memory
        # ----------------------------------------------------

        gradient_checkpointing=True,

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model=(
            "eval_macro_f1"
        ),

        greater_is_better=True,

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logging_steps=50,

        report_to="none",

        # ----------------------------------------------------
        # DataLoader
        # ----------------------------------------------------

        dataloader_num_workers=0,

        remove_unused_columns=False,

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        optim="adamw_torch",

        # ----------------------------------------------------
        # Checkpoints
        # ----------------------------------------------------

        save_total_limit=2,

        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        prediction_loss_only=False,
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = WeightedBCETrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=(
            build_compute_metrics(
                args.threshold
            )
        ),

        pos_weight=pos_weight,
    )

    # --------------------------------------------------------
    # Configuration display
    # --------------------------------------------------------

    print()

    print(
        "=" * 70
    )

    print(
        "DSM-5 FINE-TUNING CONFIGURATION"
    )

    print(
        "=" * 70
    )

    print(
        f"Model                 : "
        f"{model_name}"
    )

    print(
        f"Base model            : "
        f"{BASE_MODELS[model_name]}"
    )

    print(
        f"Training mode         : "
        f"{training_mode}"
    )

    if use_dapt:

        print(
            f"DAPT checkpoint       : "
            f"{dapt_checkpoint}"
        )

    else:

        print(
            "DAPT checkpoint       : NONE"
        )

    print(
        "Task                  : "
        "9-label multi-label"
    )

    print(
        "Loss                  : "
        "Weighted BCEWithLogitsLoss"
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
        f"Test examples         : "
        f"{len(test_dataset):,}"
    )

    print(
        f"Batch size            : "
        f"{TRAIN_BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation : "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Effective batch size  : "
        f"{effective_batch_size}"
    )

    print(
        f"Learning rate         : "
        f"{args.learning_rate}"
    )

    print(
        f"Epochs                : "
        f"{args.num_train_epochs}"
    )

    print(
        f"Warmup steps          : "
        f"{warmup_steps}"
    )

    print(
        f"BF16                  : "
        f"{use_bf16}"
    )

    print(
        f"FP16                  : "
        f"{use_fp16}"
    )

    print(
        "Gradient checkpointing: True"
    )

    print(
        f"Threshold             : "
        f"{args.threshold}"
    )

    print(
        f"Random seed           : "
        f"{SEED}"
    )

    print(
        f"Total training steps  : "
        f"{total_training_steps}"
    )

    print(
        f"Output directory      : "
        f"{output_dir}"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print(
        "\nStarting DSM-5 fine-tuning..."
    )

    train_result = (
        trainer.train()
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print(
        "\nRunning validation..."
    )

    validation_results = (
        trainer.evaluate(
            eval_dataset=validation_dataset,
            metric_key_prefix="eval",
        )
    )

    print(
        "\nValidation results:"
    )

    print(
        json.dumps(
            validation_results,
            indent=4,
        )
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    print(
        "\nRunning FINAL TEST evaluation..."
    )

    test_results = (
        trainer.evaluate(
            eval_dataset=test_dataset,
            metric_key_prefix="test",
        )
    )

    print(
        "\nTest results:"
    )

    print(
        json.dumps(
            test_results,
            indent=4,
        )
    )

    # --------------------------------------------------------
    # Test predictions
    # --------------------------------------------------------

    print(
        "\nGenerating test predictions..."
    )

    prediction_output = (
        trainer.predict(
            test_dataset
        )
    )

    logits = (
        prediction_output.predictions
    )

    labels = (
        prediction_output.label_ids
    )

    final_metrics = calculate_metrics(
        logits,
        labels,
        args.threshold,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print(
        "\nSaving fine-tuned model..."
    )

    trainer.save_model(
        str(output_dir)
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results = {

        "project":
            "MindAdapt-XAI",

        "task":
            "DSM-5 Multi-Label Symptom Detection",

        "model":
            model_name,

        "base_model":
            BASE_MODELS[model_name],

        "training_mode":
            training_mode,

        "dapt_used":
            use_dapt,

        "dapt_checkpoint":
            (
                str(dapt_checkpoint)
                if dapt_checkpoint is not None
                else None
            ),

        "loss_function":
            "Weighted BCEWithLogitsLoss",

        "num_labels":
            NUM_LABELS,

        "labels":
            LABELS,

        "max_sequence_length":
            MAX_LENGTH,

        "learning_rate":
            args.learning_rate,

        "epochs":
            args.num_train_epochs,

        "batch_size":
            TRAIN_BATCH_SIZE,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION_STEPS,

        "effective_batch_size":
            effective_batch_size,

        "seed":
            SEED,

        "threshold":
            args.threshold,

        "train_examples":
            len(train_dataset),

        "validation_examples":
            len(validation_dataset),

        "test_examples":
            len(test_dataset),

        "positive_weights":
            pos_weight.tolist(),

        "training_metrics":
            train_result.metrics,

        "validation_metrics":
            validation_results,

        "test_metrics":
            test_results,

        "final_test_classification_metrics":
            final_metrics,
    }

    # --------------------------------------------------------
    # Different result filename for BASE vs DAPT
    # --------------------------------------------------------

    if use_dapt:

        result_filename = (
            f"{model_name}"
            "_dsm5_dapt_results.json"
        )

    else:

        result_filename = (
            f"{model_name}"
            "_dsm5_base_results.json"
        )

    result_file = (
        results_dir
        / result_filename
    )

    with open(
        result_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 FINE-TUNING COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nModel:"
    )

    print(
        model_name
    )

    print(
        f"\nTraining mode:"
    )

    print(
        training_mode
    )

    print(
        "\nFinal test metrics:"
    )

    for key, value in final_metrics.items():

        if isinstance(
            value,
            (int, float),
        ):

            print(
                f"{key:<35}"
                f"{value:.4f}"
            )

    print(
        "\nFine-tuned model saved to:"
    )

    print(
        output_dir
    )

    print(
        "\nResults saved to:"
    )

    print(
        result_file
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()