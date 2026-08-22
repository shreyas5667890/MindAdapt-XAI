import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from datasets import load_from_disk

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


# ============================================================
# MindAdapt-XAI
# Depression Detection Fine-Tuning
#
# Task:
#   Binary Depression Detection
#
# Labels:
#   0 = Non-depressed
#   1 = Depressed
#
# Models:
#   RoBERTa
#   DeBERTa-v3
#   ModernBERT
#
# IMPORTANT:
#   Data is ALREADY tokenized.
#   This script does NOT tokenize again.
# ============================================================


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {

    "roberta":
        "roberta-base",

    "deberta":
        "microsoft/deberta-v3-base",

    "modernbert":
        "answerdotai/ModernBERT-base",
}


# ============================================================
# PATHS
# ============================================================

TOKENIZED_BASE = Path(
    "data/downstream/depression_detection/tokenized"
)

MODEL_OUTPUT_BASE = Path(
    "models/downstream/depression_detection"
)

RESULTS_BASE = Path(
    "results/downstream_analysis/depression_detection"
)


# ============================================================
# CONSTANTS
# ============================================================

SEED = 42

NUM_LABELS = 2

MAX_LENGTH = 512

TRAIN_BATCH_SIZE = 16

EVAL_BATCH_SIZE = 8

GRADIENT_ACCUMULATION_STEPS = 2

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

NUM_EPOCHS = 3

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI "
            "Depression Detection Fine-Tuning"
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
        help="Encoder model to fine-tune",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=LEARNING_RATE,
        help="Learning rate",
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=NUM_EPOCHS,
        help="Number of training epochs",
    )

    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=TRAIN_BATCH_SIZE,
        help="Per-device training batch size",
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=EVAL_BATCH_SIZE,
        help="Per-device evaluation batch size",
    )

    parser.add_argument(
        "--gradient_accumulation",
        type=int,
        default=GRADIENT_ACCUMULATION_STEPS,
        help="Gradient accumulation steps",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Custom model output directory",
    )

    return parser.parse_args()


# ============================================================
# RANDOM SEED
# ============================================================

def initialize_seed():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

    set_seed(SEED)


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_information():

    print()
    print("=" * 70)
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

    else:

        print(
            "CUDA is NOT available."
        )

    print("=" * 70)


# ============================================================
# LOAD TOKENIZED DATASET
# ============================================================

def load_tokenized_split(
    model_name,
    split_name,
):

    path = (
        TOKENIZED_BASE
        / model_name
        / split_name
    )

    print(
        f"\nLoading {split_name} dataset:"
    )

    print(path)

    if not path.exists():

        raise FileNotFoundError(
            f"\nTokenized dataset not found:\n"
            f"{path}\n\n"
            f"Run the tokenization script first."
        )

    dataset = load_from_disk(
        str(path)
    )

    print(
        f"Records loaded:"
        f" {len(dataset):,}"
    )

    return dataset


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(
    dataset,
    split_name,
):

    print(
        f"\nValidating {split_name} dataset..."
    )

    required_columns = [
        "input_ids",
        "attention_mask",
        "label",
    ]

    for column in required_columns:

        if column not in dataset.column_names:

            raise ValueError(
                f"Required column "
                f"'{column}' missing from "
                f"{split_name} dataset.\n"
                f"Available columns: "
                f"{dataset.column_names}"
            )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = np.array(
        dataset["label"]
    )

    unique_labels = sorted(
        np.unique(labels).tolist()
    )

    print(
        f"Labels found:"
        f" {unique_labels}"
    )

    if not set(
        unique_labels
    ).issubset({0, 1}):

        raise ValueError(
            f"Invalid labels detected "
            f"in {split_name}: "
            f"{unique_labels}"
        )

    # --------------------------------------------------------
    # Empty input IDs
    # --------------------------------------------------------

    empty_sequences = sum(
        1
        for ids in dataset["input_ids"]
        if len(ids) == 0
    )

    print(
        f"Empty sequences:"
        f" {empty_sequences}"
    )

    if empty_sequences > 0:

        raise ValueError(
            f"{split_name} contains "
            f"empty token sequences."
        )

    print(
        f"{split_name.capitalize()} "
        f"validation: PASS"
    )


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def configure_model(
    model_name,
):

    model_id = MODELS[
        model_name
    ]

    print(
        "\nLoading base encoder:"
    )

    print(
        f"  {model_id}"
    )

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    config = AutoConfig.from_pretrained(
        model_id
    )

    config.num_labels = NUM_LABELS

    config.problem_type = (
        "single_label_classification"
    )

    # --------------------------------------------------------
    # Load classification model
    # --------------------------------------------------------

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            model_id,
            config=config,
        )
    )

    return model


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer(
    model_name,
):

    model_id = MODELS[
        model_name
    ]

    print(
        "\nLoading tokenizer:"
    )

    print(
        f"  {model_id}"
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
    )

    return tokenizer


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    predictions,
):

    logits = predictions.predictions

    labels = predictions.label_ids

    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    logits_tensor = torch.tensor(
        logits
    )

    probabilities = torch.softmax(
        logits_tensor,
        dim=-1,
    ).numpy()

    predicted_labels = np.argmax(
        probabilities,
        axis=1,
    )

    positive_probabilities = (
        probabilities[:, 1]
    )

    # --------------------------------------------------------
    # Classification metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        labels,
        predicted_labels,
    )

    precision = precision_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    recall = recall_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    f1 = f1_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    try:

        roc_auc = roc_auc_score(
            labels,
            positive_probabilities,
        )

    except ValueError:

        roc_auc = None

    # --------------------------------------------------------
    # PR-AUC
    # --------------------------------------------------------

    try:

        pr_auc = average_precision_score(
            labels,
            positive_probabilities,
        )

    except ValueError:

        pr_auc = None

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        labels,
        predicted_labels,
        labels=[
            0,
            1,
        ],
    )

    tn = int(cm[0, 0])

    fp = int(cm[0, 1])

    fn = int(cm[1, 0])

    tp = int(cm[1, 1])

    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    if (
        tn + fp
    ) > 0:

        specificity = (
            tn
            / (tn + fp)
        )

    else:

        specificity = 0.0

    return {

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1":
            float(f1),

        "roc_auc":
            (
                float(roc_auc)
                if roc_auc is not None
                else None
            ),

        "pr_auc":
            (
                float(pr_auc)
                if pr_auc is not None
                else None
            ),

        "specificity":
            float(specificity),

        "true_negative":
            tn,

        "false_positive":
            fp,

        "false_negative":
            fn,

        "true_positive":
            tp,

        "confusion_matrix": [
            [
                tn,
                fp,
            ],
            [
                fn,
                tp,
            ],
        ],
    }


# ============================================================
# METRICS WRAPPER
# ============================================================

def compute_metrics(
    eval_prediction,
):

    return calculate_metrics(
        eval_prediction
    )


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

def create_training_arguments(
    args,
    output_dir,
    train_size,
):

    effective_batch_size = (
        args.train_batch_size
        * args.gradient_accumulation
    )

    steps_per_epoch = math.ceil(
        train_size
        / effective_batch_size
    )

    total_steps = math.ceil(
        steps_per_epoch
        * args.epochs
    )

    warmup_steps = max(
        1,
        int(
            total_steps
            * WARMUP_RATIO
        ),
    )

    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )

    use_fp16 = (
        torch.cuda.is_available()
        and not use_bf16
    )

    use_tf32 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(
            0
        )[0] >= 8
    )

    print()
    print("=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)

    print(
        f"Epochs                : "
        f"{args.epochs}"
    )

    print(
        f"Training batch size    : "
        f"{args.train_batch_size}"
    )

    print(
        f"Evaluation batch size  : "
        f"{args.eval_batch_size}"
    )

    print(
        f"Gradient accumulation  : "
        f"{args.gradient_accumulation}"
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
        f"Weight decay           : "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"Warmup steps           : "
        f"{warmup_steps}"
    )

    print(
        f"Estimated total steps  : "
        f"{total_steps}"
    )

    print(
        f"BF16                   : "
        f"{use_bf16}"
    )

    print(
        f"FP16                   : "
        f"{use_fp16}"
    )

    print(
        f"TF32                   : "
        f"{use_tf32}"
    )

    print("=" * 70)

    return TrainingArguments(

        output_dir=str(
            output_dir
        ),

        num_train_epochs=args.epochs,

        per_device_train_batch_size=(
            args.train_batch_size
        ),

        per_device_eval_batch_size=(
            args.eval_batch_size
        ),

        gradient_accumulation_steps=(
            args.gradient_accumulation
        ),

        learning_rate=args.learning_rate,

        weight_decay=WEIGHT_DECAY,

        warmup_steps=warmup_steps,

        lr_scheduler_type="linear",

        max_grad_norm=MAX_GRAD_NORM,

        # ----------------------------------------------------
        # Precision
        # ----------------------------------------------------

        bf16=use_bf16,

        fp16=use_fp16,

        tf32=use_tf32,

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        eval_strategy="epoch",

        save_strategy="epoch",

        logging_strategy="steps",

        logging_steps=100,

        # ----------------------------------------------------
        # Saving
        # ----------------------------------------------------

        save_total_limit=2,

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        # ----------------------------------------------------
        # Performance
        # ----------------------------------------------------

        dataloader_num_workers=0,

        dataloader_pin_memory=True,

        # ----------------------------------------------------
        # Reproducibility
        # ----------------------------------------------------

        seed=SEED,

        data_seed=SEED,

        # ----------------------------------------------------
        # Reporting
        # ----------------------------------------------------

        report_to="none",

        remove_unused_columns=True,

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        optim="adamw_torch",

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logging_first_step=True,

        # ----------------------------------------------------
        # Best model
        # ----------------------------------------------------

        #metric_for_best_model="f1",

        #greater_is_better=True,
    )


# ============================================================
# PRINT FINAL METRICS
# ============================================================

def print_metrics(
    metrics,
):

    print()
    print("=" * 70)
    print("FINAL TEST METRICS")
    print("=" * 70)

    ordered_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]

    for key in ordered_metrics:

        value = metrics.get(
            key
        )

        if value is None:

            print(
                f"{key:<25} "
                f"N/A"
            )

        elif isinstance(
            value,
            float,
        ):

            print(
                f"{key:<25} "
                f"{value:.4f}"
            )

        else:

            print(
                f"{key:<25} "
                f"{value}"
            )

    print()
    print(
        "Confusion matrix:"
    )

    print(
        np.array(
            metrics[
                "confusion_matrix"
            ]
        )
    )

    print("=" * 70)


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    model_name,
    args,
    train_metrics,
    validation_metrics,
    test_metrics,
    output_dir,
):

    RESULTS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_file = (
        RESULTS_BASE
        / f"{model_name}_depression_results.json"
    )

    results = {

        "project":
            "MindAdapt-XAI",

        "task":
            "Depression Detection",

        "model":
            model_name,

        "huggingface_model":
            MODELS[
                model_name
            ],

        "training_mode":
            "DAPT"
            if model_name
            in [
                "roberta",
                "modernbert",
            ]
            else "BASE",

        "seed":
            SEED,

        "sequence_length":
            MAX_LENGTH,

        "learning_rate":
            args.learning_rate,

        "epochs":
            args.epochs,

        "train_batch_size":
            args.train_batch_size,

        "gradient_accumulation":
            args.gradient_accumulation,

        "train_metrics":
            train_metrics,

        "validation_metrics":
            validation_metrics,

        "test_metrics":
            test_metrics,

        "model_output":
            str(output_dir),
    }

    with open(
        result_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return result_file


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    initialize_seed()

    model_name = args.model

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print("=" * 70)
    print(
        "MindAdapt-XAI"
    )
    print(
        "Depression Detection Fine-Tuning"
    )
    print("=" * 70)

    print(
        f"\nSelected model:"
        f" {model_name}"
    )

    print(
        f"Hugging Face model:"
        f" {MODELS[model_name]}"
    )

    print(
        f"\nTraining mode:"
        f" "
        f"{'DAPT' if model_name in ['roberta', 'modernbert'] else 'BASE'}"
    )

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    print_gpu_information()

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        output_dir = (
            MODEL_OUTPUT_BASE
            / model_name
            / "seed42"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print_section(
        "LOADING TOKENIZED DATASETS"
    )

    train_dataset = (
        load_tokenized_split(
            model_name,
            "train",
        )
    )

    validation_dataset = (
        load_tokenized_split(
            model_name,
            "validation",
        )
    )

    test_dataset = (
        load_tokenized_split(
            model_name,
            "test",
        )
    )

    # --------------------------------------------------------
    # Validate datasets
    # --------------------------------------------------------

    print_section(
        "DATASET VALIDATION"
    )

    validate_dataset(
        train_dataset,
        "train",
    )

    validate_dataset(
        validation_dataset,
        "validation",
    )

    validate_dataset(
        test_dataset,
        "test",
    )

    # --------------------------------------------------------
    # Dataset sizes
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Training examples   : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples : "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test examples       : "
        f"{len(test_dataset):,}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = load_tokenizer(
        model_name
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print_section(
        "LOADING MODEL"
    )

    model = configure_model(
        model_name
    )

    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    total_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"\nTotal parameters:"
        f" {total_parameters:,}"
    )

    print(
        f"Trainable parameters:"
        f" {trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    training_args = (
        create_training_arguments(
            args,
            output_dir,
            len(train_dataset),
        )
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        compute_metrics=compute_metrics,
    )

    # --------------------------------------------------------
    # Initial validation
    # --------------------------------------------------------

    print_section(
        "INITIAL VALIDATION"
    )

    initial_validation = (
        trainer.evaluate(
            eval_dataset=
            validation_dataset
        )
    )

    print(
        "\nInitial validation:"
    )

    print(
        initial_validation
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STARTING DEPRESSION DETECTION TRAINING"
    )
    print("=" * 70)

    print(
        "\nTraining..."
    )

    train_result = trainer.train()

    train_metrics = (
        train_result.metrics
    )

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    print()
    print(
        "Best checkpoint:"
    )

    print(
        trainer.state.best_model_checkpoint
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print_section(
        "FINAL VALIDATION"
    )

    validation_output = (
        trainer.evaluate(
            eval_dataset=
            validation_dataset
        )
    )

    print(
        validation_output
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION"
    )

    test_output = (
        trainer.predict(
            test_dataset
        )
    )

    test_metrics = (
        test_output.metrics
    )

    # --------------------------------------------------------
    # Calculate detailed metrics
    # --------------------------------------------------------

    detailed_test_metrics = (
        calculate_metrics(
            test_output
        )
    )

    # --------------------------------------------------------
    # Print metrics
    # --------------------------------------------------------

    print_metrics(
        detailed_test_metrics
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "SAVING FINE-TUNED MODEL..."
    )

    print(
        "=" * 70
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

    result_file = save_results(
        model_name=model_name,
        args=args,
        train_metrics=train_metrics,
        validation_metrics=
            validation_output,
        test_metrics=
            detailed_test_metrics,
        output_dir=output_dir,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "DEPRESSION DETECTION FINE-TUNING COMPLETED"
    )
    print("=" * 70)

    print(
        f"\nModel:"
        f"\n{model_name}"
    )

    print(
        f"\nTraining mode:"
        f"\n"
        f"{'DAPT' if model_name in ['roberta', 'modernbert'] else 'BASE'}"
    )

    print(
        "\nFinal test metrics:"
    )

    for key, value in (
        detailed_test_metrics.items()
    ):

        if key == "confusion_matrix":
            continue

        if isinstance(
            value,
            float,
        ):

            print(
                f"{key:<25}"
                f"{value:.4f}"
            )

        else:

            print(
                f"{key:<25}"
                f"{value}"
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