import json
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


# ============================================================
# MindAdapt-XAI
# Depression Severity Fine-Tuning
# ModernBERT
#
# Task:
#   4-class single-label classification
#
# Labels:
#   0 = minimum
#   1 = mild
#   2 = moderate
#   3 = severe
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "answerdotai/ModernBERT-base"

MODEL_KEY = "modernbert"

NUM_LABELS = 4

MAX_LENGTH = 512

SEED = 42

BATCH_SIZE = 8

EVAL_BATCH_SIZE = 16

LEARNING_RATE = 2e-5

NUM_EPOCHS = 3

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.1

GRADIENT_ACCUMULATION_STEPS = 2

FP16 = torch.cuda.is_available()

BF16 = (
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
)


# ============================================================
# PATHS
# ============================================================

TOKENIZED_DIR = Path(
    "data/downstream/depression_severity/tokenized"
) / MODEL_KEY

OUTPUT_DIR = Path(
    "models/downstream/depression_severity"
) / MODEL_KEY / f"seed{SEED}"

RESULTS_DIR = Path(
    "results/downstream/depression_severity"
) / MODEL_KEY


TRAIN_DIR = TOKENIZED_DIR / "train"

VALIDATION_DIR = TOKENIZED_DIR / "validation"

TEST_DIR = TOKENIZED_DIR / "test"


# ============================================================
# LABEL INFORMATION
# ============================================================

LABEL_NAMES = {
    0: "minimum",
    1: "mild",
    2: "moderate",
    3: "severe",
}

ID2LABEL = {
    key: value
    for key, value in LABEL_NAMES.items()
}

LABEL2ID = {
    value: key
    for key, value in LABEL_NAMES.items()
}


# ============================================================
# PRINT HELPERS
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    set_seed(seed)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_prediction):

    predictions, labels = eval_prediction

    if isinstance(
        predictions,
        tuple,
    ):

        predictions = predictions[0]

    predicted_labels = np.argmax(
        predictions,
        axis=-1,
    )

    accuracy = accuracy_score(
        labels,
        predicted_labels,
    )

    macro_f1 = f1_score(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        labels,
        predicted_labels,
        average="weighted",
        zero_division=0,
    )

    macro_precision = precision_score(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(
            macro_precision
        ),
        "macro_recall": float(
            macro_recall
        ),
    }


# ============================================================
# DETAILED TEST METRICS
# ============================================================

def calculate_detailed_metrics(
    predictions,
    labels,
):

    predicted_labels = np.argmax(
        predictions,
        axis=-1,
    )

    report = classification_report(
        labels,
        predicted_labels,
        labels=list(
            LABEL_NAMES.keys()
        ),
        target_names=list(
            LABEL_NAMES.values()
        ),
        output_dict=True,
        zero_division=0,
    )

    metrics = {}

    metrics["accuracy"] = float(
        accuracy_score(
            labels,
            predicted_labels,
        )
    )

    metrics["macro_f1"] = float(
        f1_score(
            labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    metrics["weighted_f1"] = float(
        f1_score(
            labels,
            predicted_labels,
            average="weighted",
            zero_division=0,
        )
    )

    metrics["macro_precision"] = float(
        precision_score(
            labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    metrics["macro_recall"] = float(
        recall_score(
            labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    for label_id, label_name in LABEL_NAMES.items():

        if label_name not in report:

            continue

        class_metrics = report[
            label_name
        ]

        metrics[
            f"{label_name}_precision"
        ] = float(
            class_metrics[
                "precision"
            ]
        )

        metrics[
            f"{label_name}_recall"
        ] = float(
            class_metrics[
                "recall"
            ]
        )

        metrics[
            f"{label_name}_f1"
        ] = float(
            class_metrics[
                "f1-score"
            ]
        )

        metrics[
            f"{label_name}_support"
        ] = int(
            class_metrics[
                "support"
            ]
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        labels,
        predicted_labels,
        labels=list(
            LABEL_NAMES.keys()
        ),
    )

    metrics[
        "confusion_matrix"
    ] = cm.tolist()

    return (
        metrics,
        predicted_labels,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "Depression Severity Fine-Tuning"
    )

    print(
        "ModernBERT"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Seeds
    # --------------------------------------------------------

    set_all_seeds(
        SEED
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print_section(
        "CONFIGURATION"
    )

    print(
        f"Model              : "
        f"{MODEL_NAME}"
    )

    print(
        f"Task               : "
        f"4-class severity classification"
    )

    print(
        f"Maximum sequence   : "
        f"{MAX_LENGTH}"
    )

    print(
        f"Seed               : "
        f"{SEED}"
    )

    print(
        f"Batch size         : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Evaluation batch   : "
        f"{EVAL_BATCH_SIZE}"
    )

    print(
        f"Learning rate      : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Epochs             : "
        f"{NUM_EPOCHS}"
    )

    print(
        f"Weight decay       : "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"Device             : "
        f"{device}"
    )

    print(
        f"FP16               : "
        f"{FP16}"
    )

    print(
        f"BF16               : "
        f"{BF16}"
    )

    # --------------------------------------------------------
    # Check directories
    # --------------------------------------------------------

    print_section(
        "CHECKING TOKENIZED DATA"
    )

    required_dirs = [
        TRAIN_DIR,
        VALIDATION_DIR,
        TEST_DIR,
    ]

    for directory in required_dirs:

        if not directory.exists():

            raise FileNotFoundError(
                f"Tokenized dataset not found:\n"
                f"{directory}"
            )

        print(
            f"✓ {directory}"
        )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print_section(
        "LOADING TOKENIZED DATASETS"
    )

    train_dataset = load_from_disk(
        str(TRAIN_DIR)
    )

    validation_dataset = load_from_disk(
        str(VALIDATION_DIR)
    )

    test_dataset = load_from_disk(
        str(TEST_DIR)
    )

    print(
        f"Train:"
        f" {len(train_dataset):,}"
    )

    print(
        f"Validation:"
        f" {len(validation_dataset):,}"
    )

    print(
        f"Test:"
        f" {len(test_dataset):,}"
    )

    # --------------------------------------------------------
    # Dataset columns
    # --------------------------------------------------------

    print(
        "\nDataset columns:"
    )

    print(
        train_dataset.column_names
    )

    if "labels" not in train_dataset.column_names:

        raise ValueError(
            "The tokenized dataset does not "
            "contain the 'labels' column."
        )

    # --------------------------------------------------------
    # Verify labels
    # --------------------------------------------------------

    print_section(
        "LABEL VALIDATION"
    )

    train_labels = np.array(
        train_dataset["labels"]
    )

    validation_labels = np.array(
        validation_dataset["labels"]
    )

    test_labels = np.array(
        test_dataset["labels"]
    )

    all_labels = np.concatenate(
        [
            train_labels,
            validation_labels,
            test_labels,
        ]
    )

    unique_labels = sorted(
        np.unique(
            all_labels
        ).tolist()
    )

    print(
        f"Unique labels:"
        f" {unique_labels}"
    )

    if unique_labels != [
        0,
        1,
        2,
        3,
    ]:

        raise ValueError(
            "Expected labels "
            "[0, 1, 2, 3]. "
            f"Found: {unique_labels}"
        )

    print(
        "Label validation: PASS"
    )

    print(
        "\nLabel mapping:"
    )

    for label_id, label_name in LABEL_NAMES.items():

        count = int(
            (
                all_labels
                == label_id
            ).sum()
        )

        print(
            f"  {label_id} = "
            f"{label_name:<10}"
            f" {count:,}"
        )

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    print_section(
        "LOADING MODERNBERT TOKENIZER"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    print(
        f"Tokenizer:"
        f" {tokenizer.__class__.__name__}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print_section(
        "LOADING MODERNBERT MODEL"
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=NUM_LABELS,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
    )

    print(
        "ModernBERT classification model loaded."
    )

    # --------------------------------------------------------
    # Data collator
    # --------------------------------------------------------

    data_collator = (
        DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8
            if torch.cuda.is_available()
            else None,
        )
    )

    # --------------------------------------------------------
    # Output directories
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
    # Training arguments
    # --------------------------------------------------------

    print_section(
        "CREATING TRAINING CONFIGURATION"
    )

    training_args = TrainingArguments(
        output_dir=str(
            OUTPUT_DIR
        ),

        num_train_epochs=NUM_EPOCHS,

        per_device_train_batch_size=(
            BATCH_SIZE
        ),

        per_device_eval_batch_size=(
            EVAL_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        learning_rate=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        warmup_ratio=WARMUP_RATIO,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="macro_f1",

        greater_is_better=True,

        logging_strategy="steps",

        logging_steps=100,

        save_total_limit=2,

        fp16=(
            FP16
            and not BF16
        ),

        bf16=BF16,

        report_to="none",

        seed=SEED,

        data_seed=SEED,

        remove_unused_columns=False,

        optim="adamw_torch",

    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        tokenizer=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print_section(
        "STARTING MODERNBERT SEVERITY TRAINING"
    )

    print(
        "Training..."
    )

    train_result = trainer.train()

    print(
        "\nTraining completed."
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print_section(
        "VALIDATION EVALUATION"
    )

    validation_metrics = (
        trainer.evaluate(
            eval_dataset=validation_dataset
        )
    )

    for key, value in validation_metrics.items():

        if isinstance(
            value,
            (int, float),
        ):

            print(
                f"{key:<30}"
                f"{value:.4f}"
            )

    # --------------------------------------------------------
    # Test prediction
    # --------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION"
    )

    prediction_output = (
        trainer.predict(
            test_dataset
        )
    )

    test_logits = (
        prediction_output.predictions
    )

    test_labels = (
        prediction_output.label_ids
    )

    test_metrics, predicted_labels = (
        calculate_detailed_metrics(
            test_logits,
            test_labels,
        )
    )

    print(
        "\nFinal test metrics:"
    )

    for key, value in test_metrics.items():

        if key == "confusion_matrix":

            continue

        print(
            f"{key:<35}"
            f"{value:.4f}"
            if isinstance(
                value,
                float,
            )
            else
            f"{key:<35}"
            f"{value}"
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print_section(
        "CONFUSION MATRIX"
    )

    cm = np.array(
        test_metrics[
            "confusion_matrix"
        ]
    )

    print(
        "Rows = Actual"
    )

    print(
        "Columns = Predicted"
    )

    print()

    print(
        f"{'':>12}"
        + "".join(
            f"{LABEL_NAMES[i]:>12}"
            for i in range(
                NUM_LABELS
            )
        )
    )

    for i in range(
        NUM_LABELS
    ):

        print(
            f"{LABEL_NAMES[i]:>12}"
            + "".join(
                f"{cm[i, j]:>12}"
                for j in range(
                    NUM_LABELS
                )
            )
        )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print_section(
        "SAVING FINE-TUNED MODEL"
    )

    trainer.save_model(
        str(
            OUTPUT_DIR
        )
    )

    tokenizer.save_pretrained(
        str(
            OUTPUT_DIR
        )
    )

    print(
        f"Model saved to:"
    )

    print(
        f"  {OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results = {

        "project": (
            "MindAdapt-XAI"
        ),

        "task": (
            "Depression Severity Prediction"
        ),

        "model": MODEL_KEY,

        "base_model": MODEL_NAME,

        "training_mode": "BASE",

        "seed": SEED,

        "num_labels": NUM_LABELS,

        "label_mapping": LABEL_NAMES,

        "max_sequence_length": (
            MAX_LENGTH
        ),

        "training_configuration": {

            "learning_rate": (
                LEARNING_RATE
            ),

            "epochs": (
                NUM_EPOCHS
            ),

            "train_batch_size": (
                BATCH_SIZE
            ),

            "evaluation_batch_size": (
                EVAL_BATCH_SIZE
            ),

            "gradient_accumulation_steps": (
                GRADIENT_ACCUMULATION_STEPS
            ),

            "weight_decay": (
                WEIGHT_DECAY
            ),

            "warmup_ratio": (
                WARMUP_RATIO
            ),

            "fp16": FP16,

            "bf16": BF16,
        },

        "dataset_sizes": {

            "train": len(
                train_dataset
            ),

            "validation": len(
                validation_dataset
            ),

            "test": len(
                test_dataset
            ),
        },

        "validation_metrics": {
            key: float(value)
            for key, value
            in validation_metrics.items()
            if isinstance(
                value,
                (int, float),
            )
        },

        "test_metrics": test_metrics,

        "model_output": str(
            OUTPUT_DIR
        ),

        "training_log_history": (
            trainer.state.log_history
        ),
    }

    results_path = (
        RESULTS_DIR
        / "modernbert_severity_results.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print_section(
        "DEPRESSION SEVERITY FINE-TUNING COMPLETED"
    )

    print(
        "\nModel:"
    )

    print(
        "  ModernBERT"
    )

    print(
        "\nFinal test metrics:"
    )

    print(
        f"  Accuracy       : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"  Macro F1       : "
        f"{test_metrics['macro_f1']:.4f}"
    )

    print(
        f"  Weighted F1    : "
        f"{test_metrics['weighted_f1']:.4f}"
    )

    print(
        f"  Macro Precision: "
        f"{test_metrics['macro_precision']:.4f}"
    )

    print(
        f"  Macro Recall   : "
        f"{test_metrics['macro_recall']:.4f}"
    )

    print(
        "\nFine-tuned model saved to:"
    )

    print(
        f"  {OUTPUT_DIR}"
    )

    print(
        "\nResults saved to:"
    )

    print(
        f"  {results_path}"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()