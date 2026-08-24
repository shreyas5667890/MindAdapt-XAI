import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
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
# Depression Severity Fine-Tuning
# ModernBERT + DAPT
# RESUMABLE TRAINING
# ============================================================


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "modernbert"

BASE_MODEL = "answerdotai/ModernBERT-base"

NUM_LABELS = 4

SEED = 42


# ============================================================
# DAPT CHECKPOINT
#
# THIS IS THE ORIGINAL 1,000,000-STEP DAPT CHECKPOINT.
#
# It is used ONLY when starting the downstream fine-tuning
# for the first time.
# ============================================================

DAPT_CHECKPOINT = Path(
    "models/dapt/modernbert/1000000_seed42"
)

DAPT_WEIGHTS = (
    DAPT_CHECKPOINT / "model.safetensors"
)


# ============================================================
# TOKENIZED DATA
# ============================================================

TOKENIZED_DIR = Path(
    "data/downstream/depression_severity/tokenized/modernbert"
)

TRAIN_DIR = (
    TOKENIZED_DIR / "train"
)

VALIDATION_DIR = (
    TOKENIZED_DIR / "validation"
)

TEST_DIR = (
    TOKENIZED_DIR / "test"
)


# ============================================================
# OUTPUT
#
# IMPORTANT:
# This directory contains the downstream fine-tuning
# checkpoints.
#
# Example:
#
# dapt_1000000_seed42/
# ├── checkpoint-500/
# ├── checkpoint-1000/
# └── checkpoint-1500/
#
# A downstream checkpoint is used for resuming ONLY when
# explicitly supplied through --resume_checkpoint.
# ============================================================

OUTPUT_DIR = Path(
    "models/downstream/depression_severity/"
    "modernbert/dapt_1000000_seed42"
)

RESULTS_DIR = Path(
    "results/downstream/depression_severity/"
    "modernbert"
)

RESULTS_FILE = (
    RESULTS_DIR
    / "modernbert_severity_dapt_results.json"
)


# ============================================================
# LABEL MAPPING
# ============================================================

LABEL2ID = {
    "minimum": 0,
    "mild": 1,
    "moderate": 2,
    "severe": 3,
}

ID2LABEL = {
    0: "minimum",
    1: "mild",
    2: "moderate",
    3: "severe",
}

LABEL_NAMES = [
    "minimum",
    "mild",
    "moderate",
    "severe",
]


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

MAX_LENGTH = 512

TRAIN_BATCH_SIZE = 8

EVAL_BATCH_SIZE = 8

GRADIENT_ACCUMULATION_STEPS = 4

LEARNING_RATE = 1e-5

NUM_EPOCHS = 3

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0


# ============================================================
# PRINT HELPER
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_information():

    print_section(
        "GPU INFORMATION"
    )

    if torch.cuda.is_available():

        gpu_name = (
            torch.cuda.get_device_name(0)
        )

        gpu_memory = (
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
            f"{gpu_memory:.2f} GB"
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
            "CUDA available   : NO"
        )


# ============================================================
# CHECK DAPT CHECKPOINT
# ============================================================

def validate_dapt_checkpoint():

    print_section(
        "DAPT CHECKPOINT VALIDATION"
    )

    print(
        "DAPT checkpoint:"
    )

    print(
        DAPT_CHECKPOINT
    )

    if not DAPT_CHECKPOINT.exists():

        raise FileNotFoundError(
            "\nDAPT checkpoint directory "
            "does not exist:\n"
            f"{DAPT_CHECKPOINT}"
        )

    if not DAPT_CHECKPOINT.is_dir():

        raise ValueError(
            "DAPT checkpoint is not a directory:\n"
            f"{DAPT_CHECKPOINT}"
        )

    print(
        "\n✓ Checkpoint directory found"
    )

    config_file = (
        DAPT_CHECKPOINT
        / "config.json"
    )

    if not config_file.exists():

        raise FileNotFoundError(
            "\nconfig.json not found:\n"
            f"{config_file}"
        )

    print(
        "✓ config.json found"
    )

    if not DAPT_WEIGHTS.exists():

        raise FileNotFoundError(
            "\nExpected DAPT weights not found:\n"
            f"{DAPT_WEIGHTS}"
        )

    print(
        "✓ model.safetensors found"
    )

    size_gb = (
        DAPT_WEIGHTS.stat().st_size
        / (1024 ** 3)
    )

    print(
        f"  Size: {size_gb:.2f} GB"
    )

    print(
        "\nDAPT checkpoint validation: PASS"
    )


# ============================================================
# FIND DOWNSTREAM CHECKPOINT
# ============================================================
#
# This is the important new function.
#
# It searches OUTPUT_DIR for:
#
# checkpoint-500
# checkpoint-1000
# checkpoint-1500
# ...
#
# and returns the latest checkpoint.
# ============================================================

def find_resume_checkpoint(resume_checkpoint=None):

    print_section(
        "CHECKING FOR RESUME CHECKPOINT"
    )

    # --------------------------------------------------------
    # Explicit checkpoint supplied through CLI
    # --------------------------------------------------------
    if resume_checkpoint is not None:

        checkpoint_path = Path(resume_checkpoint)

        print("CLI resume checkpoint:")
        print(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "\nThe checkpoint supplied through CLI does not exist:\n"
                f"{checkpoint_path}"
            )

        if not checkpoint_path.is_dir():
            raise ValueError(
                "\nThe supplied resume checkpoint is not a directory:\n"
                f"{checkpoint_path}"
            )

        trainer_state = checkpoint_path / "trainer_state.json"

        if not trainer_state.exists():
            raise FileNotFoundError(
                "\nThe supplied directory does not appear to be a "
                "Trainer checkpoint because trainer_state.json is missing:\n"
                f"{checkpoint_path}"
            )

        print("\n✓ CLI checkpoint found")
        print("✓ trainer_state.json found")

        print("\nRESUME MODE")
        print("Resuming from:")
        print(checkpoint_path)

        return checkpoint_path

    # --------------------------------------------------------
    # No checkpoint supplied -> always start fresh
    # --------------------------------------------------------
    print("No --resume_checkpoint supplied.")

    print("\nNEW TRAINING MODE")

    print("Starting from the DAPT checkpoint:")
    print(DAPT_CHECKPOINT)

    return None


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI ModernBERT depression severity "
            "fine-tuning with optional explicit checkpoint resume."
        )
    )

    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default=None,
        help=(
            "Path to an existing downstream Trainer checkpoint. "
            "If omitted, training starts fresh from the DAPT checkpoint."
        ),
    )

    return parser.parse_args()


# ============================================================
# LOAD TOKENIZED DATA
# ============================================================

def load_datasets():

    print_section(
        "LOADING TOKENIZED SEVERITY DATA"
    )

    for path in [
        TRAIN_DIR,
        VALIDATION_DIR,
        TEST_DIR,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                "\nTokenized dataset not found:\n"
                f"{path}"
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
        f"Train      : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation : "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test       : "
        f"{len(test_dataset):,}"
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
    )


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(
    train_dataset,
    validation_dataset,
    test_dataset,
):

    print_section(
        "TOKENIZED DATASET VALIDATION"
    )

    required_columns = [
        "input_ids",
        "attention_mask",
        "labels",
    ]

    datasets = {
        "train": train_dataset,
        "validation": validation_dataset,
        "test": test_dataset,
    }

    for split_name, dataset in datasets.items():

        print(
            f"\n{split_name.upper()}"
        )

        for column in required_columns:

            if column not in dataset.column_names:

                raise ValueError(
                    f"{split_name} is missing "
                    f"column: {column}"
                )

        if len(dataset) == 0:

            raise ValueError(
                f"{split_name} dataset is empty."
            )

        labels = dataset["labels"]

        unique_labels = sorted(
            set(
                int(x)
                for x in labels
            )
        )

        print(
            f"Records : "
            f"{len(dataset):,}"
        )

        print(
            f"Labels  : "
            f"{unique_labels}"
        )

        if not set(
            unique_labels
        ).issubset(
            {0, 1, 2, 3}
        ):

            raise ValueError(
                f"Invalid labels in "
                f"{split_name}: "
                f"{unique_labels}"
            )

    print(
        "\nDataset validation: PASS"
    )


# ============================================================
# LOAD TOKENIZER
# ============================================================

def load_tokenizer():

    print_section(
        "LOADING MODERNBERT TOKENIZER"
    )

    print(
        "Tokenizer source:"
    )

    print(
        BASE_MODEL
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            BASE_MODEL,
            use_fast=True,
        )
    )

    print(
        f"Tokenizer class:"
        f" {tokenizer.__class__.__name__}"
    )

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
                "Tokenizer has no padding token."
            )

    return tokenizer


# ============================================================
# LOAD DAPT MODEL
# ============================================================

def load_dapt_model():

    print_section(
        "LOADING DAPT-TRAINED MODERNBERT"
    )

    print(
        "Loading configuration from:"
    )

    print(
        DAPT_CHECKPOINT
    )

    config = (
        AutoConfig.from_pretrained(
            str(DAPT_CHECKPOINT),
            local_files_only=True,
        )
    )

    print(
        f"Original model type:"
        f" {config.model_type}"
    )

    config.num_labels = NUM_LABELS

    config.problem_type = (
        "single_label_classification"
    )

    config.id2label = ID2LABEL

    config.label2id = LABEL2ID

    print(
        "\nLoading DAPT model.safetensors..."
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(DAPT_CHECKPOINT),
            config=config,
            local_files_only=True,
            ignore_mismatched_sizes=True,
        )
    )

    model.config.num_labels = (
        NUM_LABELS
    )

    model.config.problem_type = (
        "single_label_classification"
    )

    model.config.id2label = ID2LABEL

    model.config.label2id = LABEL2ID

    model.gradient_checkpointing_enable()

    if hasattr(
        model.config,
        "use_cache",
    ):

        model.config.use_cache = False

    print(
        "\n✓ DAPT-trained ModernBERT loaded"
    )

    print(
        "✓ DAPT weights source:"
    )

    print(
        DAPT_WEIGHTS
    )

    print(
        "✓ Classification head:"
    )

    print(
        "  4 classes"
    )

    return model


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    logits,
    labels,
):

    predictions = np.argmax(
        logits,
        axis=-1,
    )

    labels = np.asarray(
        labels
    ).astype(int)

    predictions = np.asarray(
        predictions
    ).astype(int)

    metrics = {}

    metrics["accuracy"] = float(
        accuracy_score(
            labels,
            predictions,
        )
    )

    metrics["macro_f1"] = float(
        f1_score(
            labels,
            predictions,
            average="macro",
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

    f1_values = f1_score(
        labels,
        predictions,
        labels=[0, 1, 2, 3],
        average=None,
        zero_division=0,
    )

    precision_values = precision_score(
        labels,
        predictions,
        labels=[0, 1, 2, 3],
        average=None,
        zero_division=0,
    )

    recall_values = recall_score(
        labels,
        predictions,
        labels=[0, 1, 2, 3],
        average=None,
        zero_division=0,
    )

    for index, name in enumerate(
        LABEL_NAMES
    ):

        metrics[
            f"{name}_f1"
        ] = float(
            f1_values[index]
        )

        metrics[
            f"{name}_precision"
        ] = float(
            precision_values[index]
        )

        metrics[
            f"{name}_recall"
        ] = float(
            recall_values[index]
        )

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1, 2, 3],
    )

    metrics[
        "confusion_matrix"
    ] = cm.tolist()

    return metrics


# ============================================================
# HUGGING FACE METRICS
# ============================================================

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
    )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    set_seed(
        SEED
    )

    print(
        "=" * 70
    )

    print(
        "MindAdapt-XAI"
    )

    print(
        "Depression Severity Fine-Tuning"
    )

    print(
        "ModernBERT DAPT"
    )

    print(
        "RESUMABLE TRAINING"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    print_gpu_information()

    # --------------------------------------------------------
    # Validate original DAPT checkpoint
    # --------------------------------------------------------

    validate_dapt_checkpoint()

    # --------------------------------------------------------
    # Find existing downstream checkpoint
    # --------------------------------------------------------

    resume_checkpoint = find_resume_checkpoint(
        args.resume_checkpoint
    )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    (
        train_dataset,
        validation_dataset,
        test_dataset,
    ) = load_datasets()

    validate_dataset(
        train_dataset,
        validation_dataset,
        test_dataset,
    )

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tokenizer = load_tokenizer()

    # --------------------------------------------------------
    # Load model
    #
    # This loads the ORIGINAL DAPT model.
    #
    # If resume_checkpoint exists, Trainer.train()
    # will subsequently replace the model state with
    # the checkpoint state and restore optimizer/scheduler
    # state.
    # --------------------------------------------------------

    model = load_dapt_model()

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print_section(
        "MODEL PARAMETERS"
    )

    print(
        f"Total parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Training calculations
    # --------------------------------------------------------

    effective_batch_size = (
        TRAIN_BATCH_SIZE
        * GRADIENT_ACCUMULATION_STEPS
    )

    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_dataset)
            / effective_batch_size
        ),
    )

    total_steps = max(
        1,
        math.ceil(
            steps_per_epoch
            * NUM_EPOCHS
        ),
    )

    warmup_steps = max(
        1,
        int(
            total_steps
            * WARMUP_RATIO
        ),
    )

    print_section(
        "TRAINING STEPS"
    )

    print(
        f"Steps per epoch : "
        f"{steps_per_epoch:,}"
    )

    print(
        f"Total steps     : "
        f"{total_steps:,}"
    )

    print(
        f"Warmup steps    : "
        f"{warmup_steps:,}"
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
    # Create directories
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
    # TrainingArguments
    # --------------------------------------------------------

    print_section(
        "CREATING TRAINING CONFIGURATION"
    )

    training_args = TrainingArguments(

        output_dir=str(
            OUTPUT_DIR
        ),

        num_train_epochs=(
            NUM_EPOCHS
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
            LEARNING_RATE
        ),

        weight_decay=(
            WEIGHT_DECAY
        ),

        warmup_steps=(
            warmup_steps
        ),

        max_grad_norm=(
            MAX_GRAD_NORM
        ),

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model=(
            "eval_macro_f1"
        ),

        greater_is_better=True,

        logging_strategy="steps",

        logging_steps=100,

        report_to="none",

        fp16=use_fp16,

        bf16=use_bf16,

        tf32=cuda_available,

        gradient_checkpointing=True,

        optim="adamw_torch",

        seed=SEED,

        data_seed=SEED,

        remove_unused_columns=False,

        save_total_limit=2,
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
    # Configuration summary
    # --------------------------------------------------------

    print_section(
        "MODERNBERT DAPT SEVERITY TRAINING"
    )

    print(
        f"Model:"
    )

    print(
        MODEL_NAME
    )

    print(
        "\nDAPT weights:"
    )

    print(
        DAPT_WEIGHTS
    )

    print(
        "\nTask:"
    )

    print(
        "Depression Severity"
    )

    print(
        "\nClasses:"
    )

    for label_id, label_name in (
        ID2LABEL.items()
    ):

        print(
            f"  {label_id} = {label_name}"
        )

    print(
        f"\nTrain:"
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

    print(
        f"\nSequence length:"
        f" {MAX_LENGTH}"
    )

    print(
        f"Learning rate:"
        f" {LEARNING_RATE}"
    )

    print(
        f"Epochs:"
        f" {NUM_EPOCHS}"
    )

    print(
        f"Effective batch size:"
        f" {effective_batch_size}"
    )

    print(
        f"Warmup steps:"
        f" {warmup_steps}"
    )

    # ========================================================
    # TRAIN / RESUME
    # ========================================================

    print_section(
        "STARTING / RESUMING TRAINING"
    )

    if resume_checkpoint is not None:

        print(
            "RESUME MODE"
        )

        print(
            "\nCheckpoint:"
        )

        print(
            resume_checkpoint
        )

        print(
            "\nThe model weights, optimizer state,"
        )

        print(
            "learning-rate scheduler state, scaler state,"
        )

        print(
            "and Trainer progress will be restored."
        )

        print(
            "\nContinuing training..."
        )

        train_result = trainer.train(
            resume_from_checkpoint=(
                str(resume_checkpoint)
            )
        )

    else:

        print(
            "NEW TRAINING RUN"
        )

        print(
            "\nStarting from:"
        )

        print(
            DAPT_CHECKPOINT
        )

        print(
            "\nTraining..."
        )

        train_result = trainer.train()

    print(
        "\nTraining completed."
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print_section(
        "VALIDATION EVALUATION"
    )

    validation_results = (
        trainer.evaluate(
            eval_dataset=validation_dataset
        )
    )

    for key, value in (
        validation_results.items()
    ):

        if isinstance(
            value,
            (int, float),
        ):

            print(
                f"{key:<35}"
                f"{value:.4f}"
            )

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION"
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

    final_metrics = (
        calculate_metrics(
            logits,
            labels,
        )
    )

    print(
        "\nFinal test metrics:"
    )

    for key, value in (
        final_metrics.items()
    ):

        if key == "confusion_matrix":

            continue

        print(
            f"{key:<35}"
            f"{value:.4f}"
        )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print_section(
        "CONFUSION MATRIX"
    )

    cm = np.array(
        final_metrics[
            "confusion_matrix"
        ]
    )

    print(
        "Rows    = Actual"
    )

    print(
        "Columns = Predicted"
    )

    print()

    print(
        f"{'':>12}"
        + "".join(
            f"{name:>12}"
            for name in LABEL_NAMES
        )
    )

    for row, name in enumerate(
        LABEL_NAMES
    ):

        print(
            f"{name:>12}"
            + "".join(
                f"{cm[row, col]:>12}"
                for col in range(
                    NUM_LABELS
                )
            )
        )

    # --------------------------------------------------------
    # SAVE MODEL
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
        "Fine-tuned model saved to:"
    )

    print(
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results = {

        "project":
            "MindAdapt-XAI",

        "task":
            "Depression Severity Prediction",

        "model":
            MODEL_NAME,

        "base_model":
            BASE_MODEL,

        "training_mode":
            "DAPT",

        "resumed_training":
            resume_checkpoint is not None,

        "resume_checkpoint":
            (
                str(resume_checkpoint)
                if resume_checkpoint is not None
                else None
            ),

        "dapt_checkpoint":
            str(DAPT_CHECKPOINT),

        "dapt_weights":
            str(DAPT_WEIGHTS),

        "num_labels":
            NUM_LABELS,

        "label_mapping":
            LABEL2ID,

        "loss":
            "CrossEntropyLoss",

        "sequence_length":
            MAX_LENGTH,

        "train_examples":
            len(train_dataset),

        "validation_examples":
            len(validation_dataset),

        "test_examples":
            len(test_dataset),

        "learning_rate":
            LEARNING_RATE,

        "epochs":
            NUM_EPOCHS,

        "train_batch_size":
            TRAIN_BATCH_SIZE,

        "eval_batch_size":
            EVAL_BATCH_SIZE,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION_STEPS,

        "effective_batch_size":
            effective_batch_size,

        "weight_decay":
            WEIGHT_DECAY,

        "warmup_steps":
            warmup_steps,

        "seed":
            SEED,

        "training_metrics":
            train_result.metrics,

        "validation_metrics":
            validation_results,

        "test_metrics":
            final_metrics,

        "output_directory":
            str(OUTPUT_DIR),
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print_section(
        "DEPRESSION SEVERITY FINE-TUNING COMPLETED"
    )

    print(
        "\nModel:"
    )

    print(
        "modernbert"
    )

    print(
        "\nTraining mode:"
    )

    print(
        "DAPT"
    )

    if resume_checkpoint is not None:

        print(
            "\nResumed from:"
        )

        print(
            resume_checkpoint
        )

    print(
        "\nOriginal DAPT checkpoint:"
    )

    print(
        DAPT_CHECKPOINT
    )

    print(
        "\nFinal test metrics:"
    )

    for key, value in (
        final_metrics.items()
    ):

        if key == "confusion_matrix":

            continue

        print(
            f"{key:<35}"
            f"{value:.4f}"
        )

    print(
        "\nFine-tuned model saved to:"
    )

    print(
        OUTPUT_DIR
    )

    print(
        "\nResults saved to:"
    )

    print(
        RESULTS_FILE
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()