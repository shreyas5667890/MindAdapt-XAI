# ============================================================
# MindAdapt-XAI
# Joint Multi-Task Training
#
# Shared Encoder:
#   ModernBERT - 1,000,000-step DAPT checkpoint
#
# Task Heads:
#   1. Depression Detection -> 2 classes
#   2. Depression Severity  -> 4 classes
#   3. DSM-5 Symptoms       -> 9 labels
# ============================================================

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformers import AutoTokenizer

from multitask_dataset import (
    load_multitask_split,
    MultiTaskDataset,
    DSM5_LABEL_NAMES,
)

from multitask_model import (
    MindAdaptMultiTaskModel,
    DAPT_MODEL_PATH,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "multitask"
    / "modernbert"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "multitask"
    / "modernbert"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TRAINING CONFIG
# ============================================================

SEED = 42

MAX_LENGTH = 512

NUM_EPOCHS = 3

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.1

GRADIENT_ACCUMULATION_STEPS = 2

# RTX 4090
BATCH_SIZE = 8

EVAL_BATCH_SIZE = 16

MAX_GRAD_NORM = 1.0


# ============================================================
# TASK SAMPLING
# ============================================================

TASK_NAMES = [
    "depression_detection",
    "depression_severity",
    "dsm5_symptoms",
]

# Equal probability for each task.
TASK_WEIGHTS = {
    "depression_detection": 1.0 / 3.0,
    "depression_severity": 1.0 / 3.0,
    "dsm5_symptoms": 1.0 / 3.0,
}


# ============================================================
# LOSS WEIGHTS
# ============================================================

LOSS_WEIGHTS = {
    "depression_detection": 1.0,
    "depression_severity": 1.0,
    "dsm5_symptoms": 1.0,
}


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# PRINT SECTION
# ============================================================

def print_section(title):

    print()

    print("=" * 70)

    print(title)

    print("=" * 70)


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():

    print_section(
        "LOADING DAPT TOKENIZER"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(DAPT_MODEL_PATH)
    )

    print(
        f"Tokenizer: "
        f"{type(tokenizer).__name__}"
    )

    print(
        f"Maximum sequence length: "
        f"{MAX_LENGTH}"
    )

    return tokenizer


# ============================================================
# TOKENIZATION COLLATOR
# ============================================================

class MultiTaskCollator:

    def __init__(
        self,
        tokenizer,
        max_length,
    ):

        self.tokenizer = tokenizer

        self.max_length = max_length

    def __call__(
        self,
        batch,
    ):

        texts = [
            item["text"]
            for item in batch
        ]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        task = batch[0]["task"]

        labels = [
            item["labels"]
            for item in batch
        ]

        if task == "dsm5_symptoms":

            labels = torch.tensor(
                labels,
                dtype=torch.float32,
            )

        else:

            labels = torch.tensor(
                labels,
                dtype=torch.long,
            )

        encoded["labels"] = labels

        encoded["task"] = task

        return encoded


# ============================================================
# CREATE DATA LOADERS
# ============================================================

def create_dataloaders(
    tokenizer,
):

    print_section(
        "LOADING MULTI-TASK DATA"
    )

    train_data = (
        load_multitask_split(
            "train"
        )
    )

    validation_data = (
        load_multitask_split(
            "validation"
        )
    )

    test_data = (
        load_multitask_split(
            "test"
        )
    )

    train_loaders = {}

    validation_loaders = {}

    test_loaders = {}

    collator = MultiTaskCollator(
        tokenizer,
        MAX_LENGTH,
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for task in TASK_NAMES:

        dataset = MultiTaskDataset(
            train_data[task],
            task,
        )

        train_loaders[task] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    for task in TASK_NAMES:

        dataset = MultiTaskDataset(
            validation_data[task],
            task,
        )

        validation_loaders[task] = DataLoader(
            dataset,
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    for task in TASK_NAMES:

        dataset = MultiTaskDataset(
            test_data[task],
            task,
        )

        test_loaders[task] = DataLoader(
            dataset,
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

    print()

    for task in TASK_NAMES:

        print(
            f"{task:<25}"
            f"Train: "
            f"{len(train_loaders[task].dataset):>8,} | "
            f"Validation: "
            f"{len(validation_loaders[task].dataset):>7,} | "
            f"Test: "
            f"{len(test_loaders[task].dataset):>7,}"
        )

    return (
        train_loaders,
        validation_loaders,
        test_loaders,
    )


# ============================================================
# LOSSES
# ============================================================

detection_loss_fn = (
    nn.CrossEntropyLoss()
)

severity_loss_fn = (
    nn.CrossEntropyLoss()
)

dsm5_loss_fn = (
    nn.BCEWithLogitsLoss()
)


def calculate_loss(
    outputs,
    labels,
    task,
):

    logits = outputs["logits"]

    if task == "depression_detection":

        loss = detection_loss_fn(
            logits,
            labels,
        )

    elif task == "depression_severity":

        loss = severity_loss_fn(
            logits,
            labels,
        )

    elif task == "dsm5_symptoms":

        loss = dsm5_loss_fn(
            logits,
            labels,
        )

    else:

        raise ValueError(
            f"Unknown task: {task}"
        )

    return (
        loss
        * LOSS_WEIGHTS[task]
    )


# ============================================================
# TASK ITERATORS
# ============================================================

def infinite_loader(
    loader,
):

    while True:

        for batch in loader:

            yield batch


# ============================================================
# TRAINING STEP
# ============================================================

def move_batch_to_device(
    batch,
    device,
):

    input_ids = (
        batch["input_ids"]
        .to(
            device,
            non_blocking=True,
        )
    )

    attention_mask = (
        batch["attention_mask"]
        .to(
            device,
            non_blocking=True,
        )
    )

    labels = (
        batch["labels"]
        .to(
            device,
            non_blocking=True,
        )
    )

    return (
        input_ids,
        attention_mask,
        labels,
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    train_loaders,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch,
):

    model.train()

    # --------------------------------------------------------
    # Number of task steps
    #
    # We use the largest task as the reference.
    # Equal task probability is then used for sampling.
    # --------------------------------------------------------

    steps_per_epoch = max(
        len(
            train_loaders[task]
        )
        for task in TASK_NAMES
    )

    task_iters = {

        task:
            infinite_loader(
                train_loaders[task]
            )

        for task in TASK_NAMES
    }

    running_loss = 0.0

    task_loss_totals = {
        task: 0.0
        for task in TASK_NAMES
    }

    task_counts = {
        task: 0
        for task in TASK_NAMES
    }

    optimizer.zero_grad(
        set_to_none=True
    )

    print()

    print(
        f"Epoch {epoch}/{NUM_EPOCHS}"
    )

    print(
        f"Steps: {steps_per_epoch:,}"
    )

    start_time = time.time()

    for step in range(
        steps_per_epoch
    ):

        # ----------------------------------------------------
        # Balanced task sampling
        # ----------------------------------------------------

        task = random.choices(
            TASK_NAMES,
            weights=[
                TASK_WEIGHTS[t]
                for t in TASK_NAMES
            ],
            k=1,
        )[0]

        batch = next(
            task_iters[task]
        )

        (
            input_ids,
            attention_mask,
            labels,
        ) = move_batch_to_device(
            batch,
            device,
        )

        # ----------------------------------------------------
        # Mixed precision
        # ----------------------------------------------------

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(
                device.type
                == "cuda"
            ),
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                task=task,
            )

            loss = calculate_loss(
                outputs,
                labels,
                task,
            )

            loss_for_backward = (
                loss
                / GRADIENT_ACCUMULATION_STEPS
            )

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        scaler.scale(
            loss_for_backward
        ).backward()

        # ----------------------------------------------------
        # Optimizer step
        # ----------------------------------------------------

        if (
            (step + 1)
            % GRADIENT_ACCUMULATION_STEPS
            == 0
        ):

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

            scheduler.step()

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        loss_value = (
            loss.detach()
            .float()
            .item()
        )

        running_loss += (
            loss_value
        )

        task_loss_totals[
            task
        ] += loss_value

        task_counts[
            task
        ] += 1

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (step + 1) % 100 == 0
            or step == 0
            or step + 1
            == steps_per_epoch
        ):

            elapsed = (
                time.time()
                - start_time
            )

            avg_loss = (
                running_loss
                / (step + 1)
            )

            print(
                f"  Step "
                f"{step + 1:>6,}/"
                f"{steps_per_epoch:,}"
                f" | Task: "
                f"{task:<22}"
                f" | Loss: "
                f"{loss_value:.4f}"
                f" | Avg: "
                f"{avg_loss:.4f}"
                f" | Time: "
                f"{elapsed / 60:.1f}m"
            )

    average_loss = (
        running_loss
        / steps_per_epoch
    )

    average_task_losses = {}

    for task in TASK_NAMES:

        if task_counts[task] > 0:

            average_task_losses[
                task
            ] = (
                task_loss_totals[task]
                / task_counts[task]
            )

        else:

            average_task_losses[
                task
            ] = None

    return (
        average_loss,
        average_task_losses,
        steps_per_epoch,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_task(
    model,
    loader,
    task,
    device,
):

    model.eval()

    all_predictions = []

    all_labels = []

    total_loss = 0.0

    total_batches = 0

    with torch.no_grad():

        for batch in loader:

            (
                input_ids,
                attention_mask,
                labels,
            ) = move_batch_to_device(
                batch,
                device,
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    device.type
                    == "cuda"
                ),
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    task=task,
                )

                loss = calculate_loss(
                    outputs,
                    labels,
                    task,
                )

            total_loss += (
                loss.float().item()
            )

            total_batches += 1

            logits = (
                outputs["logits"]
                .float()
            )

            if (
                task
                == "dsm5_symptoms"
            ):

                probabilities = (
                    torch.sigmoid(
                        logits
                    )
                )

                predictions = (
                    probabilities
                    >= 0.5
                ).long()

                all_predictions.append(
                    predictions.cpu()
                )

                all_labels.append(
                    labels.long().cpu()
                )

            else:

                predictions = (
                    torch.argmax(
                        logits,
                        dim=-1,
                    )
                )

                all_predictions.append(
                    predictions.cpu()
                )

                all_labels.append(
                    labels.cpu()
                )

    predictions = torch.cat(
        all_predictions,
        dim=0,
    ).numpy()

    labels = torch.cat(
        all_labels,
        dim=0,
    ).numpy()

    average_loss = (
        total_loss
        / max(
            total_batches,
            1,
        )
    )

    return {
        "loss":
            average_loss,

        "predictions":
            predictions,

        "labels":
            labels,
    }


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def safe_divide(
    numerator,
    denominator,
):

    if denominator == 0:

        return 0.0

    return (
        numerator
        / denominator
    )


# ============================================================
# BINARY METRICS
# ============================================================

def calculate_binary_metrics(
    labels,
    predictions,
):

    labels = np.asarray(
        labels
    )

    predictions = np.asarray(
        predictions
    )

    tp = int(
        np.sum(
            (labels == 1)
            & (predictions == 1)
        )
    )

    tn = int(
        np.sum(
            (labels == 0)
            & (predictions == 0)
        )
    )

    fp = int(
        np.sum(
            (labels == 0)
            & (predictions == 1)
        )
    )

    fn = int(
        np.sum(
            (labels == 1)
            & (predictions == 0)
        )
    )

    accuracy = safe_divide(
        tp + tn,
        len(labels),
    )

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    return {

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "specificity":
            specificity,

        "f1":
            f1,

        "true_positive":
            tp,

        "true_negative":
            tn,

        "false_positive":
            fp,

        "false_negative":
            fn,
    }


# ============================================================
# MULTI-CLASS METRICS
# ============================================================

def calculate_multiclass_metrics(
    labels,
    predictions,
    num_classes,
):

    labels = np.asarray(
        labels
    )

    predictions = np.asarray(
        predictions
    )

    per_class = []

    for class_id in range(
        num_classes
    ):

        tp = np.sum(
            (labels == class_id)
            & (predictions == class_id)
        )

        fp = np.sum(
            (labels != class_id)
            & (predictions == class_id)
        )

        fn = np.sum(
            (labels == class_id)
            & (predictions != class_id)
        )

        precision = safe_divide(
            tp,
            tp + fp,
        )

        recall = safe_divide(
            tp,
            tp + fn,
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        support = np.sum(
            labels == class_id
        )

        per_class.append(
            {
                "precision":
                    float(precision),

                "recall":
                    float(recall),

                "f1":
                    float(f1),

                "support":
                    int(support),
            }
        )

    macro_precision = np.mean(
        [
            x["precision"]
            for x in per_class
        ]
    )

    macro_recall = np.mean(
        [
            x["recall"]
            for x in per_class
        ]
    )

    macro_f1 = np.mean(
        [
            x["f1"]
            for x in per_class
        ]
    )

    total_support = sum(
        x["support"]
        for x in per_class
    )

    weighted_f1 = safe_divide(
        sum(
            x["f1"]
            * x["support"]
            for x in per_class
        ),
        total_support,
    )

    accuracy = safe_divide(
        np.sum(
            labels
            == predictions
        ),
        len(labels),
    )

    return {

        "accuracy":
            float(accuracy),

        "macro_precision":
            float(macro_precision),

        "macro_recall":
            float(macro_recall),

        "macro_f1":
            float(macro_f1),

        "weighted_f1":
            float(weighted_f1),

        "per_class":
            per_class,
    }


# ============================================================
# DSM-5 METRICS
# ============================================================

def calculate_dsm5_metrics(
    labels,
    predictions,
):

    labels = np.asarray(
        labels
    ).astype(int)

    predictions = np.asarray(
        predictions
    ).astype(int)

    num_labels = (
        labels.shape[1]
    )

    precisions = []

    recalls = []

    f1_scores = []

    supports = []

    exact_matches = np.all(
        labels
        == predictions,
        axis=1,
    )

    for i in range(
        num_labels
    ):

        true_positive = np.sum(
            (
                labels[:, i] == 1
            )
            & (
                predictions[:, i] == 1
            )
        )

        false_positive = np.sum(
            (
                labels[:, i] == 0
            )
            & (
                predictions[:, i] == 1
            )
        )

        false_negative = np.sum(
            (
                labels[:, i] == 1
            )
            & (
                predictions[:, i] == 0
            )
        )

        precision = safe_divide(
            true_positive,
            true_positive
            + false_positive,
        )

        recall = safe_divide(
            true_positive,
            true_positive
            + false_negative,
        )

        f1 = safe_divide(
            2
            * precision
            * recall,
            precision + recall,
        )

        support = np.sum(
            labels[:, i] == 1
        )

        precisions.append(
            precision
        )

        recalls.append(
            recall
        )

        f1_scores.append(
            f1
        )

        supports.append(
            support
        )

    macro_precision = np.mean(
        precisions
    )

    macro_recall = np.mean(
        recalls
    )

    macro_f1 = np.mean(
        f1_scores
    )

    weighted_f1 = safe_divide(
        np.sum(
            np.array(f1_scores)
            * np.array(supports)
        ),
        np.sum(
            supports
        ),
    )

    micro_tp = np.sum(
        (
            labels == 1
        )
        & (
            predictions == 1
        )
    )

    micro_fp = np.sum(
        (
            labels == 0
        )
        & (
            predictions == 1
        )
    )

    micro_fn = np.sum(
        (
            labels == 1
        )
        & (
            predictions == 0
        )
    )

    micro_precision = safe_divide(
        micro_tp,
        micro_tp + micro_fp,
    )

    micro_recall = safe_divide(
        micro_tp,
        micro_tp + micro_fn,
    )

    micro_f1 = safe_divide(
        2
        * micro_precision
        * micro_recall,
        micro_precision
        + micro_recall,
    )

    hamming_loss = np.mean(
        labels != predictions
    )

    exact_match_accuracy = np.mean(
        exact_matches
    )

    per_label = {}

    for i, name in enumerate(
        DSM5_LABEL_NAMES
    ):

        per_label[name] = {

            "precision":
                float(
                    precisions[i]
                ),

            "recall":
                float(
                    recalls[i]
                ),

            "f1":
                float(
                    f1_scores[i]
                ),

            "support":
                int(
                    supports[i]
                ),
        }

    return {

        "macro_precision":
            float(
                macro_precision
            ),

        "macro_recall":
            float(
                macro_recall
            ),

        "macro_f1":
            float(
                macro_f1
            ),

        "micro_precision":
            float(
                micro_precision
            ),

        "micro_recall":
            float(
                micro_recall
            ),

        "micro_f1":
            float(
                micro_f1
            ),

        "weighted_f1":
            float(
                weighted_f1
            ),

        "hamming_loss":
            float(
                hamming_loss
            ),

        "exact_match_accuracy":
            float(
                exact_match_accuracy
            ),

        "per_label":
            per_label,
    }


# ============================================================
# CALCULATE TASK METRICS
# ============================================================

def calculate_task_metrics(
    evaluation,
    task,
):

    labels = evaluation[
        "labels"
    ]

    predictions = evaluation[
        "predictions"
    ]

    if task == "depression_detection":

        return calculate_binary_metrics(
            labels,
            predictions,
        )

    if task == "depression_severity":

        return calculate_multiclass_metrics(
            labels,
            predictions,
            4,
        )

    if task == "dsm5_symptoms":

        return calculate_dsm5_metrics(
            labels,
            predictions,
        )

    raise ValueError(
        f"Unknown task: {task}"
    )


# ============================================================
# EVALUATE ALL TASKS
# ============================================================

def evaluate_all_tasks(
    model,
    loaders,
    device,
    split_name,
):

    print_section(
        f"{split_name.upper()} EVALUATION"
    )

    results = {}

    for task in TASK_NAMES:

        print(
            f"\nEvaluating: "
            f"{task}"
        )

        evaluation = evaluate_task(
            model,
            loaders[task],
            task,
            device,
        )

        metrics = (
            calculate_task_metrics(
                evaluation,
                task,
            )
        )

        metrics["loss"] = (
            evaluation["loss"]
        )

        results[task] = metrics

        if task == "depression_detection":

            print(
                f"  Accuracy    : "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"  Precision   : "
                f"{metrics['precision']:.4f}"
            )

            print(
                f"  Recall      : "
                f"{metrics['recall']:.4f}"
            )

            print(
                f"  F1          : "
                f"{metrics['f1']:.4f}"
            )

        elif task == "depression_severity":

            print(
                f"  Accuracy    : "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"  Macro-F1    : "
                f"{metrics['macro_f1']:.4f}"
            )

            print(
                f"  Weighted-F1 : "
                f"{metrics['weighted_f1']:.4f}"
            )

        elif task == "dsm5_symptoms":

            print(
                f"  Macro-F1    : "
                f"{metrics['macro_f1']:.4f}"
            )

            print(
                f"  Micro-F1    : "
                f"{metrics['micro_f1']:.4f}"
            )

            print(
                f"  Weighted-F1 : "
                f"{metrics['weighted_f1']:.4f}"
            )

            print(
                f"  Hamming     : "
                f"{metrics['hamming_loss']:.4f}"
            )

    return results


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    epoch,
    path,
):

    path = Path(path)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"\nSaving checkpoint:"
    )

    print(
        path
    )

    model.encoder.save_pretrained(
        path
    )

    tokenizer.save_pretrained(
        path
    )

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "epoch":
                epoch,

            "seed":
                SEED,
        },
        path
        / "multitask_training_state.pt",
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
        "Joint Multi-Task ModernBERT Training"
    )

    print("=" * 70)

    # ========================================================
    # SEED
    # ========================================================

    set_seed(
        SEED
    )

    print(
        f"\nSeed: {SEED}"
    )

    # ========================================================
    # DEVICE
    # ========================================================

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "\nWARNING: CUDA unavailable."
        )

    # ========================================================
    # TOKENIZER
    # ========================================================

    tokenizer = load_tokenizer()

    # ========================================================
    # DATA
    # ========================================================

    (
        train_loaders,
        validation_loaders,
        test_loaders,
    ) = create_dataloaders(
        tokenizer
    )

    # ========================================================
    # MODEL
    # ========================================================

    print_section(
        "CREATING SHARED MULTI-TASK MODEL"
    )

    model = (
        MindAdaptMultiTaskModel(
            model_path=DAPT_MODEL_PATH,
            dropout=0.1,
        )
    )

    model = model.to(
        device
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ========================================================
    # TOTAL TRAINING STEPS
    # ========================================================

    steps_per_epoch = max(
        len(
            train_loaders[task]
        )
        for task in TASK_NAMES
    )

    total_steps = (
        steps_per_epoch
        * NUM_EPOCHS
        // GRADIENT_ACCUMULATION_STEPS
    )

    warmup_steps = int(
        total_steps
        * WARMUP_RATIO
    )

    print_section(
        "TRAINING CONFIGURATION"
    )

    print(
        f"Epochs: "
        f"{NUM_EPOCHS}"
    )

    print(
        f"Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation: "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"Total optimization steps: "
        f"{total_steps:,}"
    )

    print(
        f"Warmup steps: "
        f"{warmup_steps:,}"
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler = (
        torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=max(
                warmup_steps,
                1,
            ),
        )
    )

    # --------------------------------------------------------
    # NOTE:
    # After warmup, switch to constant LR.
    # --------------------------------------------------------

    # ========================================================
    # AMP
    # ========================================================

    scaler = torch.cuda.amp.GradScaler(
        enabled=(
            device.type
            == "cuda"
        )
    )

    # ========================================================
    # TRAINING
    # ========================================================

    history = []

    best_score = -float(
        "inf"
    )

    best_epoch = None

    for epoch in range(
        1,
        NUM_EPOCHS + 1,
    ):

        epoch_start = time.time()

        (
            train_loss,
            task_losses,
            actual_steps,
        ) = train_one_epoch(
            model=model,
            train_loaders=train_loaders,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        validation_results = (
            evaluate_all_tasks(
                model,
                validation_loaders,
                device,
                "validation",
            )
        )

        # ----------------------------------------------------
        # Shared score
        #
        # Detection F1
        # Severity Macro-F1
        # DSM5 Macro-F1
        # ----------------------------------------------------

        detection_f1 = (
            validation_results[
                "depression_detection"
            ]["f1"]
        )

        severity_f1 = (
            validation_results[
                "depression_severity"
            ]["macro_f1"]
        )

        dsm5_f1 = (
            validation_results[
                "dsm5_symptoms"
            ]["macro_f1"]
        )

        shared_score = (
            detection_f1
            + severity_f1
            + dsm5_f1
        ) / 3.0

        epoch_time = (
            time.time()
            - epoch_start
        )

        print_section(
            f"EPOCH {epoch} SUMMARY"
        )

        print(
            f"Training Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Detection F1: "
            f"{detection_f1:.4f}"
        )

        print(
            f"Severity Macro-F1: "
            f"{severity_f1:.4f}"
        )

        print(
            f"DSM-5 Macro-F1: "
            f"{dsm5_f1:.4f}"
        )

        print(
            f"Mean Multi-Task F1: "
            f"{shared_score:.4f}"
        )

        print(
            f"Epoch time: "
            f"{epoch_time / 60:.2f} minutes"
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "task_losses":
                    task_losses,

                "validation":
                    validation_results,

                "mean_multitask_f1":
                    shared_score,

                "epoch_time_seconds":
                    epoch_time,
            }
        )

        # ----------------------------------------------------
        # Save best
        # ----------------------------------------------------

        if (
            shared_score
            > best_score
        ):

            best_score = (
                shared_score
            )

            best_epoch = (
                epoch
            )

            best_path = (
                OUTPUT_DIR
                / "best"
            )

            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                scheduler,
                epoch,
                best_path,
            )

            print(
                f"\n✓ New best model."
            )

            print(
                f"  Mean F1: "
                f"{best_score:.4f}"
            )

    # ========================================================
    # FINAL TEST
    # ========================================================

    test_results = (
        evaluate_all_tasks(
            model,
            test_loaders,
            device,
            "test",
        )
    )

    # ========================================================
    # FINAL SCORE
    # ========================================================

    final_detection_f1 = (
        test_results[
            "depression_detection"
        ]["f1"]
    )

    final_severity_f1 = (
        test_results[
            "depression_severity"
        ]["macro_f1"]
    )

    final_dsm5_f1 = (
        test_results[
            "dsm5_symptoms"
        ]["macro_f1"]
    )

    final_mean_f1 = (
        final_detection_f1
        + final_severity_f1
        + final_dsm5_f1
    ) / 3.0

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    final_model_path = (
        OUTPUT_DIR
        / "final"
    )

    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        scheduler,
        NUM_EPOCHS,
        final_model_path,
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    results = {

        "project":
            "MindAdapt-XAI",

        "model":
            "modernbert",

        "encoder":
            "answerdotai/ModernBERT-base",

        "training_mode":
            "DAPT + Multi-Task",

        "dapt_checkpoint":
            str(
                DAPT_MODEL_PATH
            ),

        "dapt_steps":
            1_000_000,

        "seed":
            SEED,

        "sequence_length":
            MAX_LENGTH,

        "epochs":
            NUM_EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "batch_size":
            BATCH_SIZE,

        "gradient_accumulation":
            GRADIENT_ACCUMULATION_STEPS,

        "loss_weights":
            LOSS_WEIGHTS,

        "best_epoch":
            best_epoch,

        "best_validation_mean_f1":
            best_score,

        "test_mean_multitask_f1":
            final_mean_f1,

        "test_results":
            test_results,

        "training_history":
            history,

        "model_output":
            str(
                final_model_path
            ),
    }

    results_path = (
        RESULTS_DIR
        / "modernbert_multitask_results.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
        )

    # ========================================================
    # FINAL DISPLAY
    # ========================================================

    print_section(
        "MULTI-TASK TRAINING COMPLETED"
    )

    print(
        f"\nModel:"
    )

    print(
        "  ModernBERT"
    )

    print(
        "\nShared DAPT checkpoint:"
    )

    print(
        f"  {DAPT_MODEL_PATH}"
    )

    print(
        "\nFinal TEST metrics:"
    )

    print(
        f"  Depression Detection F1 : "
        f"{final_detection_f1:.4f}"
    )

    print(
        f"  Severity Macro-F1       : "
        f"{final_severity_f1:.4f}"
    )

    print(
        f"  DSM-5 Macro-F1          : "
        f"{final_dsm5_f1:.4f}"
    )

    print(
        f"  Mean Multi-Task F1      : "
        f"{final_mean_f1:.4f}"
    )

    print(
        "\nBest validation epoch:"
    )

    print(
        f"  {best_epoch}"
    )

    print(
        "\nFinal model saved to:"
    )

    print(
        f"  {final_model_path}"
    )

    print(
        "\nResults saved to:"
    )

    print(
        f"  {results_path}"
    )

    print()
    print("=" * 70)
    print(
        "MINDADAPT-XAI MULTI-TASK TRAINING COMPLETE"
    )
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()