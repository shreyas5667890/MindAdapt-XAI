# ============================================================
# MindAdapt-XAI
# RoBERTa Joint Multi-Task Training
#
# Shared Encoder:
#   RoBERTa DAPT checkpoint
#
# Task Heads:
#   1. Depression Detection -> 2 classes
#   2. Depression Severity  -> 4 classes
#   3. DSM-5 Symptoms       -> 9 labels
# ============================================================

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from transformers import AutoTokenizer, AutoModel


# ============================================================
# IMPORT DATASET
# ============================================================

from multitask_dataset import (
    load_multitask_split,
    MultiTaskDataset,
    DSM5_LABELS,
)


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# IMPORTANT:
# SET THIS TO YOUR ACTUAL RoBERTa DAPT CHECKPOINT
# ============================================================

DAPT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "dapt"
    / "roberta"
    / "1000000_seed42"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "multitask"
    / "roberta"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "multitask"
    / "roberta"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

MAX_LENGTH = 512

NUM_EPOCHS = 3

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.1

BATCH_SIZE = 8

EVAL_BATCH_SIZE = 16

GRADIENT_ACCUMULATION_STEPS = 4

MAX_GRAD_NORM = 1.0


TASK_NAMES = [
    "depression_detection",
    "depression_severity",
    "dsm5_symptoms",
]


TASK_WEIGHTS = {
    "depression_detection": 1.0 / 3.0,
    "depression_severity": 1.0 / 3.0,
    "dsm5_symptoms": 1.0 / 3.0,
}


LOSS_WEIGHTS = {
    "depression_detection": 1.0,
    "depression_severity": 1.0,
    "dsm5_symptoms": 1.0,
}


# ============================================================
# SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# PRINT
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# SHARED ROBERTA MULTI-TASK MODEL
# ============================================================

class RoBERTaMultiTaskModel(nn.Module):

    def __init__(
        self,
        model_path,
        dropout=0.1,
    ):

        super().__init__()

        model_path = str(
            model_path
        )

        print_section(
            "LOADING SHARED ROBERTA DAPT ENCODER"
        )

        print(
            f"\nCheckpoint:\n"
            f"{model_path}"
        )

        if not Path(
            model_path
        ).exists():

            raise FileNotFoundError(
                "\nRoBERTa DAPT checkpoint "
                "was not found.\n\n"
                f"Expected:\n{model_path}\n\n"
                "Change DAPT_MODEL_PATH to "
                "the actual checkpoint."
            )

        self.encoder = AutoModel.from_pretrained(
            model_path
        )

        hidden_size = (
            self.encoder.config.hidden_size
        )

        print(
            f"\nEncoder type: "
            f"{self.encoder.config.model_type}"
        )

        print(
            f"Hidden size: "
            f"{hidden_size}"
        )

        self.dropout = nn.Dropout(
            dropout
        )

        # ----------------------------------------------------
        # Depression Detection
        # ----------------------------------------------------

        self.depression_head = nn.Linear(
            hidden_size,
            2,
        )

        # ----------------------------------------------------
        # Depression Severity
        # ----------------------------------------------------

        self.severity_head = nn.Linear(
            hidden_size,
            4,
        )

        # ----------------------------------------------------
        # DSM-5
        # ----------------------------------------------------

        self.dsm5_head = nn.Linear(
            hidden_size,
            9,
        )

        print(
            "\nTask heads:"
        )

        print(
            "  Depression Detection : 2"
        )

        print(
            "  Depression Severity  : 4"
        )

        print(
            "  DSM-5 Symptoms       : 9"
        )

    # ========================================================
    # SHARED REPRESENTATION
    # ========================================================

    def get_shared_representation(
        self,
        input_ids,
        attention_mask,
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        last_hidden_state = (
            outputs.last_hidden_state
        )

        mask = (
            attention_mask
            .unsqueeze(-1)
            .expand(
                last_hidden_state.size()
            )
            .float()
        )

        masked = (
            last_hidden_state
            * mask
        )

        summed = (
            masked.sum(
                dim=1
            )
        )

        counts = (
            mask.sum(
                dim=1
            )
            .clamp(
                min=1e-9
            )
        )

        pooled = (
            summed
            / counts
        )

        return self.dropout(
            pooled
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        input_ids,
        attention_mask,
        task=None,
    ):

        representation = (
            self.get_shared_representation(
                input_ids,
                attention_mask,
            )
        )

        if task == "depression_detection":

            return {
                "logits":
                    self.depression_head(
                        representation
                    )
            }

        if task == "depression_severity":

            return {
                "logits":
                    self.severity_head(
                        representation
                    )
            }

        if task == "dsm5_symptoms":

            return {
                "logits":
                    self.dsm5_head(
                        representation
                    )
            }

        return {

            "depression_logits":
                self.depression_head(
                    representation
                ),

            "severity_logits":
                self.severity_head(
                    representation
                ),

            "dsm5_logits":
                self.dsm5_head(
                    representation
                ),
        }


# ============================================================
# COLLATOR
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
# DATA LOADERS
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

    collator = MultiTaskCollator(
        tokenizer,
        MAX_LENGTH,
    )

    train_loaders = {}
    validation_loaders = {}
    test_loaders = {}

    for task in TASK_NAMES:

        train_dataset = (
            MultiTaskDataset(
                train_data[task],
                task,
            )
        )

        validation_dataset = (
            MultiTaskDataset(
                validation_data[task],
                task,
            )
        )

        test_dataset = (
            MultiTaskDataset(
                test_data[task],
                task,
            )
        )

        train_loaders[task] = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

        validation_loaders[task] = DataLoader(
            validation_dataset,
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

        test_loaders[task] = DataLoader(
            test_dataset,
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )

        print(
            f"\n{task}"
        )

        print(
            f"  Train      : "
            f"{len(train_dataset):,}"
        )

        print(
            f"  Validation : "
            f"{len(validation_dataset):,}"
        )

        print(
            f"  Test       : "
            f"{len(test_dataset):,}"
        )

    return (
        train_loaders,
        validation_loaders,
        test_loaders,
    )


# ============================================================
# LOSSES
# ============================================================

detection_loss = nn.CrossEntropyLoss()

severity_loss = nn.CrossEntropyLoss()

dsm5_loss = nn.BCEWithLogitsLoss()


def calculate_loss(
    outputs,
    labels,
    task,
):

    logits = outputs["logits"]

    if task == "depression_detection":

        loss = detection_loss(
            logits,
            labels,
        )

    elif task == "depression_severity":

        loss = severity_loss(
            logits,
            labels,
        )

    elif task == "dsm5_symptoms":

        loss = dsm5_loss(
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
# INFINITE LOADER
# ============================================================

def infinite_loader(
    loader,
):

    while True:

        for batch in loader:

            yield batch


# ============================================================
# MOVE BATCH
# ============================================================

def move_batch(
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
    loaders,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch,
):

    model.train()

    steps_per_epoch = max(
        len(
            loaders[task]
        )
        for task in TASK_NAMES
    )

    iterators = {

        task:
            infinite_loader(
                loaders[task]
            )

        for task in TASK_NAMES
    }

    total_loss = 0.0

    task_losses = {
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

    start = time.time()

    print()
    print(
        f"Epoch "
        f"{epoch}/{NUM_EPOCHS}"
    )

    print(
        f"Steps: "
        f"{steps_per_epoch:,}"
    )

    for step in range(
        steps_per_epoch
    ):

        task = random.choices(
            TASK_NAMES,
            weights=[
                TASK_WEIGHTS[t]
                for t in TASK_NAMES
            ],
            k=1,
        )[0]

        batch = next(
            iterators[task]
        )

        (
            input_ids,
            attention_mask,
            labels,
        ) = move_batch(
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

            backward_loss = (
                loss
                / GRADIENT_ACCUMULATION_STEPS
            )

        scaler.scale(
            backward_loss
        ).backward()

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

        value = (
            loss.detach()
            .float()
            .item()
        )

        total_loss += value

        task_losses[task] += value

        task_counts[task] += 1

        if (
            step == 0
            or (step + 1) % 100 == 0
            or step + 1
            == steps_per_epoch
        ):

            elapsed = (
                time.time()
                - start
            )

            print(
                f"  Step "
                f"{step + 1:>6,}/"
                f"{steps_per_epoch:,}"
                f" | {task:<22}"
                f" | Loss "
                f"{value:.4f}"
                f" | Avg "
                f"{total_loss / (step + 1):.4f}"
                f" | "
                f"{elapsed / 60:.1f}m"
            )

    averages = {}

    for task in TASK_NAMES:

        if task_counts[task] > 0:

            averages[task] = (
                task_losses[task]
                / task_counts[task]
            )

        else:

            averages[task] = None

    return (
        total_loss
        / steps_per_epoch,
        averages,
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

    predictions = []

    labels_all = []

    total_loss = 0.0

    batches = 0

    with torch.no_grad():

        for batch in loader:

            (
                input_ids,
                attention_mask,
                labels,
            ) = move_batch(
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

            batches += 1

            logits = (
                outputs["logits"]
                .float()
            )

            if task == "dsm5_symptoms":

                pred = (
                    torch.sigmoid(
                        logits
                    )
                    >= 0.5
                ).long()

                predictions.append(
                    pred.cpu()
                )

                labels_all.append(
                    labels.long().cpu()
                )

            else:

                pred = torch.argmax(
                    logits,
                    dim=-1,
                )

                predictions.append(
                    pred.cpu()
                )

                labels_all.append(
                    labels.cpu()
                )

    return {
        "loss":
            total_loss
            / max(batches, 1),

        "predictions":
            torch.cat(
                predictions,
                dim=0,
            ).numpy(),

        "labels":
            torch.cat(
                labels_all,
                dim=0,
            ).numpy(),
    }


# ============================================================
# SAFE DIVISION
# ============================================================

def safe_divide(
    a,
    b,
):

    if b == 0:

        return 0.0

    return a / b


# ============================================================
# BINARY METRICS
# ============================================================

def binary_metrics(
    labels,
    predictions,
):

    tp = np.sum(
        (labels == 1)
        & (predictions == 1)
    )

    tn = np.sum(
        (labels == 0)
        & (predictions == 0)
    )

    fp = np.sum(
        (labels == 0)
        & (predictions == 1)
    )

    fn = np.sum(
        (labels == 1)
        & (predictions == 0)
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

    accuracy = safe_divide(
        tp + tn,
        len(labels),
    )

    return {

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "specificity":
            float(specificity),

        "f1":
            float(f1),

        "true_positive":
            int(tp),

        "true_negative":
            int(tn),

        "false_positive":
            int(fp),

        "false_negative":
            int(fn),
    }


# ============================================================
# MULTI-CLASS METRICS
# ============================================================

def multiclass_metrics(
    labels,
    predictions,
    num_classes,
):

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

    supports = np.array(
        [
            x["support"]
            for x in per_class
        ]
    )

    f1_values = np.array(
        [
            x["f1"]
            for x in per_class
        ]
    )

    weighted_f1 = safe_divide(
        np.sum(
            f1_values
            * supports
        ),
        np.sum(
            supports
        ),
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

        "weighted_f1":
            float(
                weighted_f1
            ),

        "per_class":
            per_class,
    }


# ============================================================
# DSM5 METRICS
# ============================================================

def dsm5_metrics(
    labels,
    predictions,
):

    labels = labels.astype(int)

    predictions = predictions.astype(int)

    n_labels = labels.shape[1]

    precisions = []

    recalls = []

    f1s = []

    supports = []

    for i in range(
        n_labels
    ):

        tp = np.sum(
            (labels[:, i] == 1)
            & (predictions[:, i] == 1)
        )

        fp = np.sum(
            (labels[:, i] == 0)
            & (predictions[:, i] == 1)
        )

        fn = np.sum(
            (labels[:, i] == 1)
            & (predictions[:, i] == 0)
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
            labels[:, i] == 1
        )

        precisions.append(
            precision
        )

        recalls.append(
            recall
        )

        f1s.append(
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
        f1s
    )

    weighted_f1 = safe_divide(
        np.sum(
            np.array(f1s)
            * np.array(supports)
        ),
        np.sum(
            supports
        ),
    )

    micro_tp = np.sum(
        (labels == 1)
        & (predictions == 1)
    )

    micro_fp = np.sum(
        (labels == 0)
        & (predictions == 1)
    )

    micro_fn = np.sum(
        (labels == 1)
        & (predictions == 0)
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

    exact_match = np.mean(
        np.all(
            labels == predictions,
            axis=1,
        )
    )

    per_label = {}

    for i, name in enumerate(
        DSM5_LABELS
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
                    f1s[i]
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
                exact_match
            ),

        "per_label":
            per_label,
    }


# ============================================================
# TASK METRICS
# ============================================================

def calculate_metrics(
    result,
    task,
):

    labels = result[
        "labels"
    ]

    predictions = result[
        "predictions"
    ]

    if task == "depression_detection":

        metrics = binary_metrics(
            labels,
            predictions,
        )

    elif task == "depression_severity":

        metrics = multiclass_metrics(
            labels,
            predictions,
            4,
        )

    elif task == "dsm5_symptoms":

        metrics = dsm5_metrics(
            labels,
            predictions,
        )

    else:

        raise ValueError(
            task
        )

    metrics["loss"] = (
        result["loss"]
    )

    return metrics


# ============================================================
# EVALUATE ALL
# ============================================================

def evaluate_all(
    model,
    loaders,
    device,
    split,
):

    print_section(
        f"{split.upper()} EVALUATION"
    )

    results = {}

    for task in TASK_NAMES:

        print(
            f"\nEvaluating "
            f"{task}..."
        )

        raw = evaluate_task(
            model,
            loaders[task],
            task,
            device,
        )

        metrics = calculate_metrics(
            raw,
            task,
        )

        results[task] = metrics

        if task == "depression_detection":

            print(
                f"  Accuracy: "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"  F1: "
                f"{metrics['f1']:.4f}"
            )

        elif task == "depression_severity":

            print(
                f"  Accuracy: "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"  Macro-F1: "
                f"{metrics['macro_f1']:.4f}"
            )

        else:

            print(
                f"  Macro-F1: "
                f"{metrics['macro_f1']:.4f}"
            )

            print(
                f"  Weighted-F1: "
                f"{metrics['weighted_f1']:.4f}"
            )

    return results


# ============================================================
# CHECKPOINT HELPERS
# ============================================================

RESUME_CHECKPOINT_DIR = OUTPUT_DIR / "best"
LATEST_CHECKPOINT_DIR = OUTPUT_DIR / "latest"


def save_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    epoch,
    path,
    best_score=None,
    best_epoch=None,
):
    path = Path(path)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save encoder/tokenizer in Hugging Face format.
    model.encoder.save_pretrained(path)
    tokenizer.save_pretrained(path)

    # Save the complete multi-task model + optimizer state.
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": (
            scaler.state_dict()
            if scaler is not None
            else None
        ),
        "epoch": epoch,
        "seed": SEED,
        "best_score": best_score,
        "best_epoch": best_epoch,
    }

    torch.save(
        state,
        path / "multitask_training_state.pt",
    )


def load_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    path,
    device,
):
    path = Path(path)
    state_file = path / "multitask_training_state.pt"

    if not state_file.exists():
        raise FileNotFoundError(
            f"Training state not found:\n{state_file}"
        )

    print_section("RESUMING FROM CHECKPOINT")

    print(f"Checkpoint:\n{path}")

    checkpoint = torch.load(
        state_file,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    if (
        scaler is not None
        and checkpoint.get("scaler_state_dict") is not None
    ):
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    saved_epoch = int(
        checkpoint.get("epoch", 0)
    )

    saved_best_score = checkpoint.get(
        "best_score",
        None,
    )

    saved_best_epoch = checkpoint.get(
        "best_epoch",
        saved_epoch,
    )

    print(
        f"\n✓ Loaded checkpoint successfully."
    )

    print(
        f"Saved epoch : {saved_epoch}"
    )

    if saved_best_score is not None:
        print(
            f"Best score  : {saved_best_score:.6f}"
        )

    print(
        f"Best epoch  : {saved_best_epoch}"
    )

    return (
        saved_epoch,
        saved_best_score,
        saved_best_epoch,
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
        "RoBERTa Joint Multi-Task Training"
    )

    print("=" * 70)

    set_seed(
        SEED
    )

    # ========================================================
    # DEVICE
    # ========================================================

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            f"\nGPU:"
            f" {torch.cuda.get_device_name(0)}"
        )

        print(
            f"VRAM:"
            f" {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "\nWARNING: CUDA unavailable."
        )

    # ========================================================
    # DAPT CHECKPOINT
    # ========================================================

    print_section(
        "DAPT CHECKPOINT"
    )

    print(
        DAPT_MODEL_PATH
    )

    if not DAPT_MODEL_PATH.exists():

        raise FileNotFoundError(
            "\nRoBERTa DAPT checkpoint "
            "does not exist.\n\n"
            f"Expected:\n"
            f"{DAPT_MODEL_PATH}\n\n"
            "Find the actual checkpoint with:\n"
            "Get-ChildItem models -Recurse "
            "-Filter model.safetensors"
        )

    # ========================================================
    # TOKENIZER
    # ========================================================

    tokenizer = (
        AutoTokenizer.from_pretrained(
            str(DAPT_MODEL_PATH)
        )
    )

    print(
        f"\nTokenizer:"
        f" {type(tokenizer).__name__}"
    )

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

    model = (
        RoBERTaMultiTaskModel(
            DAPT_MODEL_PATH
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
    # TRAINING STEPS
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
        f"Epochs:"
        f" {NUM_EPOCHS}"
    )

    print(
        f"Batch size:"
        f" {BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation:"
        f" {GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Learning rate:"
        f" {LEARNING_RATE}"
    )

    print(
        f"Total optimization steps:"
        f" {total_steps:,}"
    )

    print(
        f"Warmup steps:"
        f" {warmup_steps:,}"
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step:
                min(
                    1.0,
                    (step + 1)
                    / max(
                        warmup_steps,
                        1,
                    ),
                ),
        )
    )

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
    # RESUME FROM BEST CHECKPOINT
    #
    # Your inspected checkpoint contains epoch = 1.
    # Therefore training will continue from Epoch 2.
    # ========================================================

    resume = True

    start_epoch = 1
    best_score = -float("inf")
    best_epoch = None

    if (
        resume
        and RESUME_CHECKPOINT_DIR.exists()
        and (
            RESUME_CHECKPOINT_DIR
            / "multitask_training_state.pt"
        ).exists()
    ):

        (
            saved_epoch,
            saved_best_score,
            saved_best_epoch,
        ) = load_checkpoint(
            model,
            tokenizer,
            optimizer,
            scheduler,
            scaler,
            RESUME_CHECKPOINT_DIR,
            device,
        )

        start_epoch = saved_epoch + 1

        if saved_best_score is not None:
            best_score = float(
                saved_best_score
            )

        best_epoch = saved_best_epoch

        print(
            f"\n✓ RESUMING TRAINING"
        )

        print(
            f"Previous epoch : {saved_epoch}"
        )

        print(
            f"Starting epoch : {start_epoch}"
        )

        print(
            f"Remaining      : "
            f"{max(NUM_EPOCHS - saved_epoch, 0)} epoch(s)"
        )

    else:

        print(
            "\nNo resume checkpoint found."
        )

        print(
            "Starting from the DAPT checkpoint."
        )

    # ========================================================
    # NOTHING LEFT TO TRAIN
    # ========================================================

    if start_epoch > NUM_EPOCHS:

        print_section(
            "TRAINING ALREADY COMPLETE"
        )

        print(
            f"Checkpoint epoch: "
            f"{start_epoch - 1}"
        )

        print(
            "No additional training is required."
        )

        return

    # ========================================================
    # TRAIN
    # ========================================================

    history = []

    for epoch in range(
        start_epoch,
        NUM_EPOCHS + 1,
    ):

        epoch_start = time.time()

        (
            train_loss,
            task_losses,
            _,
        ) = train_one_epoch(
            model,
            train_loaders,
            optimizer,
            scheduler,
            scaler,
            device,
            epoch,
        )

        validation_results = (
            evaluate_all(
                model,
                validation_loaders,
                device,
                "validation",
            )
        )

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

        mean_f1 = (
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
            f"Training Loss:"
            f" {train_loss:.4f}"
        )

        print(
            f"Detection F1:"
            f" {detection_f1:.4f}"
        )

        print(
            f"Severity Macro-F1:"
            f" {severity_f1:.4f}"
        )

        print(
            f"DSM-5 Macro-F1:"
            f" {dsm5_f1:.4f}"
        )

        print(
            f"Mean Multi-Task F1:"
            f" {mean_f1:.4f}"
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
                    mean_f1,

                "epoch_time_seconds":
                    epoch_time,
            }
        )

        # ----------------------------------------------------
        # ALWAYS SAVE LATEST CHECKPOINT
        #
        # This protects you if training is stopped again.
        # ----------------------------------------------------

        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            scheduler,
            scaler,
            epoch,
            LATEST_CHECKPOINT_DIR,
            best_score,
            best_epoch,
        )

        print(
            "\n✓ Latest checkpoint saved."
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if mean_f1 > best_score:

            best_score = mean_f1

            best_epoch = epoch

            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                scheduler,
                scaler,
                epoch,
                OUTPUT_DIR / "best",
                best_score,
                best_epoch,
            )

            print(
                "\n✓ New best RoBERTa "
                "multi-task model."
            )

        else:

            print(
                "\nBest checkpoint retained."
            )

    # ========================================================
    # TEST
    # ========================================================

    test_results = (
        evaluate_all(
            model,
            test_loaders,
            device,
            "test",
        )
    )

    detection_f1 = (
        test_results[
            "depression_detection"
        ]["f1"]
    )

    severity_f1 = (
        test_results[
            "depression_severity"
        ]["macro_f1"]
    )

    dsm5_f1 = (
        test_results[
            "dsm5_symptoms"
        ]["macro_f1"]
    )

    mean_f1 = (
        detection_f1
        + severity_f1
        + dsm5_f1
    ) / 3.0

    # ========================================================
    # FINAL MODEL
    # ========================================================

    final_path = (
        OUTPUT_DIR
        / "final"
    )

    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        scheduler,
        scaler,
        NUM_EPOCHS,
        final_path,
        best_score,
        best_epoch,
    )

    # ========================================================
    # RESULTS
    # ========================================================

    results = {

        "project":
            "MindAdapt-XAI",

        "model":
            "roberta",

        "base_encoder":
            "roberta-base",

        "training_mode":
            "DAPT + Multi-Task",

        "dapt_checkpoint":
            str(
                DAPT_MODEL_PATH
            ),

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

        "task_sampling":
            "equal_probability",

        "loss_weights":
            LOSS_WEIGHTS,

        "best_epoch":
            best_epoch,

        "best_validation_mean_f1":
            best_score,

        "test_mean_multitask_f1":
            mean_f1,

        "test_results":
            test_results,

        "training_history":
            history,

        "model_output":
            str(
                final_path
            ),
    }

    results_file = (
        RESULTS_DIR
        / "roberta_multitask_results.json"
    )

    with open(
        results_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    # ========================================================
    # FINAL
    # ========================================================

    print_section(
        "ROBERTA MULTI-TASK TRAINING COMPLETED"
    )

    print(
        "\nModel:"
    )

    print(
        "  RoBERTa"
    )

    print(
        "\nDAPT checkpoint:"
    )

    print(
        f"  {DAPT_MODEL_PATH}"
    )

    print(
        "\nFinal TEST metrics:"
    )

    print(
        f"  Depression Detection F1 : "
        f"{detection_f1:.4f}"
    )

    print(
        f"  Severity Macro-F1       : "
        f"{severity_f1:.4f}"
    )

    print(
        f"  DSM-5 Macro-F1          : "
        f"{dsm5_f1:.4f}"
    )

    print(
        f"  Mean Multi-Task F1      : "
        f"{mean_f1:.4f}"
    )

    print(
        "\nBest validation epoch:"
    )

    print(
        f"  {best_epoch}"
    )

    print(
        "\nFinal model:"
    )

    print(
        f"  {final_path}"
    )

    print(
        "\nResults:"
    )

    print(
        f"  {results_file}"
    )

    print()
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()