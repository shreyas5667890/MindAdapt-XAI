# ============================================================
# MindAdapt-XAI
# Shared ModernBERT Multi-Task Model
#
# Task Heads:
#   1. Depression Detection  -> 2 classes
#   2. Depression Severity   -> 4 classes
#   3. DSM-5 Symptoms        -> 9 labels
#
# Encoder:
#   1,000,000-step DAPT-trained ModernBERT
# ============================================================

import os
from pathlib import Path

import torch
import torch.nn as nn

from transformers import (
    AutoConfig,
    AutoModel,
)


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# DAPT CHECKPOINT
# ============================================================

# IMPORTANT:
# Change ONLY this path if your 1,000,000-step checkpoint
# is stored somewhere else.

DAPT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "dapt"
    / "modernbert"
    / "1000000_seed42"
)


# ============================================================
# TASK CONFIGURATION
# ============================================================

NUM_DEPRESSION_CLASSES = 2

NUM_SEVERITY_CLASSES = 4

NUM_DSM5_LABELS = 9


DSM5_LABEL_NAMES = [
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


# ============================================================
# MODEL
# ============================================================

class MindAdaptMultiTaskModel(
    nn.Module
):

    def __init__(
        self,
        model_path,
        dropout=0.1,
    ):

        super().__init__()

        model_path = str(
            model_path
        )

        print()
        print("=" * 70)
        print(
            "LOADING SHARED MODERNBERT ENCODER"
        )
        print("=" * 70)

        print(
            f"\nCheckpoint:\n"
            f"{model_path}"
        )

        if not os.path.exists(
            model_path
        ):

            raise FileNotFoundError(
                "\nDAPT checkpoint was not found.\n\n"
                f"Expected:\n{model_path}\n\n"
                "Please check DAPT_MODEL_PATH."
            )

        # ----------------------------------------------------
        # Load DAPT-trained ModernBERT
        # ----------------------------------------------------

        self.encoder = AutoModel.from_pretrained(
            model_path
        )

        config = self.encoder.config

        hidden_size = (
            config.hidden_size
        )

        print(
            f"\nEncoder hidden size: "
            f"{hidden_size}"
        )

        print(
            f"Model type: "
            f"{config.model_type}"
        )

        # ----------------------------------------------------
        # Shared dropout
        # ----------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )

        # ----------------------------------------------------
        # TASK HEAD 1
        #
        # Depression Detection
        # 0 = Non-depressed
        # 1 = Depressed
        # ----------------------------------------------------

        self.depression_head = nn.Linear(
            hidden_size,
            NUM_DEPRESSION_CLASSES,
        )

        # ----------------------------------------------------
        # TASK HEAD 2
        #
        # Depression Severity
        # 0 = Minimum
        # 1 = Mild
        # 2 = Moderate
        # 3 = Severe
        # ----------------------------------------------------

        self.severity_head = nn.Linear(
            hidden_size,
            NUM_SEVERITY_CLASSES,
        )

        # ----------------------------------------------------
        # TASK HEAD 3
        #
        # DSM-5 Multi-Label Classification
        # ----------------------------------------------------

        self.dsm5_head = nn.Linear(
            hidden_size,
            NUM_DSM5_LABELS,
        )

        print()
        print(
            "Task heads created:"
        )

        print(
            f"  Depression Detection : "
            f"{NUM_DEPRESSION_CLASSES} classes"
        )

        print(
            f"  Depression Severity  : "
            f"{NUM_SEVERITY_CLASSES} classes"
        )

        print(
            f"  DSM-5 Symptoms       : "
            f"{NUM_DSM5_LABELS} labels"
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

        # ----------------------------------------------------
        # ModernBERT returns last_hidden_state
        #
        # Mean pooling is used instead of relying on a
        # special CLS representation.
        # ----------------------------------------------------

        last_hidden_state = (
            outputs.last_hidden_state
        )

        attention_mask_expanded = (
            attention_mask
            .unsqueeze(-1)
            .expand(
                last_hidden_state.size()
            )
            .float()
        )

        masked_embeddings = (
            last_hidden_state
            * attention_mask_expanded
        )

        summed_embeddings = (
            masked_embeddings.sum(
                dim=1
            )
        )

        token_counts = (
            attention_mask_expanded
            .sum(dim=1)
            .clamp(
                min=1e-9
            )
        )

        pooled_output = (
            summed_embeddings
            / token_counts
        )

        pooled_output = (
            self.dropout(
                pooled_output
            )
        )

        return pooled_output

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        input_ids,
        attention_mask,
        task=None,
    ):

        shared_representation = (
            self.get_shared_representation(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        )

        # ----------------------------------------------------
        # If task is specified, return only that head.
        # This is useful for task-specific batches.
        # ----------------------------------------------------

        if task == "depression_detection":

            return {
                "logits":
                    self.depression_head(
                        shared_representation
                    ),

                "task":
                    task,
            }

        if task == "depression_severity":

            return {
                "logits":
                    self.severity_head(
                        shared_representation
                    ),

                "task":
                    task,
            }

        if task == "dsm5_symptoms":

            return {
                "logits":
                    self.dsm5_head(
                        shared_representation
                    ),

                "task":
                    task,
            }

        # ----------------------------------------------------
        # If no task is specified, return all three heads.
        # ----------------------------------------------------

        return {

            "depression_logits":
                self.depression_head(
                    shared_representation
                ),

            "severity_logits":
                self.severity_head(
                    shared_representation
                ),

            "dsm5_logits":
                self.dsm5_head(
                    shared_representation
                ),

        }


# ============================================================
# MODEL INFORMATION
# ============================================================

def print_model_information(
    model,
):

    print()
    print("=" * 70)
    print(
        "MODEL INFORMATION"
    )
    print("=" * 70)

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
        f"\nTotal parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )

    print(
        f"\nEncoder:"
    )

    print(
        f"  DAPT checkpoint: "
        f"{DAPT_MODEL_PATH}"
    )

    print(
        "\nTask heads:"
    )

    print(
        "  Depression Detection : "
        "2 outputs"
    )

    print(
        "  Depression Severity  : "
        "4 outputs"
    )

    print(
        "  DSM-5 Symptoms       : "
        "9 outputs"
    )


# ============================================================
# FORWARD PASS TEST
# ============================================================

def test_forward_pass(
    model,
    device,
):

    print()
    print("=" * 70)
    print(
        "FORWARD PASS TEST"
    )
    print("=" * 70)

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Create dummy input
    # --------------------------------------------------------

    batch_size = 2

    sequence_length = 32

    input_ids = torch.randint(
        low=0,
        high=1000,
        size=(
            batch_size,
            sequence_length,
        ),
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones(
        (
            batch_size,
            sequence_length,
        ),
        dtype=torch.long,
        device=device,
    )

    # --------------------------------------------------------
    # Move model
    # --------------------------------------------------------

    model = model.to(
        device
    )

    model.eval()

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    # --------------------------------------------------------
    # Check output shapes
    # --------------------------------------------------------

    depression_shape = (
        outputs[
            "depression_logits"
        ].shape
    )

    severity_shape = (
        outputs[
            "severity_logits"
        ].shape
    )

    dsm5_shape = (
        outputs[
            "dsm5_logits"
        ].shape
    )

    print(
        "\nOutput shapes:"
    )

    print(
        f"  Depression Detection : "
        f"{depression_shape}"
    )

    print(
        f"  Depression Severity  : "
        f"{severity_shape}"
    )

    print(
        f"  DSM-5 Symptoms       : "
        f"{dsm5_shape}"
    )

    # --------------------------------------------------------
    # Expected
    # --------------------------------------------------------

    expected_depression = (
        batch_size,
        NUM_DEPRESSION_CLASSES,
    )

    expected_severity = (
        batch_size,
        NUM_SEVERITY_CLASSES,
    )

    expected_dsm5 = (
        batch_size,
        NUM_DSM5_LABELS,
    )

    assert (
        depression_shape
        == expected_depression
    ), (
        f"Wrong depression output: "
        f"{depression_shape}"
    )

    assert (
        severity_shape
        == expected_severity
    ), (
        f"Wrong severity output: "
        f"{severity_shape}"
    )

    assert (
        dsm5_shape
        == expected_dsm5
    ), (
        f"Wrong DSM-5 output: "
        f"{dsm5_shape}"
    )

    print()
    print(
        "✓ Depression Detection head: PASS"
    )

    print(
        "✓ Depression Severity head: PASS"
    )

    print(
        "✓ DSM-5 Symptoms head: PASS"
    )

    print()
    print(
        "✓ SHARED ENCODER FORWARD PASS: PASS"
    )


# ============================================================
# TASK-SPECIFIC FORWARD TEST
# ============================================================

def test_task_specific_outputs(
    model,
    device,
):

    print()
    print("=" * 70)
    print(
        "TASK-SPECIFIC HEAD TEST"
    )
    print("=" * 70)

    batch_size = 2

    sequence_length = 32

    input_ids = torch.randint(
        0,
        1000,
        (
            batch_size,
            sequence_length,
        ),
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones(
        (
            batch_size,
            sequence_length,
        ),
        dtype=torch.long,
        device=device,
    )

    model.eval()

    with torch.no_grad():

        # ----------------------------------------------------
        # Detection
        # ----------------------------------------------------

        detection_output = model(
            input_ids,
            attention_mask,
            task="depression_detection",
        )

        # ----------------------------------------------------
        # Severity
        # ----------------------------------------------------

        severity_output = model(
            input_ids,
            attention_mask,
            task="depression_severity",
        )

        # ----------------------------------------------------
        # DSM-5
        # ----------------------------------------------------

        dsm5_output = model(
            input_ids,
            attention_mask,
            task="dsm5_symptoms",
        )

    print(
        "\nTask-specific outputs:"
    )

    print(
        "  Detection:"
        f" {detection_output['logits'].shape}"
    )

    print(
        "  Severity:"
        f" {severity_output['logits'].shape}"
    )

    print(
        "  DSM-5:"
        f" {dsm5_output['logits'].shape}"
    )

    assert (
        detection_output[
            "logits"
        ].shape
        == (
            batch_size,
            2,
        )
    )

    assert (
        severity_output[
            "logits"
        ].shape
        == (
            batch_size,
            4,
        )
    )

    assert (
        dsm5_output[
            "logits"
        ].shape
        == (
            batch_size,
            9,
        )
    )

    print()
    print(
        "✓ Task-specific forward pass: PASS"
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
        "Shared ModernBERT Multi-Task Model"
    )
    print("=" * 70)

    # ========================================================
    # DEVICE
    # ========================================================

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            f"\nGPU detected:"
        )

        print(
            f"  {torch.cuda.get_device_name(0)}"
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "\nWARNING: CUDA not available."
        )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = (
        MindAdaptMultiTaskModel(
            model_path=DAPT_MODEL_PATH,
            dropout=0.1,
        )
    )

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    print_model_information(
        model
    )

    # ========================================================
    # FORWARD PASS
    # ========================================================

    test_forward_pass(
        model,
        device,
    )

    # ========================================================
    # TASK HEAD TEST
    # ========================================================

    test_task_specific_outputs(
        model,
        device,
    )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print(
        "MULTI-TASK MODEL VALIDATION COMPLETE"
    )
    print("=" * 70)

    print(
        "\nShared encoder:"
    )

    print(
        "  DAPT-trained ModernBERT"
    )

    print(
        "  1,000,000-step checkpoint"
    )

    print(
        "\nTask heads:"
    )

    print(
        "  ✓ Depression Detection"
    )

    print(
        "  ✓ Depression Severity"
    )

    print(
        "  ✓ DSM-5 Symptoms"
    )

    print(
        "\nNo training performed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()