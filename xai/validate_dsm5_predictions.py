# ============================================================
# MindAdapt-XAI
# DSM-5 Multi-Task Prediction Validation
#
# Purpose:
#   Validate whether the DSM-5 head behaves consistently with
#   the depression detection and severity heads.
#
# Model:
#   Final jointly-trained RoBERTa
#
# NO TRAINING IS PERFORMED
# ============================================================

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "multitask"
    / "roberta"
    / "final"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "xai"
    / "roberta"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_LENGTH = 512

DSM5_THRESHOLD = 0.50

SEED = 42


# ============================================================
# LABELS
# ============================================================

DETECTION_LABELS = [
    "Non-depressed",
    "Depressed",
]

SEVERITY_LABELS = [
    "minimum",
    "mild",
    "moderate",
    "severe",
]

DSM5_LABELS = [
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
# CONTROLLED TEST CASES
# ============================================================

TEST_CASES = [

    {
        "name": "General Depression",
        "text": (
            "I feel depressed and sad almost every day "
            "and nothing makes me happy anymore."
        ),
    },

    {
        "name": "Anhedonia",
        "text": (
            "I have lost interest in activities I "
            "previously enjoyed."
        ),
    },

    {
        "name": "Fatigue",
        "text": (
            "I have been feeling exhausted and tired "
            "every day even after resting."
        ),
    },

    {
        "name": "Sleep Problems",
        "text": (
            "I cannot sleep properly at night and "
            "I wake up several times."
        ),
    },

    {
        "name": "Appetite Change",
        "text": (
            "I have completely lost my appetite and "
            "hardly eat anything anymore."
        ),
    },

    {
        "name": "Worthlessness",
        "text": (
            "I feel worthless and believe that I am "
            "a burden to everyone around me."
        ),
    },

    {
        "name": "Cognitive Problems",
        "text": (
            "I cannot concentrate on anything and "
            "I keep forgetting simple things."
        ),
    },

    {
        "name": "Psychomotor",
        "text": (
            "I have become extremely slow in my movements "
            "and it takes me a long time to do simple tasks."
        ),
    },

    {
        "name": "Suicidal Thoughts",
        "text": (
            "I sometimes think about ending my life "
            "and feel that there is no reason to continue."
        ),
    },

    {
        "name": "Mixed Symptoms",
        "text": (
            "I feel hopeless, exhausted and worthless. "
            "I no longer enjoy anything, I cannot sleep "
            "properly and I have trouble concentrating."
        ),
    },

]


# ============================================================
# PRINT SECTION
# ============================================================

def print_section(title):

    print()

    print("=" * 70)

    print(title)

    print("=" * 70)


# ============================================================
# MODEL
# ============================================================

class MultiTaskModel(nn.Module):

    def __init__(
        self,
        encoder,
        depression_head,
        severity_head,
        dsm5_head,
    ):

        super().__init__()

        self.encoder = encoder

        self.depression_head = (
            depression_head
        )

        self.severity_head = (
            severity_head
        )

        self.dsm5_head = (
            dsm5_head
        )

    def forward(
        self,
        input_ids,
        attention_mask,
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden = (
            outputs.last_hidden_state
        )

        mask = (
            attention_mask
            .unsqueeze(-1)
            .float()
        )

        hidden = (
            hidden * mask
        )

        summed = hidden.sum(
            dim=1
        )

        counts = mask.sum(
            dim=1
        ).clamp(
            min=1e-9
        )

        pooled = (
            summed / counts
        )

        return {

            "depression":
                self.depression_head(
                    pooled
                ),

            "severity":
                self.severity_head(
                    pooled
                ),

            "dsm5":
                self.dsm5_head(
                    pooled
                ),
        }


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print_section(
        "LOADING FINAL ROBERTA MULTI-TASK MODEL"
    )

    print(
        f"\nModel:"
        f"\n{MODEL_PATH}"
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            str(MODEL_PATH)
        )
    )

    state_file = (
        MODEL_PATH
        / "multitask_training_state.pt"
    )

    if not state_file.exists():

        raise FileNotFoundError(
            "\nMissing multi-task state file:\n"
            f"{state_file}"
        )

    checkpoint = torch.load(
        state_file,
        map_location="cpu",
    )

    encoder = (
        AutoModel.from_pretrained(
            str(MODEL_PATH)
        )
    )

    hidden_size = (
        encoder.config.hidden_size
    )

    depression_head = nn.Linear(
        hidden_size,
        2,
    )

    severity_head = nn.Linear(
        hidden_size,
        4,
    )

    dsm5_head = nn.Linear(
        hidden_size,
        9,
    )

    model = MultiTaskModel(
        encoder=encoder,
        depression_head=depression_head,
        severity_head=severity_head,
        dsm5_head=dsm5_head,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    print(
        "\n✓ RoBERTa encoder loaded"
    )

    print(
        "✓ Depression Detection head loaded"
    )

    print(
        "✓ Depression Severity head loaded"
    )

    print(
        "✓ DSM-5 Symptoms head loaded"
    )

    return (
        model,
        tokenizer,
    )


# ============================================================
# PREDICT
# ============================================================

def predict(
    model,
    tokenizer,
    text,
    device,
):

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    input_ids = (
        encoded[
            "input_ids"
        ].to(device)
    )

    attention_mask = (
        encoded[
            "attention_mask"
        ].to(device)
    )

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    # --------------------------------------------------------
    # Depression detection
    # --------------------------------------------------------

    detection_probs = torch.softmax(
        outputs[
            "depression"
        ],
        dim=-1,
    )[0]

    detection_id = int(
        detection_probs.argmax()
    )

    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    severity_probs = torch.softmax(
        outputs[
            "severity"
        ],
        dim=-1,
    )[0]

    severity_id = int(
        severity_probs.argmax()
    )

    # --------------------------------------------------------
    # DSM-5
    # --------------------------------------------------------

    dsm5_probs = torch.sigmoid(
        outputs[
            "dsm5"
        ]
    )[0]

    dsm5_predictions = (
        dsm5_probs
        >= DSM5_THRESHOLD
    )

    return {

        "detection": {

            "id":
                detection_id,

            "label":
                DETECTION_LABELS[
                    detection_id
                ],

            "probability":
                float(
                    detection_probs[
                        detection_id
                    ]
                ),

            "probabilities":
                detection_probs
                .cpu()
                .tolist(),
        },

        "severity": {

            "id":
                severity_id,

            "label":
                SEVERITY_LABELS[
                    severity_id
                ],

            "probability":
                float(
                    severity_probs[
                        severity_id
                    ]
                ),

            "probabilities":
                severity_probs
                .cpu()
                .tolist(),
        },

        "dsm5": {

            "probabilities":
                dsm5_probs
                .cpu()
                .tolist(),

            "predictions":
                dsm5_predictions
                .int()
                .cpu()
                .tolist(),
        },
    }


# ============================================================
# PRINT DSM5 RESULTS
# ============================================================

def print_dsm5_results(
    result,
):

    probabilities = result[
        "dsm5"
    ][
        "probabilities"
    ]

    predictions = result[
        "dsm5"
    ][
        "predictions"
    ]

    print()

    print(
        "DSM-5 symptom probabilities:"
    )

    print(
        "-" * 70
    )

    for label, probability, prediction in zip(
        DSM5_LABELS,
        probabilities,
        predictions,
    ):

        status = (
            "PRESENT"
            if prediction == 1
            else
            "NOT DETECTED"
        )

        print(
            f"{label:<22}"
            f"{probability:>8.4f}"
            f"   {status}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "MindAdapt-XAI"
    )

    print(
        "DSM-5 Multi-Task Prediction Validation"
    )

    print(
        f"\nDSM-5 threshold:"
        f" {DSM5_THRESHOLD}"
    )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    np.random.seed(
        SEED
    )

    torch.manual_seed(
        SEED
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            f"\nGPU:"
            f" {torch.cuda.get_device_name(0)}"
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "\nCPU mode"
        )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    model, tokenizer = (
        load_model()
    )

    model = model.to(
        device
    )

    model.eval()

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    all_results = []

    # --------------------------------------------------------
    # Test cases
    # --------------------------------------------------------

    for index, case in enumerate(
        TEST_CASES,
        start=1,
    ):

        print_section(
            f"TEST CASE {index}: "
            f"{case['name']}"
        )

        print(
            "\nText:"
        )

        print(
            case["text"]
        )

        result = predict(
            model,
            tokenizer,
            case["text"],
            device,
        )

        # ----------------------------------------------------
        # Detection
        # ----------------------------------------------------

        print(
            "\nDepression Detection:"
        )

        print(
            f"  Prediction : "
            f"{result['detection']['label']}"
        )

        print(
            f"  Confidence : "
            f"{result['detection']['probability']:.4f}"
        )

        # ----------------------------------------------------
        # Severity
        # ----------------------------------------------------

        print(
            "\nDepression Severity:"
        )

        print(
            f"  Prediction : "
            f"{result['severity']['label']}"
        )

        print(
            f"  Confidence : "
            f"{result['severity']['probability']:.4f}"
        )

        # ----------------------------------------------------
        # DSM-5
        # ----------------------------------------------------

        print_dsm5_results(
            result
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        all_results.append(
            {
                "name":
                    case["name"],

                "text":
                    case["text"],

                "results":
                    result,
            }
        )

    # ========================================================
    # SAVE
    # ========================================================

    output_file = (
        OUTPUT_DIR
        / "dsm5_prediction_validation.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "project":
                    "MindAdapt-XAI",

                "model":
                    "RoBERTa",

                "model_type":
                    "shared_multitask",

                "threshold":
                    DSM5_THRESHOLD,

                "test_cases":
                    all_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print_section(
        "DSM-5 VALIDATION COMPLETE"
    )

    print(
        "\nTest cases:"
        f" {len(TEST_CASES)}"
    )

    print(
        "\nResults saved to:"
    )

    print(
        output_file
    )

    print(
        "\nNo model training was performed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()