# ============================================================
# MindAdapt-XAI
# Integrated Gradients XAI
#
# Final Shared RoBERTa Multi-Task Model
#
# Tasks:
#   1. Depression Detection
#   2. Depression Severity
#   3. DSM-5 Symptoms
#
# XAI:
#   Integrated Gradients
#
# IMPORTANT:
#   No model training is performed.
# ============================================================

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# ============================================================
# PROJECT PATHS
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
IG_STEPS = 50
TOP_K_TOKENS = 20
SEED = 42


# ============================================================
# LABEL DEFINITIONS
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
# SEED
# ============================================================

def set_seed(seed=42):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# PRINT SECTION
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# MULTI-TASK MODEL
# ============================================================

class MultiTaskXAIModel(nn.Module):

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

        self.dropout = nn.Dropout(
            0.0
        )

    # ========================================================
    # SHARED REPRESENTATION
    # ========================================================

    def get_representation_from_embeddings(
        self,
        embeddings,
        attention_mask,
    ):

        outputs = self.encoder(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
        )

        hidden_states = (
            outputs.last_hidden_state
        )

        mask = (
            attention_mask
            .unsqueeze(-1)
            .float()
        )

        masked_hidden = (
            hidden_states
            * mask
        )

        summed = (
            masked_hidden.sum(
                dim=1
            )
        )

        counts = (
            mask.sum(
                dim=1
            ).clamp(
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
    # FORWARD FROM EMBEDDINGS
    # ========================================================

    def forward_from_embeddings(
        self,
        embeddings,
        attention_mask,
    ):

        representation = (
            self.get_representation_from_embeddings(
                embeddings,
                attention_mask,
            )
        )

        return {

            "depression":
                self.depression_head(
                    representation
                ),

            "severity":
                self.severity_head(
                    representation
                ),

            "dsm5":
                self.dsm5_head(
                    representation
                ),
        }


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print_section(
        "LOADING FINAL MULTI-TASK MODEL"
    )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"\nModel directory not found:\n"
            f"{MODEL_PATH}"
        )

    print(
        f"\nModel path:\n"
        f"{MODEL_PATH}"
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            str(MODEL_PATH)
        )
    )

    print(
        f"\nTokenizer:"
        f" {type(tokenizer).__name__}"
    )

    state_file = (
        MODEL_PATH
        / "multitask_training_state.pt"
    )

    if not state_file.exists():

        raise FileNotFoundError(
            "\nMulti-task training state not found:\n"
            f"{state_file}\n\n"
            "Expected the trained RoBERTa multi-task "
            "model state file."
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

    print(
        f"Hidden size: {hidden_size}"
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

    model = MultiTaskXAIModel(
        encoder=encoder,
        depression_head=depression_head,
        severity_head=severity_head,
        dsm5_head=dsm5_head,
    )

    state_dict = checkpoint[
        "model_state_dict"
    ]

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    print(
        "\n✓ Shared encoder loaded"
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
# INPUT EMBEDDINGS
# ============================================================

def get_input_embeddings(
    model,
    input_ids,
):

    embedding_layer = (
        model.encoder
        .get_input_embeddings()
    )

    return embedding_layer(
        input_ids
    )


# ============================================================
# TARGET SCORE
# ============================================================

def get_target_score(
    outputs,
    task,
    target_index,
):

    logits = outputs[
        task
    ]

    return logits[
        0,
        target_index
    ]


# ============================================================
# INTEGRATED GRADIENTS
# ============================================================

def integrated_gradients(
    model,
    input_ids,
    attention_mask,
    task,
    target_index,
    steps=50,
):

    model.eval()

    original_embeddings = (
        get_input_embeddings(
            model,
            input_ids,
        )
    ).detach()

    baseline_embeddings = (
        torch.zeros_like(
            original_embeddings
        )
    )

    difference = (
        original_embeddings
        - baseline_embeddings
    )

    total_gradients = (
        torch.zeros_like(
            original_embeddings
        )
    )

    for step in range(
        1,
        steps + 1,
    ):

        alpha = (
            float(step)
            / float(steps)
        )

        interpolated = (
            baseline_embeddings
            + alpha
            * difference
        )

        interpolated = (
            interpolated
            .detach()
            .requires_grad_()
        )

        model.zero_grad(
            set_to_none=True
        )

        outputs = (
            model.forward_from_embeddings(
                interpolated,
                attention_mask,
            )
        )

        target = get_target_score(
            outputs,
            task,
            target_index,
        )

        gradients = torch.autograd.grad(
            target,
            interpolated,
            retain_graph=False,
            create_graph=False,
        )[0]

        total_gradients += (
            gradients.detach()
        )

    average_gradients = (
        total_gradients
        / float(steps)
    )

    attributions = (
        difference
        * average_gradients
    )

    token_attributions = (
        attributions
        .sum(dim=-1)
        .squeeze(0)
        .detach()
        .cpu()
        .numpy()
    )

    return token_attributions


# ============================================================
# CLEAN RO BERTA TOKEN
# ============================================================

def clean_token(
    token,
):

    # RoBERTa whitespace marker
    token = token.replace(
        "Ġ",
        " ",
    )

    # Byte-level BPE artifacts
    token = token.replace(
        "Ċ",
        "\n",
    )

    token = token.replace(
        "ĉ",
        " ",
    )

    return token


# ============================================================
# CONVERT TOKENS TO HUMAN-READABLE TOKENS
# ============================================================

def build_token_explanations(
    tokenizer,
    input_ids,
    attributions,
    attention_mask,
):

    token_ids = (
        input_ids[
            0
        ]
        .detach()
        .cpu()
        .tolist()
    )

    mask = (
        attention_mask[
            0
        ]
        .detach()
        .cpu()
        .tolist()
    )

    raw_tokens = (
        tokenizer.convert_ids_to_tokens(
            token_ids
        )
    )

    explanations = []

    for i, (
        token,
        attribution,
        active,
    ) in enumerate(
        zip(
            raw_tokens,
            attributions,
            mask,
        )
    ):

        if not active:
            continue

        if (
            token
            in tokenizer.all_special_tokens
        ):
            continue

        cleaned = clean_token(
            token
        )

        if not cleaned.strip():
            continue

        explanations.append(
            {
                "position": i,
                "token": cleaned.strip(),
                "attribution": float(
                    attribution
                ),
                "absolute_attribution": float(
                    abs(attribution)
                ),
                "direction": (
                    "positive"
                    if attribution >= 0
                    else "negative"
                ),
            }
        )

    explanations.sort(
        key=lambda x:
            x["absolute_attribution"],
        reverse=True,
    )

    return explanations


# ============================================================
# BUILD CLEAN HIGHLIGHTED TEXT
# ============================================================

def build_highlighted_text(
    tokenizer,
    input_ids,
    attributions,
    attention_mask,
):

    token_ids = (
        input_ids[
            0
        ]
        .detach()
        .cpu()
        .tolist()
    )

    mask = (
        attention_mask[
            0
        ]
        .detach()
        .cpu()
        .tolist()
    )

    raw_tokens = (
        tokenizer.convert_ids_to_tokens(
            token_ids
        )
    )

    pieces = []

    for token, attribution, active in zip(
        raw_tokens,
        attributions,
        mask,
    ):

        if not active:
            continue

        if (
            token
            in tokenizer.all_special_tokens
        ):
            continue

        token = clean_token(
            token
        )

        if not token:
            continue

        pieces.append(
            {
                "text": token,
                "attribution": float(
                    attribution
                ),
            }
        )

    return pieces


# ============================================================
# PREDICTION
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
        padding=False,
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

        embeddings = (
            get_input_embeddings(
                model,
                input_ids,
            )
        )

        outputs = (
            model.forward_from_embeddings(
                embeddings,
                attention_mask,
            )
        )

    # --------------------------------------------------------
    # Detection
    # --------------------------------------------------------

    detection_probs = torch.softmax(
        outputs[
            "depression"
        ],
        dim=-1,
    )[0]

    detection_id = int(
        torch.argmax(
            detection_probs
        ).item()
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
        torch.argmax(
            severity_probs
        ).item()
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
        dsm5_probs >= 0.5
    ).long()

    return {

        "input_ids":
            input_ids,

        "attention_mask":
            attention_mask,

        "outputs":
            outputs,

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
                    ].item()
                ),

            "probabilities":
                [
                    float(x)
                    for x
                    in detection_probs
                    .cpu()
                    .tolist()
                ],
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
                    ].item()
                ),

            "probabilities":
                [
                    float(x)
                    for x
                    in severity_probs
                    .cpu()
                    .tolist()
                ],
        },

        "dsm5": {

            "probabilities":
                [
                    float(x)
                    for x
                    in dsm5_probs
                    .cpu()
                    .tolist()
                ],

            "predictions":
                [
                    int(x)
                    for x
                    in dsm5_predictions
                    .cpu()
                    .tolist()
                ],
        },
    }


# ============================================================
# GENERATE EXPLANATIONS
# ============================================================

def explain_prediction(
    model,
    tokenizer,
    prediction,
):

    input_ids = prediction[
        "input_ids"
    ]

    attention_mask = prediction[
        "attention_mask"
    ]

    explanations = {}

    # ========================================================
    # DEPRESSION DETECTION
    # ========================================================

    target = prediction[
        "detection"
    ]["id"]

    attr = integrated_gradients(
        model,
        input_ids,
        attention_mask,
        "depression",
        target,
        IG_STEPS,
    )

    tokens = build_token_explanations(
        tokenizer,
        input_ids,
        attr,
        attention_mask,
    )

    highlighted = build_highlighted_text(
        tokenizer,
        input_ids,
        attr,
        attention_mask,
    )

    explanations[
        "depression_detection"
    ] = {

        "target":
            prediction[
                "detection"
            ],

        "top_tokens":
            tokens[
                :TOP_K_TOKENS
            ],

        "highlighted_text":
            highlighted,
    }

    # ========================================================
    # DEPRESSION SEVERITY
    # ========================================================

    target = prediction[
        "severity"
    ]["id"]

    attr = integrated_gradients(
        model,
        input_ids,
        attention_mask,
        "severity",
        target,
        IG_STEPS,
    )

    tokens = build_token_explanations(
        tokenizer,
        input_ids,
        attr,
        attention_mask,
    )

    highlighted = build_highlighted_text(
        tokenizer,
        input_ids,
        attr,
        attention_mask,
    )

    explanations[
        "depression_severity"
    ] = {

        "target":
            prediction[
                "severity"
            ],

        "top_tokens":
            tokens[
                :TOP_K_TOKENS
            ],

        "highlighted_text":
            highlighted,
    }

    # ========================================================
    # DSM-5
    # ========================================================

    dsm5_explanations = {}

    for label_index, label_name in enumerate(
        DSM5_LABELS
    ):

        attr = integrated_gradients(
            model,
            input_ids,
            attention_mask,
            "dsm5",
            label_index,
            IG_STEPS,
        )

        tokens = build_token_explanations(
            tokenizer,
            input_ids,
            attr,
            attention_mask,
        )

        highlighted = build_highlighted_text(
            tokenizer,
            input_ids,
            attr,
            attention_mask,
        )

        dsm5_explanations[
            label_name
        ] = {

            "prediction":
                prediction[
                    "dsm5"
                ]["predictions"][
                    label_index
                ],

            "probability":
                prediction[
                    "dsm5"
                ]["probabilities"][
                    label_index
                ],

            "top_tokens":
                tokens[
                    :TOP_K_TOKENS
                ],

            "highlighted_text":
                highlighted,
        }

    explanations[
        "dsm5_symptoms"
    ] = dsm5_explanations

    return explanations


# ============================================================
# PRINT CLEAN EXPLANATIONS
# ============================================================

def print_top_tokens(
    tokens,
    count=10,
):

    for item in tokens[:count]:

        direction = (
            "+"
            if item[
                "attribution"
            ] >= 0
            else "-"
        )

        print(
            f"  {item['token']:<20}"
            f" {direction}"
            f"{abs(item['attribution']):.6f}"
        )


def print_results(
    text,
    prediction,
    explanations,
):

    print_section(
        "XAI PREDICTION"
    )

    print(
        "\nInput:"
    )

    print(
        text
    )

    # ========================================================
    # DETECTION
    # ========================================================

    detection = prediction[
        "detection"
    ]

    print_section(
        "DEPRESSION DETECTION"
    )

    print(
        f"Prediction: "
        f"{detection['label']}"
    )

    print(
        f"Confidence: "
        f"{detection['probability']:.4f}"
    )

    print(
        "\nTop influential words:"
    )

    print_top_tokens(
        explanations[
            "depression_detection"
        ][
            "top_tokens"
        ]
    )

    # ========================================================
    # SEVERITY
    # ========================================================

    severity = prediction[
        "severity"
    ]

    print_section(
        "DEPRESSION SEVERITY"
    )

    print(
        f"Prediction: "
        f"{severity['label']}"
    )

    print(
        f"Confidence: "
        f"{severity['probability']:.4f}"
    )

    print(
        "\nTop influential words:"
    )

    print_top_tokens(
        explanations[
            "depression_severity"
        ][
            "top_tokens"
        ]
    )

    # ========================================================
    # DSM-5
    # ========================================================

    print_section(
        "DSM-5 SYMPTOMS"
    )

    for label in DSM5_LABELS:

        info = explanations[
            "dsm5_symptoms"
        ][label]

        status = (
            "PRESENT"
            if info[
                "prediction"
            ] == 1
            else
            "NOT DETECTED"
        )

        print(
            f"\n{label}: "
            f"{status}"
            f" "
            f"({info['probability']:.4f})"
        )

        print(
            "  Important words:"
        )

        print_top_tokens(
            info[
                "top_tokens"
            ],
            count=5,
        )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    text,
    prediction,
    explanations,
):

    output = {

        "project":
            "MindAdapt-XAI",

        "model":
            "RoBERTa",

        "model_type":
            "shared_multitask",

        "xai_method":
            "Integrated Gradients",

        "ig_steps":
            IG_STEPS,

        "top_k_tokens":
            TOP_K_TOKENS,

        "input_text":
            text,

        "predictions": {

            "depression_detection":
                prediction[
                    "detection"
                ],

            "depression_severity":
                prediction[
                    "severity"
                ],

            "dsm5_symptoms":
                prediction[
                    "dsm5"
                ],
        },

        "explanations":
            explanations,
    }

    output_file = (
        OUTPUT_DIR
        / "integrated_gradients_example.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return output_file


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "MindAdapt-XAI"
    )

    print(
        "Integrated Gradients XAI"
    )

    print(
        "Shared RoBERTa Multi-Task Model"
    )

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
            f"\nGPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "\nCPU mode"
        )

    # ========================================================
    # LOAD
    # ========================================================

    model, tokenizer = (
        load_model()
    )

    model = model.to(
        device
    )

    model.eval()

    # ========================================================
    # EXAMPLE
    # ========================================================

    text = (
        "I have been feeling tired and "
        "hopeless lately and I don't enjoy "
        "the things I used to."
    )

    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = predict(
        model,
        tokenizer,
        text,
        device,
    )

    # ========================================================
    # XAI
    # ========================================================

    print_section(
        "GENERATING INTEGRATED GRADIENTS"
    )

    print(
        f"\nIG steps: {IG_STEPS}"
    )

    print(
        "\nGenerating explanations for:"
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

    explanations = (
        explain_prediction(
            model,
            tokenizer,
            prediction,
        )
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print_results(
        text,
        prediction,
        explanations,
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_file = save_results(
        text,
        prediction,
        explanations,
    )

    print_section(
        "XAI COMPLETE"
    )

    print(
        "\nResults saved to:"
    )

    print(
        output_file
    )

    print(
        "\n✓ Clean RoBERTa tokens used"
    )

    print(
        "✓ Tokenizer artifacts removed"
    )

    print(
        "✓ Positive/negative attribution preserved"
    )

    print(
        "✓ Highlighted token information saved"
    )

    print(
        "\nNo model training was performed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()