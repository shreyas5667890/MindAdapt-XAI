import os
import sys
from pathlib import Path

import torch
import transformers

from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
)


MODEL_ID = "answerdotai/ModernBERT-base"

TRAIN_DATASET = Path(
    "data/processed/tokenized/modernbert/train"
)

VALIDATION_DATASET = Path(
    "data/processed/tokenized/modernbert/validation"
)


print("=" * 70)
print("MindAdapt-XAI - ModernBERT PRE-FLIGHT CHECK")
print("=" * 70)


# ============================================================
# PYTHON
# ============================================================

print("\n[1] Python")

print(
    "Version:",
    sys.version
)

print(
    "Executable:",
    sys.executable
)


# ============================================================
# HUGGING FACE CACHE
# ============================================================

print("\n[2] Hugging Face cache")

for variable in [
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TRANSFORMERS_CACHE",
]:

    print(
        f"{variable}:",
        os.environ.get(
            variable,
            "NOT SET"
        )
    )


# ============================================================
# PYTORCH
# ============================================================

print("\n[3] PyTorch")

print(
    "PyTorch:",
    torch.__version__
)

print(
    "CUDA:",
    torch.version.cuda
)

print(
    "CUDA available:",
    torch.cuda.is_available()
)

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA is unavailable."
    )


print(
    "GPU:",
    torch.cuda.get_device_name(0)
)

props = torch.cuda.get_device_properties(0)

print(
    "VRAM:",
    round(
        props.total_memory / 1024**3,
        2
    ),
    "GB"
)

print(
    "BF16:",
    torch.cuda.is_bf16_supported()
)


# ============================================================
# TRANSFORMERS
# ============================================================

print("\n[4] Transformers")

print(
    "Transformers:",
    transformers.__version__
)


# ============================================================
# MODERNBERT CONFIG
# ============================================================

print("\n[5] Loading ModernBERT tokenizer")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    use_fast=True,
)

print(
    "Tokenizer:",
    type(tokenizer).__name__
)

print(
    "Vocabulary:",
    len(tokenizer)
)


# ============================================================
# MODEL
# ============================================================

print("\n[6] Loading ModernBERT model")

model = AutoModelForMaskedLM.from_pretrained(
    MODEL_ID
)

print(
    "Model:",
    type(model).__name__
)


# ============================================================
# MOVE MODEL TO GPU
# ============================================================

print("\n[7] Moving model to GPU")

model = model.cuda()

print("Model successfully moved to GPU.")


# ============================================================
# REAL MLM FORWARD TEST
# ============================================================

print("\n[8] MLM forward-pass test")

text = (
    "I feel very sad and depressed today."
)

inputs = tokenizer(
    text,
    return_tensors="pt",
)

inputs = {
    key: value.cuda()
    for key, value in inputs.items()
}

labels = (
    inputs["input_ids"]
    .clone()
)

# Ignore everything initially
labels[:] = -100

# Select one non-special token
valid_positions = []

for i, token_id in enumerate(
    inputs["input_ids"][0]
):

    if token_id not in [
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.pad_token_id,
    ]:

        valid_positions.append(i)

if not valid_positions:

    raise RuntimeError(
        "No valid MLM token found."
    )

position = valid_positions[0]

labels[0, position] = (
    inputs["input_ids"][0, position]
)

outputs = model(
    **inputs,
    labels=labels,
)

loss = outputs.loss

print(
    "MLM loss:",
    loss.item()
)

print(
    "Loss finite:",
    torch.isfinite(loss).item()
)

if not torch.isfinite(loss):

    raise RuntimeError(
        "ModernBERT MLM loss is NaN/Inf."
    )


# ============================================================
# TOKENIZED DATASET
# ============================================================

print("\n[9] Checking tokenized datasets")


if not TRAIN_DATASET.exists():

    raise FileNotFoundError(
        f"Train dataset not found:\n"
        f"{TRAIN_DATASET}"
    )


if not VALIDATION_DATASET.exists():

    raise FileNotFoundError(
        f"Validation dataset not found:\n"
        f"{VALIDATION_DATASET}"
    )


train = load_from_disk(
    str(TRAIN_DATASET)
)

validation = load_from_disk(
    str(VALIDATION_DATASET)
)

print(
    "Train examples:",
    f"{len(train):,}"
)

print(
    "Validation examples:",
    f"{len(validation):,}"
)


# ============================================================
# DATASET COLUMNS
# ============================================================

print("\n[10] Dataset structure")

print(
    "Train columns:",
    train.column_names
)

print(
    "Validation columns:",
    validation.column_names
)


required_columns = [
    "input_ids",
    "attention_mask",
]

for column in required_columns:

    if column not in train.column_names:

        raise RuntimeError(
            f"Missing required column: "
            f"{column}"
        )


# ============================================================
# SAMPLE TOKENIZED EXAMPLE
# ============================================================

print("\n[11] Tokenized sample")

sample = train[0]

print(
    "input_ids length:",
    len(sample["input_ids"])
)

print(
    "attention_mask length:",
    len(sample["attention_mask"])
)

print(
    "First tokens:",
    sample["input_ids"][:20]
)


# ============================================================
# GPU MEMORY
# ============================================================

print("\n[12] GPU memory after model test")

print(
    "Allocated:",
    round(
        torch.cuda.memory_allocated()
        / 1024**3,
        2
    ),
    "GB"
)

print(
    "Reserved:",
    round(
        torch.cuda.memory_reserved()
        / 1024**3,
        2
    ),
    "GB"
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)

print(
    "ALL MODERNBERT PRE-FLIGHT CHECKS PASSED"
)

print("=" * 70)

print("\nReady for DAPT.")

print(
    "\nRecommended training command:"
)

print(
    "python training\\dapt\\train_dapt_1m.py "
    "--model modernbert "
    "--max_train_samples 1000000 "
    "--max_validation_samples 1000 "
    "--bf16 "
    "--learning_rate 1e-5"
)

print("=" * 70)