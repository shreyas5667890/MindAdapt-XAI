import torch
from pathlib import Path

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForMaskedLM,
)


# ============================================================
# MindAdapt-XAI
# Temporary DeBERTa-v3 Compatibility Test
# ============================================================

MODEL_ID = "microsoft/deberta-v3-base"

CHECKPOINT = Path(
    r"D:\Shreyas\hf_cache\hub\models--microsoft--deberta-v3-base"
    r"\snapshots\8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
    r"\pytorch_model.bin"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("MindAdapt-XAI")
print("DeBERTa-v3 Compatibility Test")
print("=" * 70)


# ============================================================
# ENVIRONMENT
# ============================================================

print("\nEnvironment")
print("-" * 70)

print("PyTorch      :", torch.__version__)

import transformers

print("Transformers :", transformers.__version__)

if torch.cuda.is_available():

    print("CUDA         :", torch.version.cuda)
    print("GPU          :", torch.cuda.get_device_name(0))

else:

    print("CUDA         : NOT AVAILABLE")


# ============================================================
# CHECK CHECKPOINT
# ============================================================

print("\nChecking checkpoint...")
print("-" * 70)

if not CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Checkpoint not found:\n{CHECKPOINT}"
    )

print("Checkpoint found:")
print(CHECKPOINT)

print(
    f"Checkpoint size: "
    f"{CHECKPOINT.stat().st_size / (1024 ** 3):.2f} GB"
)


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")
print("-" * 70)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    use_fast=False,
)

print("Tokenizer loaded successfully.")

print("Tokenizer vocab size :", len(tokenizer))
print("PAD token            :", tokenizer.pad_token_id)
print("CLS token            :", tokenizer.cls_token_id)
print("SEP token            :", tokenizer.sep_token_id)
print("MASK token           :", tokenizer.mask_token_id)


# ============================================================
# LOAD CONFIG
# ============================================================

print("\nLoading configuration...")
print("-" * 70)

config = AutoConfig.from_pretrained(
    MODEL_ID
)

print("Model type    :", config.model_type)
print("Hidden size   :", config.hidden_size)
print("Vocab size    :", config.vocab_size)
print("Legacy        :", getattr(config, "legacy", None))


# ============================================================
# LOAD RAW CHECKPOINT
# ============================================================

print("\nLoading raw checkpoint...")
print("-" * 70)

state_dict = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True,
)

print(
    f"Checkpoint contains "
    f"{len(state_dict):,} parameters."
)


# ============================================================
# VERIFY PRETRAINED MLM HEAD
# ============================================================

print("\nChecking pretrained MLM head...")
print("-" * 70)

required_keys = [

    "lm_predictions.lm_head.bias",

    "lm_predictions.lm_head.dense.weight",

    "lm_predictions.lm_head.dense.bias",

    "lm_predictions.lm_head.LayerNorm.weight",

    "lm_predictions.lm_head.LayerNorm.bias",

]


missing_keys = [
    key
    for key in required_keys
    if key not in state_dict
]


if missing_keys:

    print("ERROR: Missing MLM-head parameters:")

    for key in missing_keys:
        print("  ", key)

    raise RuntimeError(
        "Pretrained MLM head is incomplete."
    )


print("All pretrained MLM-head parameters found.")

print(
    "\nMLM HEAD SHAPES"
)

print(
    "bias              :",
    state_dict[
        "lm_predictions.lm_head.bias"
    ].shape,
)

print(
    "dense.weight      :",
    state_dict[
        "lm_predictions.lm_head.dense.weight"
    ].shape,
)

print(
    "dense.bias        :",
    state_dict[
        "lm_predictions.lm_head.dense.bias"
    ].shape,
)

print(
    "LayerNorm.weight  :",
    state_dict[
        "lm_predictions.lm_head.LayerNorm.weight"
    ].shape,
)

print(
    "LayerNorm.bias    :",
    state_dict[
        "lm_predictions.lm_head.LayerNorm.bias"
    ].shape,
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Transformers model...")
print("-" * 70)

model = AutoModelForMaskedLM.from_pretrained(
    MODEL_ID,
)

print(
    "Model class:",
    type(model).__name__,
)


# ============================================================
# CHECK MODEL STRUCTURE
# ============================================================

print("\nChecking model structure...")
print("-" * 70)

print(
    "Has cls            :",
    hasattr(model, "cls"),
)

print(
    "Has lm_predictions :",
    hasattr(model, "lm_predictions"),
)


if not hasattr(model, "cls"):

    raise RuntimeError(
        "Expected model.cls MLM head was not found."
    )


print(
    "MLM head:",
    type(model.cls).__name__,
)

print(
    "Prediction head:",
    type(model.cls.predictions).__name__,
)


# ============================================================
# LOAD CHECKPOINT MLM HEAD MANUALLY
# ============================================================

print("\nMapping pretrained MLM head...")
print("-" * 70)


# ------------------------------------------------------------
# Dense
# ------------------------------------------------------------

model.cls.predictions.transform.dense.weight.data.copy_(
    state_dict[
        "lm_predictions.lm_head.dense.weight"
    ]
)

model.cls.predictions.transform.dense.bias.data.copy_(
    state_dict[
        "lm_predictions.lm_head.dense.bias"
    ]
)


# ------------------------------------------------------------
# LayerNorm
# ------------------------------------------------------------

model.cls.predictions.transform.LayerNorm.weight.data.copy_(
    state_dict[
        "lm_predictions.lm_head.LayerNorm.weight"
    ]
)

model.cls.predictions.transform.LayerNorm.bias.data.copy_(
    state_dict[
        "lm_predictions.lm_head.LayerNorm.bias"
    ]
)


# ------------------------------------------------------------
# MLM bias
# ------------------------------------------------------------

checkpoint_bias = state_dict[
    "lm_predictions.lm_head.bias"
]


model.cls.predictions.decoder.bias.data.copy_(
    checkpoint_bias
)


print(
    "Dense weights        : loaded"
)

print(
    "Dense bias            : loaded"
)

print(
    "LayerNorm weights     : loaded"
)

print(
    "LayerNorm bias        : loaded"
)

print(
    "MLM vocabulary bias   : loaded"
)


# ============================================================
# VERIFY DECODER
# ============================================================

print("\nChecking decoder...")
print("-" * 70)

decoder_weight = (
    model.cls.predictions.decoder.weight
)

embedding_weight = (
    model.deberta.embeddings.word_embeddings.weight
)


print(
    "Decoder weight shape  :",
    tuple(decoder_weight.shape),
)

print(
    "Embedding shape       :",
    tuple(embedding_weight.shape),
)


if decoder_weight.shape != embedding_weight.shape:

    raise RuntimeError(
        "Decoder and embedding dimensions do not match."
    )


# ============================================================
# TIE WEIGHTS
# ============================================================

print("\nTying decoder to input embeddings...")
print("-" * 70)

model.cls.predictions.decoder.weight = (
    model.deberta.embeddings.word_embeddings.weight
)

print("Decoder weights tied successfully.")


# ============================================================
# VERIFY MLM HEAD PARAMETERS
# ============================================================

print("\nVerifying MLM head...")
print("-" * 70)

checks = {

    "dense.weight":
        torch.isfinite(
            model.cls.predictions.transform.dense.weight
        ).all(),

    "dense.bias":
        torch.isfinite(
            model.cls.predictions.transform.dense.bias
        ).all(),

    "LayerNorm.weight":
        torch.isfinite(
            model.cls.predictions.transform.LayerNorm.weight
        ).all(),

    "LayerNorm.bias":
        torch.isfinite(
            model.cls.predictions.transform.LayerNorm.bias
        ).all(),

    "decoder.bias":
        torch.isfinite(
            model.cls.predictions.decoder.bias
        ).all(),

}


for name, result in checks.items():

    print(
        f"{name:20s}:",
        bool(result),
    )

    if not result:

        raise RuntimeError(
            f"Invalid parameter detected: {name}"
        )


# ============================================================
# TEST TOKENIZATION
# ============================================================

print("\nTesting tokenization...")
print("-" * 70)

text = (
    "I feel very sad and depressed today."
)

encoded = tokenizer(
    text,
    return_tensors="pt",
)

print(
    "Input shape:",
    tuple(encoded["input_ids"].shape),
)


# ============================================================
# CREATE MLM LABEL
# ============================================================

input_ids = encoded["input_ids"]

labels = input_ids.clone()

# Ignore everything.
labels[:, :] = -100


# Find usable tokens.

special_ids = {
    tokenizer.cls_token_id,
    tokenizer.sep_token_id,
    tokenizer.pad_token_id,
}


valid_positions = [

    i

    for i, token_id

    in enumerate(
        input_ids[0].tolist()
    )

    if token_id not in special_ids

]


if not valid_positions:

    raise RuntimeError(
        "No valid tokens found for MLM test."
    )


# Select one token.

position = valid_positions[0]

labels[0, position] = (
    input_ids[0, position]
)


# Replace selected token with MASK.

masked_input = input_ids.clone()

masked_input[
    0,
    position
] = tokenizer.mask_token_id


# ============================================================
# RUN FORWARD PASS
# ============================================================

print("\nRunning MLM forward pass...")
print("-" * 70)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = model.to(device)

masked_input = masked_input.to(device)

attention_mask = (
    encoded["attention_mask"]
    .to(device)
)

labels = labels.to(device)


model.eval()

with torch.no_grad():

    output = model(
        input_ids=masked_input,
        attention_mask=attention_mask,
        labels=labels,
    )


loss = output.loss


print(
    "Device:",
    device,
)

print(
    "MLM loss:",
    loss.item(),
)

print(
    "Loss finite:",
    bool(torch.isfinite(loss)),
)


# ============================================================
# FINAL VALIDATION
# ============================================================

if not torch.isfinite(loss):

    raise RuntimeError(
        "MLM loss is NaN or infinite."
    )


if loss.item() <= 0:

    raise RuntimeError(
        "Unexpected MLM loss."
    )


# ============================================================
# SUCCESS
# ============================================================

print("\n" + "=" * 70)

print(
    "DEBERTA COMPATIBILITY TEST PASSED"
)

print("=" * 70)

print(
    "\nThe pretrained DeBERTa MLM head was "
    "loaded manually."
)

print(
    "The decoder was tied to the "
    "pretrained input embeddings."
)

print(
    "The MLM forward pass produced "
    "a finite loss."
)

print(
    "\nIt is now safe to proceed toward "
    "the 1M-example DAPT experiment."
)

print("=" * 70)