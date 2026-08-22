import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets import load_from_disk

from transformers import (
    AutoConfig,
    AutoTokenizer,
    DebertaV2Model,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)


# ============================================================
# MindAdapt-XAI
# DeBERTa-v3 Domain-Adaptive Pretraining
#
# IMPORTANT:
#
# microsoft/deberta-v3-base contains the original MLM head:
#
#   lm_predictions.lm_head.*
#
# Recent Transformers versions may construct:
#
#   cls.predictions.*
#
# which causes the checkpoint MLM head to be discarded.
#
# This script explicitly reconstructs the original MLM head.
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "microsoft/deberta-v3-base"

TRAIN_DATASET = Path(
    "data/processed/tokenized/deberta/train"
)

VALIDATION_DATASET = Path(
    "data/processed/tokenized/deberta/validation"
)

OUTPUT_BASE = Path(
    "models/dapt/deberta"
)

RESULTS_BASE = Path(
    "results/dapt"
)

MAX_LENGTH = 512

MLM_PROBABILITY = 0.15

TRAIN_BATCH_SIZE = 4

EVAL_BATCH_SIZE = 4

GRADIENT_ACCUMULATION_STEPS = 4

LEARNING_RATE = 5e-6

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.06

MAX_GRAD_NORM = 1.0

DEFAULT_SEED = 42


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "MindAdapt-XAI DeBERTa-v3 DAPT"
        )
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--eval_steps",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--save_steps",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--bf16",
        action="store_true",
    )

    parser.add_argument(
        "--fp16",
        action="store_true",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
    )

    return parser.parse_args()


# ============================================================
# SEED
# ============================================================

def initialize_seed(seed):

    print(
        f"\nSetting random seed: {seed}"
    )

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    set_seed(seed)


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_information():

    print("\n" + "=" * 70)
    print("GPU INFORMATION")
    print("=" * 70)

    if not torch.cuda.is_available():

        print("CUDA: NOT AVAILABLE")

        return

    gpu = torch.cuda.get_device_name(0)

    props = torch.cuda.get_device_properties(0)

    vram = (
        props.total_memory
        / (1024 ** 3)
    )

    print(
        f"GPU              : {gpu}"
    )

    print(
        f"VRAM             : {vram:.2f} GB"
    )

    print(
        f"BF16 supported   : "
        f"{torch.cuda.is_bf16_supported()}"
    )

    print(
        f"CUDA runtime     : "
        f"{torch.version.cuda}"
    )

    print("=" * 70)


# ============================================================
# ORIGINAL DEBERTA MLM HEAD
# ============================================================

class OriginalDebertaV3MLMHead(nn.Module):

    """
    Reimplementation of the MLM head stored in the
    microsoft/deberta-v3-base checkpoint.

    Checkpoint keys:

        lm_predictions.lm_head.bias
        lm_predictions.lm_head.dense.weight
        lm_predictions.lm_head.dense.bias
        lm_predictions.lm_head.LayerNorm.weight
        lm_predictions.lm_head.LayerNorm.bias
    """

    def __init__(
        self,
        hidden_size,
        vocab_size,
        layer_norm_eps,
    ):

        super().__init__()

        self.dense = nn.Linear(
            hidden_size,
            hidden_size,
        )

        self.LayerNorm = nn.LayerNorm(
            hidden_size,
            eps=layer_norm_eps,
        )

        self.decoder = nn.Linear(
            hidden_size,
            vocab_size,
            bias=False,
        )

        self.bias = nn.Parameter(
            torch.zeros(vocab_size)
        )

        self.decoder.bias = self.bias

    def forward(self, hidden_states):

        # Under BF16/FP16 autocast, the backbone output can have a
        # different dtype from the manually reconstructed head.
        # Explicitly align the input with the dense layer.
        hidden_states = hidden_states.to(
            dtype=self.dense.weight.dtype
        )

        hidden_states = self.dense(hidden_states)
        hidden_states = torch.nn.functional.gelu(hidden_states)

        # LayerNorm must receive the same dtype as its parameters.
        hidden_states = hidden_states.to(
            dtype=self.LayerNorm.weight.dtype
        )
        hidden_states = self.LayerNorm(hidden_states)

        # The decoder shares its weight with the input embeddings.
        # Match the decoder dtype explicitly before matmul.
        hidden_states = hidden_states.to(
            dtype=self.decoder.weight.dtype
        )

        return self.decoder(hidden_states)

# ============================================================
# FULL DEBERTA MLM MODEL
# ============================================================

class DebertaV3ForMLM(nn.Module):

    def __init__(
        self,
        config,
    ):

        super().__init__()

        self.config = config

        # ----------------------------------------------------
        # Backbone
        # ----------------------------------------------------

        self.deberta = DebertaV2Model(
            config
        )

        # ----------------------------------------------------
        # Original MLM head
        # ----------------------------------------------------

        self.lm_predictions = (
            OriginalDebertaV3MLMHead(
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
                layer_norm_eps=config.layer_norm_eps,
            )
        )

    def tie_weights(self):

        # ----------------------------------------------------
        # Tie decoder to input embeddings
        # ----------------------------------------------------

        self.lm_predictions.decoder.weight = (
            self.deberta
            .embeddings
            .word_embeddings
            .weight
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ):

        outputs = self.deberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        sequence_output = (
            outputs.last_hidden_state
        )

        logits = (
            self.lm_predictions(
                sequence_output
            )
        )

        loss = None

        if labels is not None:

            loss_fct = nn.CrossEntropyLoss(
                ignore_index=-100
            )

            # Compute CE in FP32. This is important for the 128100-class
            # DeBERTa vocabulary because BF16/FP16 logits can overflow
            # during the softmax/log-sum-exp operation.
            loss = loss_fct(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

        return {
            "loss": loss,
            "logits": logits,
        }


# ============================================================
# LOAD ORIGINAL CHECKPOINT
# ============================================================

def load_deberta_model():

    print(
        "\nLoading DeBERTa-v3 checkpoint..."
    )

    config = AutoConfig.from_pretrained(
        MODEL_ID
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=False,
    )

    print(
        f"Tokenizer vocabulary : "
        f"{len(tokenizer)}"
    )

    print(
        f"Model vocabulary     : "
        f"{config.vocab_size}"
    )

    print(
        f"Model type           : "
        f"{config.model_type}"
    )

    print(
        f"Hidden size          : "
        f"{config.hidden_size}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # The checkpoint vocabulary is 128100.
    # --------------------------------------------------------

    if config.vocab_size != 128100:

        raise RuntimeError(
            "Unexpected DeBERTa vocabulary size."
        )

    # --------------------------------------------------------
    # Load backbone
    # --------------------------------------------------------

    print(
        "\nLoading DeBERTa backbone..."
    )

    backbone = DebertaV2Model.from_pretrained(
        MODEL_ID,
        config=config,
    )

    # --------------------------------------------------------
    # Create complete MLM model
    # --------------------------------------------------------

    print(
        "\nConstructing original MLM head..."
    )

    model = DebertaV3ForMLM(
        config
    )

    # Replace newly initialized backbone
    # with pretrained backbone.

    model.deberta = backbone

    # --------------------------------------------------------
    # Load raw checkpoint
    # --------------------------------------------------------

    print(
        "\nLoading raw checkpoint..."
    )

    state_dict = torch.load(
        backbone.name_or_path
        if False
        else _find_checkpoint_file(),
        map_location="cpu",
        weights_only=True,
    )

    print(
        f"Checkpoint parameters: "
        f"{len(state_dict)}"
    )

    # --------------------------------------------------------
    # Required original MLM parameters
    # --------------------------------------------------------

    required = [

        "lm_predictions.lm_head.bias",

        "lm_predictions.lm_head.dense.weight",

        "lm_predictions.lm_head.dense.bias",

        "lm_predictions.lm_head.LayerNorm.weight",

        "lm_predictions.lm_head.LayerNorm.bias",
    ]

    print(
        "\nChecking pretrained MLM head..."
    )

    for key in required:

        if key not in state_dict:

            raise RuntimeError(
                f"Missing checkpoint key: {key}"
            )

        print(
            f"Found: {key}"
        )

    # --------------------------------------------------------
    # Restore MLM head
    # --------------------------------------------------------

    head = model.lm_predictions

    head.bias.data.copy_(
        state_dict[
            "lm_predictions.lm_head.bias"
        ]
    )

    head.dense.weight.data.copy_(
        state_dict[
            "lm_predictions.lm_head.dense.weight"
        ]
    )

    head.dense.bias.data.copy_(
        state_dict[
            "lm_predictions.lm_head.dense.bias"
        ]
    )

    head.LayerNorm.weight.data.copy_(
        state_dict[
            "lm_predictions.lm_head.LayerNorm.weight"
        ]
    )

    head.LayerNorm.bias.data.copy_(
        state_dict[
            "lm_predictions.lm_head.LayerNorm.bias"
        ]
    )

    # --------------------------------------------------------
    # Tie decoder
    # --------------------------------------------------------

    model.tie_weights()

    print(
        "\nOriginal DeBERTa-v3 MLM head restored."
    )

    print(
        "Decoder tied to input embeddings."
    )

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    decoder_weight = (
        model
        .lm_predictions
        .decoder
        .weight
    )

    embedding_weight = (
        model
        .deberta
        .embeddings
        .word_embeddings
        .weight
    )

    if decoder_weight.data_ptr() != (
        embedding_weight.data_ptr()
    ):

        raise RuntimeError(
            "Decoder and embeddings are not tied."
        )

    print(
        "Decoder/embedding weight tying: OK"
    )

    return model, tokenizer, config


# ============================================================
# FIND CHECKPOINT
# ============================================================

def _find_checkpoint_file():

    snapshot_root = Path(
        "D:/Shreyas/hf_cache/hub/"
        "models--microsoft--deberta-v3-base/"
        "snapshots"
    )

    if not snapshot_root.exists():

        raise FileNotFoundError(
            f"HF snapshot directory not found:\n"
            f"{snapshot_root}"
        )

    snapshots = [
        p
        for p in snapshot_root.iterdir()
        if p.is_dir()
    ]

    if not snapshots:

        raise FileNotFoundError(
            "No DeBERTa-v3 snapshot found."
        )

    # Prefer pytorch_model.bin because
    # this is the checkpoint you inspected.

    for snapshot in snapshots:

        candidate = (
            snapshot
            / "pytorch_model.bin"
        )

        if candidate.exists():

            return candidate

    # Fallback

    for snapshot in snapshots:

        candidate = (
            snapshot
            / "model.safetensors"
        )

        if candidate.exists():

            raise RuntimeError(
                "Only safetensors checkpoint found. "
                "This script expects the inspected "
                "pytorch_model.bin checkpoint."
            )

    raise FileNotFoundError(
        "No model checkpoint found."
    )


# ============================================================
# VALIDATION COLLATOR
# ============================================================

class DeterministicMLMCollator:

    def __init__(
        self,
        tokenizer,
        probability=0.15,
    ):

        self.tokenizer = tokenizer

        self.probability = probability

    def __call__(self, examples):

        batch = self.tokenizer.pad(
            examples,
            return_tensors="pt",
        )

        input_ids = (
            batch["input_ids"].clone()
        )

        labels = (
            input_ids.clone()
        )

        # ----------------------------------------------------
        # Build special token mask
        # ----------------------------------------------------

        special_mask = torch.zeros_like(
            input_ids,
            dtype=torch.bool,
        )

        for row in range(
            input_ids.size(0)
        ):

            ids = input_ids[
                row
            ].tolist()

            mask = (
                self.tokenizer
                .get_special_tokens_mask(
                    ids,
                    already_has_special_tokens=True,
                )
            )

            special_mask[row] = (
                torch.tensor(
                    mask,
                    dtype=torch.bool,
                )
            )

        labels[
            special_mask
        ] = -100

        # Padding

        if (
            self.tokenizer.pad_token_id
            is not None
        ):

            labels[
                input_ids
                == self.tokenizer.pad_token_id
            ] = -100

        # ----------------------------------------------------
        # Deterministic masking
        # ----------------------------------------------------

        for row in range(
            input_ids.size(0)
        ):

            valid = torch.where(
                labels[row] != -100
            )[0]

            if len(valid) == 0:

                continue

            count = max(
                1,
                int(
                    len(valid)
                    * self.probability
                ),
            )

            selected = valid[:count]

            labels[row, :] = -100

            labels[
                row,
                selected
            ] = input_ids[
                row,
                selected
            ]

            input_ids[
                row,
                selected
            ] = self.tokenizer.mask_token_id

        batch["input_ids"] = input_ids

        batch["labels"] = labels

        return batch


# ============================================================
# MODEL SANITY TEST
# ============================================================

def test_model(
    model,
    tokenizer,
    dataset,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "DEBERTA MLM SANITY TEST"
    )

    print(
        "=" * 70
    )

    example = dataset[0]

    collator = DeterministicMLMCollator(
        tokenizer
    )

    batch = collator(
        [example]
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # The compatibility/sanity test is deliberately FP32.
    # Mixed precision is enabled only by Trainer during real DAPT.
    model = model.to(
        device=device,
        dtype=torch.float32,
    )

    batch = {
        k: v.to(device)
        for k, v in batch.items()
    }

    model.eval()

    with torch.no_grad():

        outputs = model(
            **batch
        )

    loss = outputs["loss"]

    print(
        f"Sanity-test loss: "
        f"{loss.item():.6f}"
    )

    print(
        f"Finite: "
        f"{torch.isfinite(loss).item()}"
    )

    if not torch.isfinite(loss):

        raise RuntimeError(
            "DeBERTa MLM sanity test failed."
        )

    print(
        "DeBERTa MLM sanity test PASSED."
    )

    print("=" * 70)

    return model


# ============================================================
# PERPLEXITY
# ============================================================

def calculate_perplexity(loss):

    if loss is None:

        return None

    if not math.isfinite(loss):

        return None

    try:

        return math.exp(loss)

    except OverflowError:

        return None


# ============================================================
# RESULTS
# ============================================================

def save_results(
    args,
    output_dir,
    initial_eval,
    final_eval,
    train_metrics,
):

    RESULTS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    initial_loss = (
        initial_eval.get(
            "eval_loss"
        )
    )

    final_loss = (
        final_eval.get(
            "eval_loss"
        )
    )

    initial_ppl = (
        calculate_perplexity(
            initial_loss
        )
    )

    final_ppl = (
        calculate_perplexity(
            final_loss
        )
    )

    loss_improvement = None

    if (
        initial_loss is not None
        and final_loss is not None
        and math.isfinite(initial_loss)
        and math.isfinite(final_loss)
    ):

        loss_improvement = (
            initial_loss
            - final_loss
        )

    ppl_reduction = None

    if (
        initial_ppl is not None
        and final_ppl is not None
        and initial_ppl > 0
    ):

        ppl_reduction = (
            (
                initial_ppl
                - final_ppl
            )
            / initial_ppl
            * 100
        )

    result_file = (
        RESULTS_BASE
        / f"deberta_"
        f"{args.max_train_samples or 'full'}_"
        f"seed{args.seed}.json"
    )

    results = {

        "project": "MindAdapt-XAI",

        "model": MODEL_ID,

        "timestamp":
            datetime.now().isoformat(),

        "training_samples":
            args.max_train_samples,

        "validation_samples":
            args.max_validation_samples,

        "learning_rate":
            args.learning_rate,

        "mlm_probability":
            MLM_PROBABILITY,

        "train_batch_size":
            TRAIN_BATCH_SIZE,

        "gradient_accumulation_steps":
            GRADIENT_ACCUMULATION_STEPS,

        "effective_batch_size":
            TRAIN_BATCH_SIZE
            * GRADIENT_ACCUMULATION_STEPS,

        "bf16":
            args.bf16,

        "fp16":
            args.fp16,

        "initial_loss":
            initial_loss,

        "final_loss":
            final_loss,

        "initial_perplexity":
            initial_ppl,

        "final_perplexity":
            final_ppl,

        "loss_improvement":
            loss_improvement,

        "perplexity_reduction_percent":
            ppl_reduction,

        "training_metrics":
            train_metrics,

        "output_directory":
            str(output_dir),
    }

    with open(
        result_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            allow_nan=False,
            default=str,
        )

    return result_file

def save_deberta_model_safely(model, tokenizer, output_dir):
    """
    Save the custom DeBERTa-v3 MLM model without safetensors
    shared-memory errors.

    The DeBERTa MLM decoder intentionally shares weights with
    the input embeddings, so safetensors can reject the model.
    """

    print("\nSaving final DeBERTa-v3 DAPT model...")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    model.config.save_pretrained(
        str(output_dir)
    )

    # --------------------------------------------------------
    # Save tokenizer
    # --------------------------------------------------------

    tokenizer.save_pretrained(
        str(output_dir)
    )

    # --------------------------------------------------------
    # Get state dictionary
    # --------------------------------------------------------

    state_dict = model.state_dict()

    # --------------------------------------------------------
    # IMPORTANT:
    # Clone shared tensors so PyTorch serialization does not
    # depend on the original shared storage.
    # --------------------------------------------------------

    safe_state_dict = {}

    for name, tensor in state_dict.items():

        if torch.is_tensor(tensor):

            safe_state_dict[name] = (
                tensor.detach()
                .cpu()
                .clone()
            )

        else:

            safe_state_dict[name] = tensor

    # --------------------------------------------------------
    # Save using PyTorch
    # --------------------------------------------------------

    model_file = (
        output_dir /
        "pytorch_model.bin"
    )

    torch.save(
        safe_state_dict,
        model_file
    )

    print(
        "\nDeBERTa model saved successfully."
    )

    print(
        f"Model file:\n{model_file}"
    )

    print(
        f"Tokenizer/config:\n{output_dir}"
    )

# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    print("=" * 70)

    print(
        "MindAdapt-XAI"
    )

    print(
        "DeBERTa-v3 Original MLM DAPT"
    )

    print("=" * 70)

    initialize_seed(
        args.seed
    )

    print_gpu_information()

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this DAPT experiment."
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    if args.output_dir:

        output_dir = Path(
            args.output_dir
        )

    else:

        sample_name = (
            str(
                args.max_train_samples
            )
            if args.max_train_samples
            is not None
            else "full"
        )

        output_dir = (
            OUTPUT_BASE
            / sample_name
            / f"seed{args.seed}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model, tokenizer, config = (
        load_deberta_model()
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print(
        "\nLoading pre-tokenized training dataset..."
    )

    train_dataset = load_from_disk(
        str(TRAIN_DATASET)
    )

    print(
        f"Full training dataset: "
        f"{len(train_dataset):,}"
    )

    if args.max_train_samples:

        count = min(
            args.max_train_samples,
            len(train_dataset),
        )

        train_dataset = train_dataset.select(
            range(count)
        )

    print(
        f"Using training examples: "
        f"{len(train_dataset):,}"
    )

    print(
        "\nLoading pre-tokenized validation dataset..."
    )

    validation_dataset = load_from_disk(
        str(VALIDATION_DATASET)
    )

    print(
        f"Full validation dataset: "
        f"{len(validation_dataset):,}"
    )

    if args.max_validation_samples:

        count = min(
            args.max_validation_samples,
            len(validation_dataset),
        )

        validation_dataset = (
            validation_dataset.select(
                range(count)
            )
        )

    print(
        f"Using validation examples: "
        f"{len(validation_dataset):,}"
    )

    print(
        "\nDataset columns:"
    )

    print(
        train_dataset.column_names
    )

    # --------------------------------------------------------
    # Sanity test
    # --------------------------------------------------------

    model = test_model(
        model,
        tokenizer,
        validation_dataset,
    )

    # --------------------------------------------------------
    # Collators
    # --------------------------------------------------------

    train_collator = (
        DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=MLM_PROBABILITY,
        )
    )

    validation_collator = (
        DeterministicMLMCollator(
            tokenizer
        )
    )

    # --------------------------------------------------------
    # Training steps
    # --------------------------------------------------------

    effective_batch_size = (
        TRAIN_BATCH_SIZE
        * GRADIENT_ACCUMULATION_STEPS
    )

    updates_per_epoch = max(
        1,
        math.ceil(
            len(train_dataset)
            / effective_batch_size
        ),
    )

    total_steps = max(
        1,
        math.ceil(
            updates_per_epoch
            * args.num_train_epochs
        ),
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
        args.bf16
        and torch.cuda.is_bf16_supported()
        and not args.fp16
    )

    use_fp16 = (
        args.fp16
        and not use_bf16
    )

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    training_args = TrainingArguments(

        output_dir=str(
            output_dir
        ),

        num_train_epochs=(
            args.num_train_epochs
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
            args.learning_rate
        ),

        weight_decay=WEIGHT_DECAY,

        warmup_steps=warmup_steps,

        bf16=use_bf16,

        fp16=use_fp16,

        tf32=True,

        gradient_checkpointing=False,

        logging_steps=100,

        eval_strategy="steps",

        eval_steps=args.eval_steps,

        save_strategy="no",

       # save_steps=args.save_steps,

       # save_total_limit=2,

        report_to="none",

        dataloader_num_workers=4,

        dataloader_pin_memory=True,

        remove_unused_columns=False,

        optim="adamw_torch",

        max_grad_norm=MAX_GRAD_NORM,

        prediction_loss_only=True,

        seed=args.seed,

        data_seed=args.seed,

        load_best_model_at_end=False,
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
        data_collator=train_collator,
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DAPT CONFIGURATION"
    )

    print("=" * 70)

    print(
        f"Model                 : "
        f"{MODEL_ID}"
    )

    print(
        f"Training examples     : "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation examples   : "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Sequence length       : "
        f"{MAX_LENGTH}"
    )

    print(
        f"Batch size            : "
        f"{TRAIN_BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation : "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(
        f"Effective batch size  : "
        f"{effective_batch_size}"
    )

    print(
        f"Learning rate         : "
        f"{args.learning_rate}"
    )

    print(
        f"MLM probability       : "
        f"{MLM_PROBABILITY}"
    )

    print(
        f"BF16                  : "
        f"{use_bf16}"
    )

    print(
        f"FP16                  : "
        f"{use_fp16}"
    )

    print(
        f"Gradient checkpointing: False"
    )

    print(
        f"Warmup steps          : "
        f"{warmup_steps}"
    )

    print(
        f"Total training steps  : "
        f"{total_steps:,}"
    )

    print(
        f"Output                : "
        f"{output_dir}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Initial validation
    # --------------------------------------------------------

    print(
        "\nRunning validation BEFORE DAPT..."
    )

    # Temporarily use deterministic evaluator
    # instead of Trainer's dynamic collator.

    trainer.data_collator = (
        validation_collator
    )

    initial_eval = trainer.evaluate()

    initial_loss = (
        initial_eval.get(
            "eval_loss"
        )
    )

    initial_ppl = (
        calculate_perplexity(
            initial_loss
        )
    )

    print(
        "\nInitial validation:"
    )

    print(
        initial_eval
    )

    print(
        f"Initial perplexity: "
        f"{initial_ppl}"
    )

    if (
        initial_loss is None
        or not math.isfinite(initial_loss)
    ):

        raise RuntimeError(
            "Initial validation loss is "
            "NaN/Inf. Training aborted."
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "STARTING DeBERTa-v3 DAPT"
    )

    print("=" * 70)

    # Restore dynamic training collator

    trainer.data_collator = (
        train_collator
    )

    train_result = trainer.train()

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print(
        "\nRunning final validation..."
    )

    trainer.data_collator = (
        validation_collator
    )

    final_eval = trainer.evaluate()

    final_loss = (
        final_eval.get(
            "eval_loss"
        )
    )

    final_ppl = (
        calculate_perplexity(
            final_loss
        )
    )

    # --------------------------------------------------------
    # Improvement
    # --------------------------------------------------------

    loss_improvement = None

    if (
        final_loss is not None
        and math.isfinite(final_loss)
    ):

        loss_improvement = (
            initial_loss
            - final_loss
        )

    ppl_reduction = None

    if (
        initial_ppl is not None
        and final_ppl is not None
    ):

        ppl_reduction = (
            (
                initial_ppl
                - final_ppl
            )
            / initial_ppl
            * 100
        )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DAPT IMPROVEMENT"
    )

    print("=" * 70)

    print(
        f"Initial loss       : "
        f"{initial_loss:.4f}"
    )

    if (
        final_loss is not None
        and math.isfinite(final_loss)
    ):

        print(
            f"Final loss         : "
            f"{final_loss:.4f}"
        )

    else:

        print(
            "Final loss         : NaN / unavailable"
        )

    if loss_improvement is not None:

        print(
            f"Loss improvement   : "
            f"{loss_improvement:.4f}"
        )

    else:

        print(
            "Loss improvement   : unavailable"
        )

    print(
        f"Initial perplexity : "
        f"{initial_ppl:.4f}"
        if initial_ppl is not None
        else
        "Initial perplexity : unavailable"
    )

    print(
        f"Final perplexity   : "
        f"{final_ppl:.4f}"
        if final_ppl is not None
        else
        "Final perplexity   : unavailable"
    )

    if ppl_reduction is not None:

        print(
            f"Perplexity reduction: "
            f"{ppl_reduction:.2f}%"
        )

    else:

        print(
            "Perplexity reduction: unavailable"
        )

    print("=" * 70)

    # --------------------------------------------------------
    # Numerical stability check
    # --------------------------------------------------------

    if (
        final_loss is None
        or not math.isfinite(final_loss)
    ):

        print(
            "\n" + "=" * 70
        )

        print(
            "DAPT FAILED: NUMERICAL INSTABILITY"
        )

        print("=" * 70)

        print(
            "The final validation loss is NaN/Inf."
        )

        print(
            "The model will NOT be saved as "
            "a valid DAPT model."
        )

        print(
            "\nTraining metrics:"
        )

        print(
            train_result.metrics
        )

        # Save diagnostic result

        result_file = save_results(
            args,
            output_dir,
            initial_eval,
            final_eval,
            train_result.metrics,
        )

        print(
            f"\nDiagnostic results saved to:"
            f"\n{result_file}"
        )

        print("=" * 70)

        return

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print(
        "\nSaving final DeBERTa-v3 DAPT model..."
    )

    save_deberta_model_safely(
    model=trainer.model,
    tokenizer=tokenizer,
    output_dir=output_dir,
    )
    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    result_file = save_results(
        args,
        output_dir,
        initial_eval,
        final_eval,
        train_result.metrics,
    )

    print(
        f"\nResults saved to:"
        f"\n{result_file}"
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DeBERTa-v3 DAPT COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nTraining samples:"
        f" {len(train_dataset):,}"
    )

    print(
        f"Final loss:"
        f" {final_loss:.4f}"
    )

    print(
        f"Final perplexity:"
        f" {final_ppl:.4f}"
    )

    print(
        f"\nModel saved to:"
        f"\n{output_dir}"
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()