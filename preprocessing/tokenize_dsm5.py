from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


# ============================================================
# MindAdapt-XAI
# DSM-5 Downstream Tokenization
# ============================================================
#
# Tokenizes the SAME fixed DSM-5 train/validation/test split
# separately for:
#
#   1. RoBERTa
#   2. DeBERTa-v3
#   3. ModernBERT
#
# This avoids repeating tokenization during fine-tuning.
# ============================================================


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "modernbert": "answerdotai/ModernBERT-base",
}


# ============================================================
# PATHS
# ============================================================

INPUT_DIR = Path(
    "data/downstream/dsm5_symptoms/splits"
)

OUTPUT_DIR = Path(
    "data/downstream/dsm5_symptoms/tokenized"
)


TRAIN_FILE = INPUT_DIR / "dsm5_train.csv"

VALIDATION_FILE = (
    INPUT_DIR / "dsm5_validation.csv"
)

TEST_FILE = INPUT_DIR / "dsm5_test.csv"


# ============================================================
# CONFIGURATION
# ============================================================

MAX_LENGTH = 512


LABEL_COLUMNS = [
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
# LOAD DATASET
# ============================================================

def load_split(file_path):

    print(
        f"\nLoading:"
        f"\n{file_path}"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found:\n"
            f"{file_path}"
        )

    dataset = Dataset.from_csv(
        str(file_path)
    )

    print(
        f"Examples: {len(dataset):,}"
    )

    return dataset


# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(dataset):

    required_columns = [
        "post_id",
        "sentence_id",
        "sentence_text",
    ] + LABEL_COLUMNS

    missing = [
        column
        for column in required_columns
        if column not in dataset.column_names
    ]

    if missing:

        raise ValueError(
            "Missing columns:\n"
            + "\n".join(missing)
        )


# ============================================================
# TOKENIZE
# ============================================================

def tokenize_dataset(
    dataset,
    tokenizer,
):

    def tokenize_batch(examples):

        tokenized = tokenizer(
            examples["sentence_text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
            return_attention_mask=True,
        )

        # ----------------------------------------------------
        # Multi-label targets
        # ----------------------------------------------------

        labels = []

        for i in range(
            len(examples["sentence_text"])
        ):

            row_labels = [
                int(
                    examples[label][i]
                )
                for label in LABEL_COLUMNS
            ]

            labels.append(
                row_labels
            )

        tokenized["labels"] = labels

        return tokenized

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=1000,
        desc="Tokenizing",
    )

    return tokenized


# ============================================================
# ANALYZE TOKEN LENGTH
# ============================================================

def analyze_token_lengths(
    dataset
):

    lengths = []

    for input_ids in dataset[
        "input_ids"
    ]:

        lengths.append(
            len(input_ids)
        )

    lengths.sort()

    if not lengths:

        return {}

    def percentile(
        values,
        p,
    ):

        index = int(
            len(values)
            * p
        )

        index = min(
            index,
            len(values) - 1,
        )

        return values[index]

    coverage_128 = (
        sum(
            length <= 128
            for length in lengths
        )
        / len(lengths)
        * 100
    )

    coverage_256 = (
        sum(
            length <= 256
            for length in lengths
        )
        / len(lengths)
        * 100
    )

    coverage_512 = (
        sum(
            length <= 512
            for length in lengths
        )
        / len(lengths)
        * 100
    )

    return {

        "minimum":
            min(lengths),

        "maximum":
            max(lengths),

        "average":
            sum(lengths)
            / len(lengths),

        "p50":
            percentile(
                lengths,
                0.50,
            ),

        "p90":
            percentile(
                lengths,
                0.90,
            ),

        "p95":
            percentile(
                lengths,
                0.95,
            ),

        "p99":
            percentile(
                lengths,
                0.99,
            ),

        "coverage_128":
            coverage_128,

        "coverage_256":
            coverage_256,

        "coverage_512":
            coverage_512,
    }


# ============================================================
# SAVE DATASET
# ============================================================

def save_tokenized_dataset(
    tokenized_dataset,
    model_name,
):

    model_output_dir = (
        OUTPUT_DIR /
        model_name
    )

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        model_output_dir /
        "dataset"
    )

    tokenized_dataset.save_to_disk(
        str(output_path)
    )

    print(
        f"\nSaved tokenized dataset:"
        f"\n{output_path}"
    )


# ============================================================
# PROCESS MODEL
# ============================================================

def process_model(
    model_name,
    model_id,
    raw_datasets,
):

    print(
        "\n" + "=" * 70
    )

    print(
        f"PROCESSING MODEL: "
        f"{model_name}"
    )

    print(
        "=" * 70
    )

    print(
        f"Hugging Face model:"
        f" {model_id}"
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print(
        "\nLoading tokenizer..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
    )

    # --------------------------------------------------------
    # Tokenize splits
    # --------------------------------------------------------

    tokenized_splits = {}

    statistics = {}

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        print(
            "\n" + "-" * 70
        )

        print(
            f"Tokenizing {split_name}..."
        )

        dataset = (
            raw_datasets[
                split_name
            ]
        )

        tokenized = tokenize_dataset(
            dataset,
            tokenizer,
        )

        tokenized_splits[
            split_name
        ] = tokenized

        stats = analyze_token_lengths(
            tokenized
        )

        statistics[
            split_name
        ] = stats

        print(
            f"\n{split_name} token statistics:"
        )

        print(
            f"Minimum tokens : "
            f"{stats['minimum']}"
        )

        print(
            f"Maximum tokens : "
            f"{stats['maximum']}"
        )

        print(
            f"Average tokens : "
            f"{stats['average']:.2f}"
        )

        print(
            f"P50             : "
            f"{stats['p50']}"
        )

        print(
            f"P90             : "
            f"{stats['p90']}"
        )

        print(
            f"P95             : "
            f"{stats['p95']}"
        )

        print(
            f"P99             : "
            f"{stats['p99']}"
        )

        print(
            f"<=128 tokens    : "
            f"{stats['coverage_128']:.2f}%"
        )

        print(
            f"<=256 tokens    : "
            f"{stats['coverage_256']:.2f}%"
        )

        print(
            f"<=512 tokens    : "
            f"{stats['coverage_512']:.2f}%"
        )

    # --------------------------------------------------------
    # DatasetDict
    # --------------------------------------------------------

    tokenized_dataset = DatasetDict(
        tokenized_splits
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_tokenized_dataset(
        tokenized_dataset,
        model_name,
    )

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    print(
        "\nVerifying saved dataset..."
    )

    print(
        tokenized_dataset
    )

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        example = (
            tokenized_dataset[
                split_name
            ][0]
        )

        print(
            f"\n{split_name} example:"
        )

        print(
            f"input_ids length: "
            f"{len(example['input_ids'])}"
        )

        print(
            f"labels: "
            f"{example['labels']}"
        )

    return statistics


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "MindAdapt-XAI"
    )

    print(
        "DSM-5 Downstream Tokenization"
    )

    print(
        "=" * 70
    )

    print(
        f"\nMaximum sequence length: "
        f"{MAX_LENGTH}"
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    for file_path in [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
    ]:

        if not file_path.exists():

            raise FileNotFoundError(
                f"\nRequired split not found:"
                f"\n{file_path}"
            )

    # --------------------------------------------------------
    # Load raw splits
    # --------------------------------------------------------

    raw_datasets = DatasetDict({

        "train":
            load_split(
                TRAIN_FILE
            ),

        "validation":
            load_split(
                VALIDATION_FILE
            ),

        "test":
            load_split(
                TEST_FILE
            ),
    })

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    print(
        "\nValidating splits..."
    )

    for split_name, dataset in (
        raw_datasets.items()
    ):

        print(
            f"  {split_name}: "
            f"{len(dataset):,}"
        )

        validate_dataset(
            dataset
        )

    print(
        "Split validation: PASS"
    )

    # --------------------------------------------------------
    # Process each model
    # --------------------------------------------------------

    all_statistics = {}

    for model_name, model_id in (
        MODELS.items()
    ):

        statistics = process_model(
            model_name,
            model_id,
            raw_datasets,
        )

        all_statistics[
            model_name
        ] = statistics

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    import json

    summary_path = (
        OUTPUT_DIR /
        "tokenization_statistics.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "max_length":
                    MAX_LENGTH,
                "models":
                    all_statistics,
            },
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 TOKENIZATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nModels processed:"
    )

    print(
        "  ✓ RoBERTa"
    )

    print(
        "  ✓ DeBERTa-v3"
    )

    print(
        "  ✓ ModernBERT"
    )

    print(
        "\nSequence length:"
    )

    print(
        "  512 tokens"
    )

    print(
        "\nTokenized datasets saved under:"
    )

    print(
        OUTPUT_DIR
    )

    print(
        "\nTokenization statistics:"
    )

    print(
        summary_path
    )

    print(
        "\nThe same downstream split is used "
        "for all three models."
    )

    print(
        "\n" + "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()