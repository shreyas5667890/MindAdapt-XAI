import json
import random
from pathlib import Path
from collections import defaultdict

from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/domain_adaptation/mentalreddit_clean.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/domain_adaptation/token_length_statistics.json"
)

# Number of comments to sample
SAMPLE_SIZE = 100_000

# Reproducibility
RANDOM_SEED = 42

# Tokenizers to compare
MODELS = {
    "RoBERTa": "roberta-base",
    "DeBERTa-v3": "microsoft/deberta-v3-base",
    "ModernBERT": "answerdotai/ModernBERT-base",
}


# ============================================================
# RESERVOIR SAMPLING
# ============================================================

def reservoir_sample(file_path, sample_size, seed=42):

    random.seed(seed)

    reservoir = []
    total_seen = 0

    print("Creating representative sample...")
    print(f"Target sample size: {sample_size:,}")
    print()

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                continue

            text = record.get("text")

            if not text:
                continue

            total_seen += 1

            # Fill reservoir initially
            if len(reservoir) < sample_size:

                reservoir.append(text)

            else:

                index = random.randint(
                    0,
                    total_seen - 1
                )

                if index < sample_size:

                    reservoir[index] = text

            if total_seen % 1_000_000 == 0:

                print(
                    f"Scanned: {total_seen:,}"
                )

    print()
    print(
        f"Total valid comments scanned: "
        f"{total_seen:,}"
    )

    print(
        f"Sample selected: "
        f"{len(reservoir):,}"
    )

    return reservoir


# ============================================================
# PERCENTILE FUNCTION
# ============================================================

def percentile(sorted_values, p):

    if not sorted_values:
        return 0

    index = (len(sorted_values) - 1) * p

    lower = int(index)
    upper = lower + 1

    if upper >= len(sorted_values):

        return sorted_values[lower]

    fraction = index - lower

    return (
        sorted_values[lower]
        + (
            sorted_values[upper]
            - sorted_values[lower]
        ) * fraction
    )


# ============================================================
# TOKEN LENGTH ANALYSIS
# ============================================================

def analyze_model(
    tokenizer,
    texts,
    model_name
):

    print()
    print("=" * 70)
    print(f"Analyzing: {model_name}")
    print("=" * 70)

    lengths = []

    total = len(texts)

    for i, text in enumerate(texts, start=1):

        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(
            encoded["input_ids"]
        )

        lengths.append(token_count)

        if i % 10_000 == 0:

            print(
                f"{model_name}: "
                f"{i:,}/{total:,}"
            )

    lengths.sort()

    total_tokens = sum(lengths)

    average = (
        total_tokens / len(lengths)
        if lengths
        else 0
    )

    results = {

        "model": model_name,

        "tokenizer": tokenizer.name_or_path,

        "sample_size": len(lengths),

        "min_tokens": min(lengths),

        "max_tokens": max(lengths),

        "average_tokens": average,

        "percentiles": {
            "p50": percentile(lengths, 0.50),
            "p75": percentile(lengths, 0.75),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
        },

        "coverage": {

            "within_128": (
                sum(
                    x <= 128
                    for x in lengths
                )
                / len(lengths)
                * 100
            ),

            "within_256": (
                sum(
                    x <= 256
                    for x in lengths
                )
                / len(lengths)
                * 100
            ),

            "within_512": (
                sum(
                    x <= 512
                    for x in lengths
                )
                / len(lengths)
                * 100
            ),

            "within_1024": (
                sum(
                    x <= 1024
                    for x in lengths
                )
                / len(lengths)
                * 100
            ),
        }
    }

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print()
    print(f"Model: {model_name}")

    print(
        f"Minimum tokens : "
        f"{results['min_tokens']}"
    )

    print(
        f"Maximum tokens : "
        f"{results['max_tokens']}"
    )

    print(
        f"Average tokens : "
        f"{results['average_tokens']:.2f}"
    )

    print("\nPercentiles:")

    for key, value in results[
        "percentiles"
    ].items():

        print(
            f"  {key}: "
            f"{value:.2f}"
        )

    print("\nSequence length coverage:")

    for key, value in results[
        "coverage"
    ].items():

        print(
            f"  {key.replace('within_', '')} tokens: "
            f"{value:.2f}%"
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MindAdapt-XAI")
    print("Transformer Token Length Analysis")
    print("=" * 70)

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nInput file not found:\n"
            f"{INPUT_FILE}"
        )

    # --------------------------------------------------------
    # Sample corpus
    # --------------------------------------------------------

    texts = reservoir_sample(
        INPUT_FILE,
        SAMPLE_SIZE,
        RANDOM_SEED
    )

    if not texts:

        raise RuntimeError(
            "No valid text was found."
        )

    # --------------------------------------------------------
    # Results container
    # --------------------------------------------------------

    all_results = {

        "dataset": {
            "source": str(INPUT_FILE),
            "sample_size": len(texts),
            "random_seed": RANDOM_SEED
        },

        "models": {}
    }

    # --------------------------------------------------------
    # Analyze each tokenizer
    # --------------------------------------------------------

    for model_name, model_id in MODELS.items():

        print()
        print(
            f"Loading tokenizer for "
            f"{model_name}..."
        )

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True
        )

        results = analyze_model(
            tokenizer,
            texts,
            model_name
        )

        all_results[
            "models"
        ][model_name] = results

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TOKENIZATION ANALYSIS COMPLETE")
    print("=" * 70)

    print(
        f"\nResults saved to:\n"
        f"{OUTPUT_FILE}"
    )

    print()
    print("Quick comparison:")
    print()

    print(
        f"{'Model':<15}"
        f"{'Avg':>10}"
        f"{'P50':>10}"
        f"{'P90':>10}"
        f"{'P95':>10}"
        f"{'P99':>10}"
    )

    print("-" * 65)

    for model_name, result in all_results[
        "models"
    ].items():

        p = result["percentiles"]

        print(
            f"{model_name:<15}"
            f"{result['average_tokens']:>10.2f}"
            f"{p['p50']:>10.2f}"
            f"{p['p90']:>10.2f}"
            f"{p['p95']:>10.2f}"
            f"{p['p99']:>10.2f}"
        )

    print()
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()