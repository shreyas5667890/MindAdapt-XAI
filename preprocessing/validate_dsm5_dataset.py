from pathlib import Path
import json

import pandas as pd


# ============================================================
# MindAdapt-XAI
# Final DSM-5 Dataset Validation
# ============================================================
#
# Validates the processed nine-label DSM-5 dataset before
# train/validation/test splitting.
#
# Input:
#   data/downstream/dsm5_symptoms/processed/dsm5_all.csv
#
# Output:
#   results/downstream_analysis/dsm5_final_validation.json
#
# This script DOES NOT modify the dataset.
# ============================================================


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    "data/downstream/dsm5_symptoms/"
    "processed/dsm5_all.csv"
)

OUTPUT_DIR = Path(
    "results/downstream_analysis"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "dsm5_final_validation.json"
)


# ============================================================
# DSM-5 LABELS
# ============================================================

DSM5_SYMPTOMS = [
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


REQUIRED_COLUMNS = [
    "post_id",
    "sentence_id",
    "sentence_text",
] + DSM5_SYMPTOMS


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    print(
        "\nLoading processed DSM-5 dataset..."
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nDataset not found:\n"
            f"{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        f"Records loaded: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# COLUMN VALIDATION
# ============================================================

def validate_columns(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "COLUMN VALIDATION"
    )

    print(
        "=" * 70
    )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    extra = [
        column
        for column in df.columns
        if column not in REQUIRED_COLUMNS
    ]

    if missing:

        print(
            "\nERROR: Missing columns:"
        )

        for column in missing:

            print(
                f"  - {column}"
            )

    else:

        print(
            "All required columns present."
        )

    if extra:

        print(
            "\nAdditional columns:"
        )

        for column in extra:

            print(
                f"  - {column}"
            )

    return {
        "missing_columns": missing,
        "extra_columns": extra,
        "valid": len(missing) == 0,
    }


# ============================================================
# MISSING VALUES
# ============================================================

def validate_missing_values(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "MISSING VALUE CHECK"
    )

    print(
        "=" * 70
    )

    missing = (
        df[REQUIRED_COLUMNS]
        .isna()
        .sum()
    )

    results = {}

    total_missing = 0

    for column, count in (
        missing.items()
    ):

        count = int(count)

        results[column] = count

        total_missing += count

        print(
            f"{column:<22} "
            f"{count:,}"
        )

    print(
        f"\nTotal missing values: "
        f"{total_missing:,}"
    )

    return results


# ============================================================
# DUPLICATE SENTENCE ID
# ============================================================

def validate_sentence_id_duplicates(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SENTENCE ID DUPLICATE CHECK"
    )

    print(
        "=" * 70
    )

    counts = (
        df["sentence_id"]
        .value_counts()
    )

    duplicate_ids = counts[
        counts > 1
    ]

    duplicate_rows = int(
        duplicate_ids.sum()
    )

    print(
        f"Unique sentence IDs: "
        f"{df['sentence_id'].nunique():,}"
    )

    print(
        f"Repeated sentence IDs: "
        f"{len(duplicate_ids):,}"
    )

    print(
        f"Rows involved: "
        f"{duplicate_rows:,}"
    )

    if len(duplicate_ids) > 0:

        print(
            "\nFirst duplicate IDs:"
        )

        print(
            duplicate_ids
            .head(20)
            .to_string()
        )

    return {
        "unique_sentence_ids":
            int(
                df["sentence_id"]
                .nunique()
            ),
        "repeated_sentence_ids":
            int(
                len(duplicate_ids)
            ),
        "rows_involved":
            duplicate_rows,
    }


# ============================================================
# DUPLICATE TEXT
# ============================================================

def validate_text_duplicates(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "SENTENCE TEXT DUPLICATE CHECK"
    )

    print(
        "=" * 70
    )

    counts = (
        df["sentence_text"]
        .value_counts()
    )

    duplicate_texts = counts[
        counts > 1
    ]

    print(
        f"Unique sentence texts: "
        f"{df['sentence_text'].nunique():,}"
    )

    print(
        f"Repeated sentence texts: "
        f"{len(duplicate_texts):,}"
    )

    if len(duplicate_texts) > 0:

        print(
            "\nTop repeated texts:"
        )

        for text, count in (
            duplicate_texts
            .head(10)
            .items()
        ):

            print(
                f"\nCount: {count}"
            )

            print(
                f"Text: {text[:300]}"
            )

    return {
        "unique_texts":
            int(
                df["sentence_text"]
                .nunique()
            ),
        "repeated_texts":
            int(
                len(duplicate_texts)
            ),
    }


# ============================================================
# POST / SENTENCE CONSISTENCY
# ============================================================

def validate_post_sentence_pairs(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "POST / SENTENCE CONSISTENCY"
    )

    print(
        "=" * 70
    )

    pair_counts = (
        df.groupby(
            [
                "post_id",
                "sentence_id",
            ]
        )
        .size()
    )

    duplicate_pairs = pair_counts[
        pair_counts > 1
    ]

    print(
        f"Unique posts: "
        f"{df['post_id'].nunique():,}"
    )

    print(
        f"Unique post/sentence pairs: "
        f"{len(pair_counts):,}"
    )

    print(
        f"Repeated post/sentence pairs: "
        f"{len(duplicate_pairs):,}"
    )

    return {
        "unique_posts":
            int(
                df["post_id"]
                .nunique()
            ),
        "unique_post_sentence_pairs":
            int(
                len(pair_counts)
            ),
        "repeated_post_sentence_pairs":
            int(
                len(duplicate_pairs)
            ),
    }


# ============================================================
# LABEL VALUE VALIDATION
# ============================================================

def validate_label_values(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "LABEL VALUE VALIDATION"
    )

    print(
        "=" * 70
    )

    results = {}

    invalid_total = 0

    for symptom in DSM5_SYMPTOMS:

        values = set(
            df[symptom]
            .dropna()
            .unique()
            .tolist()
        )

        invalid = [
            value
            for value in values
            if value not in [0, 1]
        ]

        invalid_count = int(
            df[symptom]
            .isin(invalid)
            .sum()
        )

        invalid_total += (
            invalid_count
        )

        results[symptom] = {
            "unique_values":
                sorted(
                    [
                        int(value)
                        for value in values
                    ]
                ),
            "invalid_values":
                [
                    str(value)
                    for value in invalid
                ],
            "invalid_count":
                invalid_count,
        }

        print(
            f"{symptom:<22} "
            f"values={sorted(values)} "
            f"invalid={invalid_count}"
        )

    print(
        f"\nTotal invalid label values: "
        f"{invalid_total:,}"
    )

    return results


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

def analyze_label_distribution(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL LABEL DISTRIBUTION"
    )

    print(
        "=" * 70
    )

    results = {}

    for symptom in DSM5_SYMPTOMS:

        positive = int(
            df[symptom]
            .sum()
        )

        negative = int(
            len(df)
            - positive
        )

        percentage = (
            positive
            / len(df)
            * 100
        )

        results[symptom] = {
            "positive": positive,
            "negative": negative,
            "positive_percentage":
                round(
                    percentage,
                    4,
                ),
        }

        print(
            f"{symptom:<22} "
            f"positive={positive:>5,} "
            f"negative={negative:>5,} "
            f"positive%={percentage:>6.2f}%"
        )

    return results


# ============================================================
# LABEL COUNT PER SENTENCE
# ============================================================

def analyze_labels_per_sentence(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "LABEL COUNT PER SENTENCE"
    )

    print(
        "=" * 70
    )

    label_counts = (
        df[
            DSM5_SYMPTOMS
        ]
        .sum(axis=1)
    )

    distribution = (
        label_counts
        .value_counts()
        .sort_index()
    )

    results = {}

    for count, frequency in (
        distribution.items()
    ):

        percentage = (
            frequency
            / len(df)
            * 100
        )

        results[str(int(count))] = {
            "count":
                int(frequency),
            "percentage":
                round(
                    percentage,
                    4,
                ),
        }

        print(
            f"{int(count)} label(s): "
            f"{frequency:,} "
            f"({percentage:.2f}%)"
        )

    zero_labels = int(
        (
            label_counts == 0
        ).sum()
    )

    multi_labels = int(
        (
            label_counts > 1
        ).sum()
    )

    print(
        f"\nZero-label examples: "
        f"{zero_labels:,}"
    )

    print(
        f"Multi-label examples: "
        f"{multi_labels:,}"
    )

    return {
        "distribution":
            results,
        "zero_label_examples":
            zero_labels,
        "multi_label_examples":
            multi_labels,
    }


# ============================================================
# ZERO LABEL ANALYSIS
# ============================================================

def analyze_zero_label_examples(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "ZERO-LABEL EXAMPLE ANALYSIS"
    )

    print(
        "=" * 70
    )

    label_counts = (
        df[
            DSM5_SYMPTOMS
        ]
        .sum(axis=1)
    )

    zero_df = df[
        label_counts == 0
    ].copy()

    print(
        f"Zero-label examples: "
        f"{len(zero_df):,}"
    )

    print(
        "\nSample zero-label examples:"
    )

    for _, row in (
        zero_df
        .head(15)
        .iterrows()
    ):

        print(
            f"\nSentence ID: "
            f"{row['sentence_id']}"
        )

        print(
            f"Text: "
            f"{row['sentence_text'][:300]}"
        )

    return {
        "count":
            int(len(zero_df)),
        "sample_sentence_ids":
            zero_df[
                "sentence_id"
            ]
            .astype(str)
            .head(20)
            .tolist(),
    }


# ============================================================
# LABEL CO-OCCURRENCE
# ============================================================

def analyze_label_cooccurrence(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "LABEL CO-OCCURRENCE MATRIX"
    )

    print(
        "=" * 70
    )

    label_data = (
        df[
            DSM5_SYMPTOMS
        ]
        .astype(int)
    )

    cooccurrence = (
        label_data
        .T
        .dot(
            label_data
        )
    )

    print(
        "\n"
    )

    print(
        cooccurrence.to_string()
    )

    return {
        symptom: {
            other: int(
                cooccurrence.loc[
                    symptom,
                    other
                ]
            )
            for other in DSM5_SYMPTOMS
        }
        for symptom in DSM5_SYMPTOMS
    }


# ============================================================
# POST-LEVEL LEAKAGE ANALYSIS
# ============================================================

def analyze_post_leakage(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "POST-LEVEL LEAKAGE ANALYSIS"
    )

    print(
        "=" * 70
    )

    post_counts = (
        df["post_id"]
        .value_counts()
    )

    multi_sentence_posts = (
        post_counts[
            post_counts > 1
        ]
    )

    print(
        f"Total posts: "
        f"{len(post_counts):,}"
    )

    print(
        f"Posts with multiple "
        f"sentences: "
        f"{len(multi_sentence_posts):,}"
    )

    print(
        "\nMaximum sentences "
        "from one post:"
    )

    print(
        f"{post_counts.max():,}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Train/validation/test splitting "
        "must be performed at POST level "
        "to prevent sentences from the "
        "same Reddit post appearing in "
        "different splits."
    )

    return {
        "total_posts":
            int(len(post_counts)),
        "posts_with_multiple_sentences":
            int(len(multi_sentence_posts)),
        "maximum_sentences_per_post":
            int(post_counts.max()),
    }


# ============================================================
# LABEL BALANCE RATIO
# ============================================================

def analyze_imbalance(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "CLASS IMBALANCE ANALYSIS"
    )

    print(
        "=" * 70
    )

    results = {}

    for symptom in DSM5_SYMPTOMS:

        positive = int(
            df[symptom]
            .sum()
        )

        negative = int(
            len(df)
            - positive
        )

        if positive > 0:

            ratio = (
                negative
                / positive
            )

        else:

            ratio = None

        results[symptom] = {
            "positive":
                positive,
            "negative":
                negative,
            "negative_to_positive_ratio":
                round(
                    ratio,
                    4
                )
                if ratio is not None
                else None,
        }

        print(
            f"{symptom:<22} "
            f"negative/positive="
            f"{ratio:.2f}"
            if ratio is not None
            else
            f"{symptom:<22} "
            f"ratio=N/A"
        )

    return results


# ============================================================
# FINAL INTEGRITY CHECK
# ============================================================

def final_integrity_check(
    df,
    column_results,
    missing_results,
    label_results,
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL DATASET INTEGRITY"
    )

    print(
        "=" * 70
    )

    checks = {}

    checks[
        "columns_valid"
    ] = column_results["valid"]

    checks[
        "no_missing_required_values"
    ] = (
        sum(
            missing_results.values()
        )
        == 0
    )

    checks[
        "labels_are_binary"
    ] = all(
        result[
            "invalid_count"
        ] == 0
        for result
        in label_results.values()
    )

    checks[
        "has_examples"
    ] = len(df) > 0

    for name, result in (
        checks.items()
    ):

        status = (
            "PASS"
            if result
            else "FAIL"
        )

        print(
            f"{name:<35} "
            f"{status}"
        )

    overall = all(
        checks.values()
    )

    print(
        "\nOverall dataset integrity: "
        + (
            "PASS"
            if overall
            else "FAIL"
        )
    )

    return {
        "checks": checks,
        "overall_pass": overall,
    }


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
        "Final DSM-5 Dataset Validation"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # Column validation
    # --------------------------------------------------------

    column_results = (
        validate_columns(
            df
        )
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing_results = (
        validate_missing_values(
            df
        )
    )

    # --------------------------------------------------------
    # Sentence ID duplicates
    # --------------------------------------------------------

    sentence_duplicate_results = (
        validate_sentence_id_duplicates(
            df
        )
    )

    # --------------------------------------------------------
    # Text duplicates
    # --------------------------------------------------------

    text_duplicate_results = (
        validate_text_duplicates(
            df
        )
    )

    # --------------------------------------------------------
    # Post/sentence consistency
    # --------------------------------------------------------

    post_sentence_results = (
        validate_post_sentence_pairs(
            df
        )
    )

    # --------------------------------------------------------
    # Label values
    # --------------------------------------------------------

    label_results = (
        validate_label_values(
            df
        )
    )

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    distribution_results = (
        analyze_label_distribution(
            df
        )
    )

    # --------------------------------------------------------
    # Labels per sentence
    # --------------------------------------------------------

    label_count_results = (
        analyze_labels_per_sentence(
            df
        )
    )

    # --------------------------------------------------------
    # Zero-label examples
    # --------------------------------------------------------

    zero_label_results = (
        analyze_zero_label_examples(
            df
        )
    )

    # --------------------------------------------------------
    # Co-occurrence
    # --------------------------------------------------------

    cooccurrence_results = (
        analyze_label_cooccurrence(
            df
        )
    )

    # --------------------------------------------------------
    # Post leakage
    # --------------------------------------------------------

    post_leakage_results = (
        analyze_post_leakage(
            df
        )
    )

    # --------------------------------------------------------
    # Imbalance
    # --------------------------------------------------------

    imbalance_results = (
        analyze_imbalance(
            df
        )
    )

    # --------------------------------------------------------
    # Integrity
    # --------------------------------------------------------

    integrity_results = (
        final_integrity_check(
            df=df,
            column_results=column_results,
            missing_results=missing_results,
            label_results=label_results,
        )
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {

        "dataset":
            "MindAdapt-XAI DSM-5",

        "input_file":
            str(INPUT_FILE),

        "num_examples":
            int(len(df)),

        "num_columns":
            int(len(df.columns)),

        "columns":
            df.columns.tolist(),

        "column_validation":
            column_results,

        "missing_values":
            missing_results,

        "sentence_id_duplicates":
            sentence_duplicate_results,

        "text_duplicates":
            text_duplicate_results,

        "post_sentence_consistency":
            post_sentence_results,

        "label_validation":
            label_results,

        "label_distribution":
            distribution_results,

        "labels_per_sentence":
            label_count_results,

        "zero_label_analysis":
            zero_label_results,

        "label_cooccurrence":
            cooccurrence_results,

        "post_leakage_analysis":
            post_leakage_results,

        "class_imbalance":
            imbalance_results,

        "integrity":
            integrity_results,

    }

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 VALIDATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nDataset:"
    )

    print(
        f"  Examples: "
        f"{len(df):,}"
    )

    print(
        f"  Posts: "
        f"{df['post_id'].nunique():,}"
    )

    print(
        f"  Labels: "
        f"{len(DSM5_SYMPTOMS)}"
    )

    print(
        "\nValidation report:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        "\nNo source dataset was modified."
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()