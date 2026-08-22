from pathlib import Path
import json

import pandas as pd


# ============================================================
# MindAdapt-XAI
# DSM-5 Annotation Analysis
# ============================================================
#
# Purpose:
# Analyze the ReDSM5 sentence-level annotations before
# constructing the final DSM-5 downstream dataset.
#
# IMPORTANT:
# No dataset modification is performed.
#
# SPECIAL_CASE is excluded from the nine DSM-5 target
# symptoms during analysis.
# ============================================================


# ============================================================
# PATHS
# ============================================================

ANNOTATION_FILE = Path(
    "data/downstream/dsm5_symptoms/"
    "Jeol0519_redsm5_depression/"
    "redsm5_annotations.csv"
)

OUTPUT_DIR = Path(
    "results/downstream_analysis"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "dsm5_annotation_analysis.json"
)


# ============================================================
# NINE DSM-5 TARGET SYMPTOMS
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


# ============================================================
# LOAD DATA
# ============================================================

def load_annotations():

    print(
        "\nLoading DSM-5 annotations..."
    )

    if not ANNOTATION_FILE.exists():

        raise FileNotFoundError(
            f"Annotation file not found:\n"
            f"{ANNOTATION_FILE}"
        )

    df = pd.read_csv(
        ANNOTATION_FILE
    )

    print(
        f"Total annotations: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# BASIC INFORMATION
# ============================================================

def analyze_basic_information(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "BASIC INFORMATION"
    )

    print(
        "=" * 70
    )

    print(
        f"Total annotations : "
        f"{len(df):,}"
    )

    print(
        f"Unique posts       : "
        f"{df['post_id'].nunique():,}"
    )

    print(
        f"Unique sentences   : "
        f"{df['sentence_id'].nunique():,}"
    )

    print(
        f"Unique text        : "
        f"{df['sentence_text'].nunique():,}"
    )


# ============================================================
# SYMPTOM DISTRIBUTION
# ============================================================

def analyze_symptom_distribution(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 SYMPTOM DISTRIBUTION"
    )

    print(
        "=" * 70
    )

    counts = (
        df["DSM5_symptom"]
        .value_counts()
    )

    results = {}

    for symptom in DSM5_SYMPTOMS:

        count = int(
            counts.get(
                symptom,
                0
            )
        )

        percentage = (
            count
            / len(df)
            * 100
        )

        results[symptom] = {

            "annotations": count,

            "percentage": round(
                percentage,
                4
            ),

        }

        print(
            f"{symptom:<22} "
            f"{count:>6,} "
            f"({percentage:>6.2f}%)"
        )

    # --------------------------------------------------------
    # Other labels
    # --------------------------------------------------------

    other_labels = [
        label
        for label in counts.index
        if label not in DSM5_SYMPTOMS
    ]

    if other_labels:

        print(
            "\nNon-target labels:"
        )

        for label in other_labels:

            print(
                f"  {label}: "
                f"{counts[label]:,}"
            )

    return results


# ============================================================
# STATUS DISTRIBUTION
# ============================================================

def analyze_status_distribution(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "STATUS DISTRIBUTION"
    )

    print(
        "=" * 70
    )

    counts = (
        df["status"]
        .value_counts(
            dropna=False
        )
    )

    results = {}

    for status, count in (
        counts.items()
    ):

        percentage = (
            count
            / len(df)
            * 100
        )

        results[str(status)] = {

            "count": int(count),

            "percentage": round(
                percentage,
                4
            ),

        }

        print(
            f"Status {status}: "
            f"{count:,} "
            f"({percentage:.2f}%)"
        )

    return results


# ============================================================
# FILTER TARGET SYMPTOMS
# ============================================================

def filter_target_symptoms(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "FILTERING TARGET DSM-5 SYMPTOMS"
    )

    print(
        "=" * 70
    )

    before = len(df)

    target_df = df[
        df["DSM5_symptom"]
        .isin(DSM5_SYMPTOMS)
    ].copy()

    after = len(target_df)

    removed = (
        before - after
    )

    print(
        f"Original annotations : "
        f"{before:,}"
    )

    print(
        f"Target annotations   : "
        f"{after:,}"
    )

    print(
        f"Excluded annotations : "
        f"{removed:,}"
    )

    print(
        "\nExcluded labels:"
    )

    excluded = df[
        ~df["DSM5_symptom"]
        .isin(DSM5_SYMPTOMS)
    ]

    print(
        excluded[
            "DSM5_symptom"
        ]
        .value_counts()
        .to_string()
    )

    return target_df


# ============================================================
# UNIQUE SENTENCES PER SYMPTOM
# ============================================================

def analyze_unique_sentences_per_symptom(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "UNIQUE SENTENCES PER SYMPTOM"
    )

    print(
        "=" * 70
    )

    results = {}

    for symptom in DSM5_SYMPTOMS:

        subset = df[
            df["DSM5_symptom"]
            == symptom
        ]

        unique_sentences = (
            subset[
                "sentence_id"
            ].nunique()
        )

        unique_texts = (
            subset[
                "sentence_text"
            ].nunique()
        )

        results[symptom] = {

            "annotations": int(
                len(subset)
            ),

            "unique_sentences": int(
                unique_sentences
            ),

            "unique_texts": int(
                unique_texts
            ),

        }

        print(
            f"{symptom:<22} "
            f"annotations="
            f"{len(subset):>5,} | "
            f"sentences="
            f"{unique_sentences:>5,} | "
            f"texts="
            f"{unique_texts:>5,}"
        )

    return results


# ============================================================
# MULTIPLE SYMPTOMS PER SENTENCE
# ============================================================

def analyze_multi_symptom_sentences(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "MULTIPLE SYMPTOMS PER SENTENCE"
    )

    print(
        "=" * 70
    )

    grouped = (
        df.groupby(
            "sentence_id"
        )["DSM5_symptom"]
        .nunique()
    )

    one_symptom = int(
        (grouped == 1).sum()
    )

    multiple_symptoms = int(
        (grouped > 1).sum()
    )

    print(
        f"Sentences with one symptom:"
        f" {one_symptom:,}"
    )

    print(
        f"Sentences with multiple symptoms:"
        f" {multiple_symptoms:,}"
    )

    # --------------------------------------------------------
    # Detailed examples
    # --------------------------------------------------------

    multi_ids = grouped[
        grouped > 1
    ].index

    multi_df = df[
        df["sentence_id"]
        .isin(multi_ids)
    ]

    examples = []

    for sentence_id, group in (
        multi_df.groupby(
            "sentence_id"
        )
    ):

        symptoms = sorted(
            group[
                "DSM5_symptom"
            ]
            .unique()
            .tolist()
        )

        sentence_text = (
            group[
                "sentence_text"
            ]
            .iloc[0]
        )

        examples.append({

            "sentence_id":
                str(sentence_id),

            "symptoms":
                symptoms,

            "sentence_text":
                str(sentence_text),

        })

    print(
        "\nExample multi-symptom sentences:"
    )

    for example in examples[:10]:

        print(
            f"\nSentence ID: "
            f"{example['sentence_id']}"
        )

        print(
            f"Symptoms: "
            f"{example['symptoms']}"
        )

        print(
            f"Text: "
            f"{example['sentence_text'][:300]}"
        )

    return {

        "one_symptom_sentences":
            one_symptom,

        "multiple_symptom_sentences":
            multiple_symptoms,

        "examples":
            examples[:20],

    }


# ============================================================
# STATUS BY SYMPTOM
# ============================================================

def analyze_status_by_symptom(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "STATUS DISTRIBUTION BY SYMPTOM"
    )

    print(
        "=" * 70
    )

    results = {}

    for symptom in DSM5_SYMPTOMS:

        subset = df[
            df["DSM5_symptom"]
            == symptom
        ]

        counts = (
            subset["status"]
            .value_counts()
        )

        positive = int(
            counts.get(
                1,
                0
            )
        )

        negative = int(
            counts.get(
                0,
                0
            )
        )

        total = (
            positive
            + negative
        )

        positive_percentage = (
            positive
            / total
            * 100
            if total
            else 0
        )

        print(
            f"\n{symptom}"
        )

        print(
            f"  Positive (1): "
            f"{positive:,} "
            f"({positive_percentage:.2f}%)"
        )

        print(
            f"  Negative (0): "
            f"{negative:,}"
        )

        results[symptom] = {

            "positive": positive,

            "negative": negative,

            "positive_percentage":
                round(
                    positive_percentage,
                    4
                ),

        }

    return results


# ============================================================
# SAME SENTENCE / MULTIPLE LABEL CHECK
# ============================================================

def analyze_sentence_label_conflicts(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SENTENCE LABEL CONSISTENCY"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Same sentence + same symptom
    # --------------------------------------------------------

    grouped = (
        df.groupby(
            [
                "sentence_id",
                "DSM5_symptom",
            ]
        )["status"]
        .nunique()
    )

    conflicts = grouped[
        grouped > 1
    ]

    print(
        "Sentence/symptom pairs with "
        "conflicting status values:"
    )

    print(
        f"  {len(conflicts):,}"
    )

    # --------------------------------------------------------
    # Examples
    # --------------------------------------------------------

    conflict_examples = []

    if len(conflicts) > 0:

        conflict_index = (
            conflicts.index
        )

        for (
            sentence_id,
            symptom,
        ) in conflict_index[:20]:

            subset = df[
                (
                    df["sentence_id"]
                    == sentence_id
                )
                &
                (
                    df["DSM5_symptom"]
                    == symptom
                )
            ]

            statuses = (
                sorted(
                    subset[
                        "status"
                    ]
                    .unique()
                    .tolist()
                )
            )

            conflict_examples.append({

                "sentence_id":
                    str(sentence_id),

                "symptom":
                    str(symptom),

                "statuses":
                    statuses,

            })

            print(
                f"\nSentence: "
                f"{sentence_id}"
            )

            print(
                f"Symptom: "
                f"{symptom}"
            )

            print(
                f"Statuses: "
                f"{statuses}"
            )

    return {

        "conflicting_pairs":
            int(len(conflicts)),

        "examples":
            conflict_examples,

    }


# ============================================================
# DUPLICATE TEXT ANALYSIS
# ============================================================

def analyze_duplicate_texts(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "DUPLICATE SENTENCE TEXT ANALYSIS"
    )

    print(
        "=" * 70
    )

    text_counts = (
        df[
            "sentence_text"
        ]
        .value_counts()
    )

    duplicate_texts = (
        text_counts[
            text_counts > 1
        ]
    )

    print(
        f"Unique sentence texts:"
        f" {len(text_counts):,}"
    )

    print(
        f"Repeated sentence texts:"
        f" {len(duplicate_texts):,}"
    )

    results = []

    for text, count in (
        duplicate_texts
        .head(20)
        .items()
    ):

        subset = df[
            df["sentence_text"]
            == text
        ]

        results.append({

            "text":
                str(text),

            "count":
                int(count),

            "sentence_ids":
                sorted(
                    subset[
                        "sentence_id"
                    ]
                    .astype(str)
                    .unique()
                    .tolist()
                ),

            "symptoms":
                sorted(
                    subset[
                        "DSM5_symptom"
                    ]
                    .unique()
                    .tolist()
                ),

        })

    return {

        "unique_texts":
            int(len(text_counts)),

        "repeated_texts":
            int(len(duplicate_texts)),

        "examples":
            results,

    }


# ============================================================
# POST COVERAGE
# ============================================================

def analyze_post_coverage(
    df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "POST-LEVEL SYMPTOM COVERAGE"
    )

    print(
        "=" * 70
    )

    post_symptoms = (
        df.groupby(
            "post_id"
        )["DSM5_symptom"]
        .nunique()
    )

    distribution = (
        post_symptoms
        .value_counts()
        .sort_index()
    )

    for symptom_count, post_count in (
        distribution.items()
    ):

        print(
            f"Posts with "
            f"{symptom_count} "
            f"unique symptom(s): "
            f"{post_count:,}"
        )

    return {
        str(
            int(symptom_count)
        ): int(post_count)
        for symptom_count, post_count
        in distribution.items()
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
        "DSM-5 Annotation Analysis"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_annotations()

    # --------------------------------------------------------
    # Basic information
    # --------------------------------------------------------

    analyze_basic_information(
        df
    )

    # --------------------------------------------------------
    # Original symptom distribution
    # --------------------------------------------------------

    original_distribution = (
        analyze_symptom_distribution(
            df
        )
    )

    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    status_distribution = (
        analyze_status_distribution(
            df
        )
    )

    # --------------------------------------------------------
    # Keep nine target symptoms
    # --------------------------------------------------------

    target_df = (
        filter_target_symptoms(
            df
        )
    )

    # --------------------------------------------------------
    # Unique sentences
    # --------------------------------------------------------

    unique_sentence_results = (
        analyze_unique_sentences_per_symptom(
            target_df
        )
    )

    # --------------------------------------------------------
    # Multiple symptoms
    # --------------------------------------------------------

    multi_symptom_results = (
        analyze_multi_symptom_sentences(
            target_df
        )
    )

    # --------------------------------------------------------
    # Status by symptom
    # --------------------------------------------------------

    status_by_symptom = (
        analyze_status_by_symptom(
            target_df
        )
    )

    # --------------------------------------------------------
    # Conflicts
    # --------------------------------------------------------

    conflict_results = (
        analyze_sentence_label_conflicts(
            target_df
        )
    )

    # --------------------------------------------------------
    # Duplicate text
    # --------------------------------------------------------

    duplicate_text_results = (
        analyze_duplicate_texts(
            target_df
        )
    )

    # --------------------------------------------------------
    # Post coverage
    # --------------------------------------------------------

    post_coverage = (
        analyze_post_coverage(
            target_df
        )
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {

        "source_file":
            str(ANNOTATION_FILE),

        "original_annotations":
            int(len(df)),

        "original_unique_posts":
            int(
                df["post_id"]
                .nunique()
            ),

        "original_unique_sentences":
            int(
                df["sentence_id"]
                .nunique()
            ),

        "target_symptoms":
            DSM5_SYMPTOMS,

        "excluded_labels":
            sorted(
                set(
                    df["DSM5_symptom"]
                )
                - set(
                    DSM5_SYMPTOMS
                )
            ),

        "target_annotations":
            int(len(target_df)),

        "original_symptom_distribution":
            original_distribution,

        "status_distribution":
            status_distribution,

        "unique_sentences_per_symptom":
            unique_sentence_results,

        "multi_symptom_analysis":
            multi_symptom_results,

        "status_by_symptom":
            status_by_symptom,

        "sentence_label_conflicts":
            conflict_results,

        "duplicate_text_analysis":
            duplicate_text_results,

        "post_symptom_coverage":
            post_coverage,

    }

    # --------------------------------------------------------
    # Save JSON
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
            summary,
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
        "DSM-5 ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nTarget symptoms:"
        f" {len(DSM5_SYMPTOMS)}"
    )

    print(
        f"Target annotations:"
        f" {len(target_df):,}"
    )

    print(
        "\nAnalysis saved to:"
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