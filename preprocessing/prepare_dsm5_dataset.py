from pathlib import Path
import json

import pandas as pd


# ============================================================
# MindAdapt-XAI
# DSM-5 Dataset Preparation
# ============================================================
#
# Converts the sentence-level ReDSM5 annotations into a
# nine-label multi-label classification dataset.
#
# Input:
#   redsm5_annotations.csv
#
# Output:
#   dsm5_all.csv
#   dsm5_statistics.json
#   label_mapping.json
#   dsm5_conflicting_annotations.csv
#
# Target symptoms:
#   1. DEPRESSED_MOOD
#   2. ANHEDONIA
#   3. APPETITE_CHANGE
#   4. SLEEP_ISSUES
#   5. PSYCHOMOTOR
#   6. FATIGUE
#   7. WORTHLESSNESS
#   8. COGNITIVE_ISSUES
#   9. SUICIDAL_THOUGHTS
#
# SPECIAL_CASE is excluded.
#
# The two known sentence/symptom conflicts are removed
# rather than arbitrarily assigning a label.
# ============================================================


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    "data/downstream/dsm5_symptoms/"
    "Jeol0519_redsm5_depression/"
    "redsm5_annotations.csv"
)

OUTPUT_DIR = Path(
    "data/downstream/dsm5_symptoms/processed"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "dsm5_all.csv"
)

STATISTICS_FILE = (
    OUTPUT_DIR /
    "dsm5_statistics.json"
)

LABEL_MAPPING_FILE = (
    OUTPUT_DIR /
    "label_mapping.json"
)

CONFLICT_FILE = (
    OUTPUT_DIR /
    "dsm5_conflicting_annotations.csv"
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
# LABEL MAPPING
# ============================================================

LABEL_MAPPING = {
    "0": "DEPRESSED_MOOD",
    "1": "ANHEDONIA",
    "2": "APPETITE_CHANGE",
    "3": "SLEEP_ISSUES",
    "4": "PSYCHOMOTOR",
    "5": "FATIGUE",
    "6": "WORTHLESSNESS",
    "7": "COGNITIVE_ISSUES",
    "8": "SUICIDAL_THOUGHTS",
}


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print(
        "\nLoading DSM-5 annotations..."
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nInput file not found:\n"
            f"{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        f"Total annotations: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# VALIDATE COLUMNS
# ============================================================

def validate_columns(df):

    required_columns = [
        "post_id",
        "sentence_id",
        "sentence_text",
        "DSM5_symptom",
        "status",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )

    print(
        "\nRequired columns verified."
    )


# ============================================================
# REMOVE SPECIAL CASE
# ============================================================

def remove_special_case(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "REMOVING SPECIAL_CASE"
    )

    print(
        "=" * 70
    )

    before = len(df)

    special_case_count = int(
        (
            df["DSM5_symptom"]
            == "SPECIAL_CASE"
        ).sum()
    )

    df = df[
        df["DSM5_symptom"]
        .isin(DSM5_SYMPTOMS)
    ].copy()

    after = len(df)

    print(
        f"Original annotations : "
        f"{before:,}"
    )

    print(
        f"SPECIAL_CASE removed : "
        f"{special_case_count:,}"
    )

    print(
        f"Remaining annotations: "
        f"{after:,}"
    )

    return df, special_case_count


# ============================================================
# FIND CONFLICTING ANNOTATIONS
# ============================================================

def find_conflicts(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "CHECKING CONFLICTING ANNOTATIONS"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Group by sentence + symptom.
    #
    # If the same sentence/symptom combination has both
    # status 0 and status 1, it is ambiguous.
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

    conflict_index = grouped[
        grouped > 1
    ].index

    print(
        f"Conflicting sentence/symptom pairs: "
        f"{len(conflict_index):,}"
    )

    if len(conflict_index) == 0:

        print(
            "No conflicts found."
        )

        return df, pd.DataFrame()

    # --------------------------------------------------------
    # Extract complete conflicting records
    # --------------------------------------------------------

    conflict_records = []

    for (
        sentence_id,
        symptom,
    ) in conflict_index:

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

        conflict_records.append(
            subset
        )

    conflicts_df = pd.concat(
        conflict_records,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Save conflicts separately
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    conflicts_df.to_csv(
        CONFLICT_FILE,
        index=False,
        encoding="utf-8",
    )

    print(
        "\nConflicting records saved to:"
    )

    print(
        CONFLICT_FILE
    )

    # --------------------------------------------------------
    # Display conflicts
    # --------------------------------------------------------

    print(
        "\nConflicting examples:"
    )

    for (
        sentence_id,
        symptom,
    ) in conflict_index:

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

        statuses = sorted(
            subset[
                "status"
            ]
            .unique()
            .tolist()
        )

        text = str(
            subset[
                "sentence_text"
            ]
            .iloc[0]
        )

        print(
            "\n--------------------------------------"
        )

        print(
            f"Sentence ID : "
            f"{sentence_id}"
        )

        print(
            f"Symptom     : "
            f"{symptom}"
        )

        print(
            f"Statuses    : "
            f"{statuses}"
        )

        print(
            f"Text        : "
            f"{text}"
        )

    # --------------------------------------------------------
    # Remove conflicting pairs
    # --------------------------------------------------------

    conflict_keys = set(
        conflict_index
    )

    mask = [
        (
            row["sentence_id"],
            row["DSM5_symptom"],
        )
        in conflict_keys
        for _, row in df.iterrows()
    ]

    clean_df = df[
        ~pd.Series(
            mask,
            index=df.index,
        )
    ].copy()

    print(
        f"\nRemoved conflicting "
        f"annotations: "
        f"{len(df) - len(clean_df):,}"
    )

    print(
        f"Remaining annotations: "
        f"{len(clean_df):,}"
    )

    return (
        clean_df,
        conflicts_df,
    )


# ============================================================
# VALIDATE STATUS
# ============================================================

def validate_status(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "VALIDATING STATUS VALUES"
    )

    print(
        "=" * 70
    )

    # Convert numeric-looking strings to numeric
    df["status"] = pd.to_numeric(
        df["status"],
        errors="coerce",
    )

    invalid = df[
        ~df["status"].isin(
            [0, 1]
        )
    ]

    if len(invalid) > 0:

        print(
            f"WARNING: "
            f"{len(invalid):,} invalid "
            f"status values found."
        )

        print(
            invalid[
                [
                    "sentence_id",
                    "DSM5_symptom",
                    "status",
                ]
            ]
            .head(20)
            .to_string(
                index=False
            )
        )

        raise ValueError(
            "Invalid status values detected."
        )

    df["status"] = (
        df["status"]
        .astype(int)
    )

    print(
        "All status values are valid:"
    )

    print(
        "  0 = negative"
    )

    print(
        "  1 = positive"
    )

    return df


# ============================================================
# CREATE MULTI-LABEL MATRIX
# ============================================================

def create_multilabel_dataset(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "CREATING NINE-LABEL MULTI-LABEL DATASET"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # First make sure that every sentence/symptom pair has
    # exactly one status after conflict removal.
    # --------------------------------------------------------

    duplicate_pairs = (
        df.groupby(
            [
                "sentence_id",
                "DSM5_symptom",
            ]
        )
        .size()
    )

    duplicate_pairs = (
        duplicate_pairs[
            duplicate_pairs > 1
        ]
    )

    if len(duplicate_pairs) > 0:

        print(
            "\nWARNING:"
        )

        print(
            f"{len(duplicate_pairs):,} "
            "sentence/symptom pairs still "
            "have multiple records."
        )

        print(
            "\nThese will be aggregated using "
            "maximum status."
        )

    # --------------------------------------------------------
    # Pivot
    # --------------------------------------------------------

    pivot = df.pivot_table(
        index=[
            "post_id",
            "sentence_id",
            "sentence_text",
        ],
        columns="DSM5_symptom",
        values="status",
        aggfunc="max",
        fill_value=0,
    ).reset_index()

    # --------------------------------------------------------
    # Remove pivot column name
    # --------------------------------------------------------

    pivot.columns.name = None

    # --------------------------------------------------------
    # Guarantee all nine columns exist
    # --------------------------------------------------------

    for symptom in DSM5_SYMPTOMS:

        if symptom not in pivot.columns:

            pivot[symptom] = 0

    # --------------------------------------------------------
    # Correct column order
    # --------------------------------------------------------

    pivot = pivot[
        [
            "post_id",
            "sentence_id",
            "sentence_text",
        ]
        + DSM5_SYMPTOMS
    ]

    # --------------------------------------------------------
    # Convert labels to integer
    # --------------------------------------------------------

    for symptom in DSM5_SYMPTOMS:

        pivot[symptom] = (
            pivot[symptom]
            .astype(int)
        )

    print(
        f"Unique sentences created: "
        f"{len(pivot):,}"
    )

    print(
        "\nFinal columns:"
    )

    for column in pivot.columns:

        print(
            f"  - {column}"
        )

    return pivot


# ============================================================
# ANALYZE FINAL DATASET
# ============================================================

def analyze_final_dataset(df):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL DATASET ANALYSIS"
    )

    print(
        "=" * 70
    )

    statistics = {}

    statistics[
        "total_examples"
    ] = int(len(df))

    statistics[
        "unique_posts"
    ] = int(
        df["post_id"].nunique()
    )

    statistics[
        "unique_sentences"
    ] = int(
        df["sentence_id"].nunique()
    )

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    label_statistics = {}

    print(
        "\nLabel distribution:"
    )

    for symptom in DSM5_SYMPTOMS:

        positive = int(
            df[symptom]
            .sum()
        )

        negative = int(
            len(df)
            - positive
        )

        positive_percentage = (
            positive
            / len(df)
            * 100
        )

        label_statistics[
            symptom
        ] = {

            "positive": positive,

            "negative": negative,

            "positive_percentage":
                round(
                    positive_percentage,
                    4,
                ),

        }

        print(
            f"{symptom:<22} "
            f"positive="
            f"{positive:>5,} | "
            f"negative="
            f"{negative:>5,} | "
            f"positive %="
            f"{positive_percentage:>6.2f}%"
        )

    statistics[
        "label_distribution"
    ] = label_statistics

    # --------------------------------------------------------
    # Number of labels per example
    # --------------------------------------------------------

    df["_label_count"] = (
        df[
            DSM5_SYMPTOMS
        ]
        .sum(axis=1)
    )

    label_count_distribution = (
        df["_label_count"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nLabels per sentence:"
    )

    for count, frequency in (
        label_count_distribution.items()
    ):

        percentage = (
            frequency
            / len(df)
            * 100
        )

        print(
            f"  {count} label(s): "
            f"{frequency:,} "
            f"({percentage:.2f}%)"
        )

    statistics[
        "labels_per_sentence"
    ] = {
        str(int(count)): int(frequency)
        for count, frequency
        in label_count_distribution.items()
    }

    # --------------------------------------------------------
    # No-label examples
    # --------------------------------------------------------

    no_label_count = int(
        (
            df["_label_count"]
            == 0
        ).sum()
    )

    statistics[
        "no_label_examples"
    ] = no_label_count

    print(
        f"\nSentences with zero "
        f"positive labels: "
        f"{no_label_count:,}"
    )

    # --------------------------------------------------------
    # Multi-label examples
    # --------------------------------------------------------

    multi_label_count = int(
        (
            df["_label_count"]
            > 1
        ).sum()
    )

    statistics[
        "multi_label_examples"
    ] = multi_label_count

    print(
        f"Sentences with multiple "
        f"positive labels: "
        f"{multi_label_count:,}"
    )

    # --------------------------------------------------------
    # Remove helper column
    # --------------------------------------------------------

    df.drop(
        columns=[
            "_label_count"
        ],
        inplace=True,
    )

    return (
        df,
        statistics,
    )


# ============================================================
# SAVE LABEL MAPPING
# ============================================================

def save_label_mapping():

    mapping = {

        "task":
            "DSM-5 symptom multi-label classification",

        "num_labels":
            9,

        "labels":
            LABEL_MAPPING,

        "symptoms":
            DSM5_SYMPTOMS,

        "special_case":
            "Excluded",

        "label_semantics":
            {
                "0":
                    "Symptom not annotated "
                    "as present",

                "1":
                    "Symptom annotated "
                    "as present",
            },

    }

    with open(
        LABEL_MAPPING_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            mapping,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        "\nLabel mapping saved to:"
    )

    print(
        LABEL_MAPPING_FILE
    )


# ============================================================
# SAVE STATISTICS
# ============================================================

def save_statistics(
    statistics,
    original_count,
    special_case_count,
    conflict_count,
):

    statistics[
        "source_annotations"
    ] = int(
        original_count
    )

    statistics[
        "special_case_removed"
    ] = int(
        special_case_count
    )

    statistics[
        "conflicting_sentence_symptom_pairs_removed"
    ] = int(
        conflict_count
    )

    statistics[
        "target_symptoms"
    ] = DSM5_SYMPTOMS

    statistics[
        "processing_notes"
    ] = [

        "SPECIAL_CASE annotations were excluded.",

        "Sentence/symptom pairs with conflicting "
        "status values were excluded.",

        "The dataset was converted into a "
        "nine-label multi-label representation.",

        "A sentence can have multiple positive "
        "DSM-5 symptom labels.",

        "No source data was modified.",

    ]

    with open(
        STATISTICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        "\nStatistics saved to:"
    )

    print(
        STATISTICS_FILE
    )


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
        "DSM-5 Dataset Preparation"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_data()

    original_count = len(df)

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_columns(
        df
    )

    # --------------------------------------------------------
    # Remove SPECIAL_CASE
    # --------------------------------------------------------

    (
        df,
        special_case_count,
    ) = remove_special_case(
        df
    )

    # --------------------------------------------------------
    # Validate status
    # --------------------------------------------------------

    df = validate_status(
        df
    )

    # --------------------------------------------------------
    # Find and remove conflicts
    # --------------------------------------------------------

    (
        df,
        conflicts_df,
    ) = find_conflicts(
        df
    )

    conflict_count = (
        conflicts_df[
            [
                "sentence_id",
                "DSM5_symptom",
            ]
        ]
        .drop_duplicates()
        .shape[0]
    )

    # --------------------------------------------------------
    # Create nine-label matrix
    # --------------------------------------------------------

    final_df = (
        create_multilabel_dataset(
            df
        )
    )

    # --------------------------------------------------------
    # Analyze final dataset
    # --------------------------------------------------------

    (
        final_df,
        statistics,
    ) = analyze_final_dataset(
        final_df
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8",
    )

    print(
        "\nProcessed DSM-5 dataset saved to:"
    )

    print(
        OUTPUT_FILE
    )

    # --------------------------------------------------------
    # Save mapping
    # --------------------------------------------------------

    save_label_mapping()

    # --------------------------------------------------------
    # Save statistics
    # --------------------------------------------------------

    save_statistics(
        statistics=statistics,
        original_count=original_count,
        special_case_count=special_case_count,
        conflict_count=conflict_count,
    )

    # --------------------------------------------------------
    # Display sample
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "SAMPLE PROCESSED DATA"
    )

    print(
        "=" * 70
    )

    print(
        final_df.head(
            5
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "DSM-5 DATASET PREPARATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nOriginal annotations : "
        f"{original_count:,}"
    )

    print(
        f"SPECIAL_CASE removed : "
        f"{special_case_count:,}"
    )

    print(
        f"Conflicting pairs removed: "
        f"{conflict_count:,}"
    )

    print(
        f"Final examples       : "
        f"{len(final_df):,}"
    )

    print(
        f"Number of labels     : "
        f"{len(DSM5_SYMPTOMS)}"
    )

    print(
        "\nOutput files:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print(
        f"  {STATISTICS_FILE}"
    )

    print(
        f"  {LABEL_MAPPING_FILE}"
    )

    print(
        f"  {CONFLICT_FILE}"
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