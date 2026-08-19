from datasets import load_dataset
import pandas as pd
import hashlib

# ============================================================
# 1. DATASET NAMES
# ============================================================

DATASETS = {
    "thePixel42": "thePixel42/depression-detection",
    "hugginglearners": "hugginglearners/reddit-depression-cleaned",
    "joshyii": "joshyii/suicide_depression_detection",
    "jordanfan": "jordanfan/suicide_depression",
    "Jillian": "Jillian/Depression_Detection_Reddit_train"
}


# ============================================================
# 2. POSSIBLE TEXT COLUMN NAMES
# ============================================================

POSSIBLE_TEXT_COLUMNS = [
    "text",
    "Text",
    "TEXT",
    "post",
    "Post",
    "content",
    "Content",
    "body",
    "Body",
    "comment",
    "Comment"
]


# ============================================================
# 3. FIND TEXT COLUMN
# ============================================================

def find_text_column(df):

    for column in POSSIBLE_TEXT_COLUMNS:
        if column in df.columns:
            return column

    # If no standard name is found,
    # look for object/string columns
    string_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    if len(string_columns) > 0:
        return string_columns[0]

    return None


# ============================================================
# 4. LOAD EACH DATASET
# ============================================================

all_data = []

for dataset_name, dataset_path in DATASETS.items():

    print("\n" + "=" * 70)
    print(f"Loading: {dataset_name}")
    print(f"HF Dataset: {dataset_path}")
    print("=" * 70)

    try:

        dataset = load_dataset(dataset_path)

        print("Available splits:", list(dataset.keys()))

        # Combine all splits
        split_data = []

        for split_name, split_dataset in dataset.items():

            df = split_dataset.to_pandas()

            print(
                f"  {split_name}: "
                f"{len(df):,} rows"
            )

            split_data.append(df)

        df = pd.concat(
            split_data,
            ignore_index=True
        )

        # --------------------------------------------------------
        # Find text column
        # --------------------------------------------------------

        text_column = find_text_column(df)

        if text_column is None:

            print(
                f"WARNING: Could not find text column "
                f"for {dataset_name}"
            )

            print("Columns:", list(df.columns))

            continue

        print(f"Text column: {text_column}")

        # --------------------------------------------------------
        # Rename text column to common name
        # --------------------------------------------------------

        df = df.rename(
            columns={
                text_column: "text"
            }
        )

        # --------------------------------------------------------
        # Keep source information
        # --------------------------------------------------------

        df["source_dataset"] = dataset_name

        # --------------------------------------------------------
        # Remove completely empty text
        # --------------------------------------------------------

        df["text"] = df["text"].astype(str)

        df = df[
            df["text"].str.strip().ne("")
        ]

        print(
            f"Valid text rows: {len(df):,}"
        )

        all_data.append(df)

    except Exception as e:

        print(
            f"ERROR loading {dataset_name}: {e}"
        )


# ============================================================
# 5. COMBINE ALL DATASETS
# ============================================================

print("\n")
print("=" * 70)
print("COMBINING DATASETS")
print("=" * 70)

combined_df = pd.concat(
    all_data,
    ignore_index=True,
    sort=False
)

print(
    f"Total rows before duplicate removal: "
    f"{len(combined_df):,}"
)


# ============================================================
# 6. NORMALIZE TEXT
# ============================================================

combined_df["text_normalized"] = (
    combined_df["text"]
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)


# ============================================================
# 7. COUNT DUPLICATE TEXT
# ============================================================

duplicate_mask = combined_df[
    "text_normalized"
].duplicated(
    keep=False
)

duplicate_rows = combined_df[
    duplicate_mask
]

unique_duplicate_texts = (
    duplicate_rows["text_normalized"]
    .nunique()
)


# ============================================================
# 8. RESULTS
# ============================================================

total_rows = len(combined_df)

unique_texts = (
    combined_df["text_normalized"]
    .nunique()
)

duplicate_rows_count = (
    total_rows - unique_texts
)

print("\n")
print("=" * 70)
print("DUPLICATE ANALYSIS")
print("=" * 70)

print(
    f"Total rows                  : {total_rows:,}"
)

print(
    f"Unique text values          : {unique_texts:,}"
)

print(
    f"Duplicate rows               : {duplicate_rows_count:,}"
)

print(
    f"Texts appearing more than once: "
    f"{unique_duplicate_texts:,}"
)

print(
    f"Duplicate percentage         : "
    f"{duplicate_rows_count / total_rows * 100:.2f}%"
)


# ============================================================
# 9. DUPLICATES BY DATASET
# ============================================================

print("\n")
print("=" * 70)
print("DUPLICATES BY DATASET")
print("=" * 70)

duplicate_counts = (
    duplicate_rows
    .groupby("source_dataset")
    .size()
    .sort_values(
        ascending=False
    )
)

print(duplicate_counts)


# ============================================================
# 10. SHOW MOST FREQUENT DUPLICATE TEXTS
# ============================================================

print("\n")
print("=" * 70)
print("TOP 20 DUPLICATE TEXTS")
print("=" * 70)

top_duplicates = (
    combined_df[
        duplicate_mask
    ]
    .groupby("text_normalized")
    .agg(
        occurrences=("text_normalized", "size"),
        datasets=(
            "source_dataset",
            lambda x: ", ".join(sorted(set(x)))
        )
    )
    .sort_values(
        "occurrences",
        ascending=False
    )
    .head(20)
)

print(top_duplicates)


# ============================================================
# 11. SAVE DUPLICATE RECORDS
# ============================================================

duplicate_rows.to_csv(
    "duplicate_texts.csv",
    index=False
)

print(
    "\nDuplicate records saved to: "
    "duplicate_texts.csv"
)


# ============================================================
# 12. CREATE CLEAN DATASET
# ============================================================

clean_df = combined_df.drop_duplicates(
    subset=["text_normalized"],
    keep="first"
).copy()

print("\n")
print("=" * 70)
print("CLEAN DATASET")
print("=" * 70)

print(
    f"Rows after removing duplicates: "
    f"{len(clean_df):,}"
)

print(
    f"Rows removed: "
    f"{total_rows - len(clean_df):,}"
)


# ============================================================
# 13. SAVE CLEAN DATASET
# ============================================================

clean_df.to_csv(
    "combined_mental_health_clean.csv",
    index=False
)

print(
    "Clean dataset saved to: "
    "combined_mental_health_clean.csv"
)